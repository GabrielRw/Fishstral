"""AquaPatch dual branch causal Patch TCN forecasting model.

Inspired by cks-aoba/AquaPatch, this compact neural forecaster combines:
1. A fast branch with reversible instance normalization (computed strictly over
   the causal context window ending at origin_utc) followed by causal depthwise
   separable dilated temporal convolutions over the full context window.
2. A slow branch applying non overlapping causal block average pooling
   (stride 6 by default) followed by causal depthwise separable dilated
   temporal convolutions over the coarser context representation.
3. A learned sigmoid gate blending fast and slow residual increment heads added
   to the latest observed oxygen reading at or before origin_utc.

Strict causality is enforced at every origin by slicing history to time_utc at
or before origin_utc (and available_at_utc when present), forward filling gaps
strictly causally with dev split channel means for leading missing values, and
computing all normalization statistics strictly within the causal window.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.forecast.interface import (
    SENSOR_COVARIATES,
    SERIES_KEY_COLUMNS,
    SINGLE_ORIGIN_COLUMNS,
    ForecastModel,
    SplitBoundaries,
    build_point_prediction_frame,
    build_regular_grid_context,
    causal_slice,
    compute_calendar_features,
    ensure_utc_series,
    ensure_utc_timestamp,
    horizon_hours_to_steps,
    hours_to_timedelta,
    infer_cadence_hours,
    mask_unobserved_oxygen,
)


@dataclass
class AquaPatchConfig:
    """Hyperparameters for the AquaPatch dual branch causal Patch TCN."""

    context_len: int = 96
    patch_size: int = 6
    d_model: int = 32
    kernel_size: int = 3
    fast_dilations: tuple[int, ...] = (1, 2, 4, 8)
    slow_dilations: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.15
    huber_delta: float = 1.0
    learning_rate: float = 3e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 80
    patience: int = 12
    min_window_std: float = 0.05
    revin_eps: float = 1e-3
    seed: int = 42
    device: str = "cpu"

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> AquaPatchConfig:
        """Build configuration from a YAML dictionary."""
        if not data:
            return cls()
        kwargs: dict[str, Any] = {}
        for field_name in (
            "context_len",
            "patch_size",
            "d_model",
            "kernel_size",
            "dropout",
            "huber_delta",
            "learning_rate",
            "weight_decay",
            "batch_size",
            "max_epochs",
            "patience",
            "min_window_std",
            "revin_eps",
            "seed",
            "device",
        ):
            if field_name in data:
                kwargs[field_name] = data[field_name]
        if "fast_dilations" in data:
            kwargs["fast_dilations"] = tuple(int(x) for x in data["fast_dilations"])
        if "slow_dilations" in data:
            kwargs["slow_dilations"] = tuple(int(x) for x in data["slow_dilations"])
        return cls(**kwargs)


class _CausalDepthwiseSeparableBlock(nn.Module):
    """Left padded causal depthwise separable dilated TCN residual block."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            groups=channels,
            padding=0,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(1, channels)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.pad(x, (self.left_pad, 0))
        out = self.depthwise(out)
        out = self.pointwise(out)
        out = self.norm(out)
        out = self.act(out)
        out = self.dropout(out)
        return x + out


class _AquaPatchNet(nn.Module):
    """Dual branch causal Patch TCN predicting gated residual oxygen increments."""

    def __init__(
        self,
        in_channels: int,
        num_horizons: int,
        d_model: int = 32,
        kernel_size: int = 3,
        patch_size: int = 6,
        fast_dilations: Sequence[int] = (1, 2, 4, 8),
        slow_dilations: Sequence[int] = (1, 2, 4),
        dropout: float = 0.15,
        revin_eps: float = 1e-3,
        min_window_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_horizons = num_horizons
        self.patch_size = patch_size
        self.revin_eps = revin_eps
        self.min_window_std = min_window_std

        self.fast_stem = nn.Conv1d(in_channels, d_model, kernel_size=1)
        self.fast_blocks = nn.ModuleList(
            [
                _CausalDepthwiseSeparableBlock(d_model, kernel_size, int(d), dropout)
                for d in fast_dilations
            ]
        )

        self.slow_stem = nn.Conv1d(in_channels, d_model, kernel_size=1)
        self.slow_blocks = nn.ModuleList(
            [
                _CausalDepthwiseSeparableBlock(d_model, kernel_size, int(d), dropout)
                for d in slow_dilations
            ]
        )

        branch_in = d_model + 2
        self.fast_head = nn.Sequential(
            nn.Linear(branch_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_horizons),
        )
        self.slow_head = nn.Sequential(
            nn.Linear(branch_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_horizons),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(2 * d_model + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_horizons),
        )

    def _causal_revin_norm(
        self,
        x: torch.Tensor,
        o2_scale_floor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply reversible instance normalization strictly over the causal window."""
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, unbiased=False, keepdim=True)
        std = torch.sqrt(var + self.revin_eps)
        x_norm = (x - mean) / std
        o2_std = std[:, 0, 0]
        floor = (
            torch.clamp(o2_scale_floor, min=self.min_window_std)
            if o2_scale_floor is not None
            else torch.full_like(o2_std, self.min_window_std)
        )
        o2_scale = torch.maximum(o2_std, floor)
        return x_norm, o2_scale

    def forward(
        self,
        x_raw: torch.Tensor,
        phase: torch.Tensor,
        last_y: torch.Tensor,
        o2_scale_floor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass returning absolute oxygen forecasts [B, num_horizons]."""
        x_norm, o2_scale = self._causal_revin_norm(x_raw, o2_scale_floor=o2_scale_floor)

        h_f = self.fast_stem(x_norm)
        for block in self.fast_blocks:
            h_f = block(h_f)
        fast_repr = h_f[:, :, -1]

        seq_len = x_norm.shape[-1]
        n_patches = seq_len // self.patch_size
        if n_patches >= 1:
            trim = n_patches * self.patch_size
            # Anchor non overlapping causal patches so the final patch ends at origin_utc.
            x_tail = x_norm[:, :, seq_len - trim :]
            x_slow = F.avg_pool1d(
                x_tail,
                kernel_size=self.patch_size,
                stride=self.patch_size,
                ceil_mode=False,
            )
        else:
            x_slow = x_norm.mean(dim=-1, keepdim=True)

        h_s = self.slow_stem(x_slow)
        for block in self.slow_blocks:
            h_s = block(h_s)
        slow_repr = h_s[:, :, -1]

        delta_fast = self.fast_head(torch.cat([fast_repr, phase], dim=-1))
        delta_slow = self.slow_head(torch.cat([slow_repr, phase], dim=-1))
        gate = torch.sigmoid(self.gate_head(torch.cat([fast_repr, slow_repr, phase], dim=-1)))
        delta_norm = gate * delta_fast + (1.0 - gate) * delta_slow
        return last_y.unsqueeze(-1) + delta_norm * o2_scale.unsqueeze(-1)


def _group_series_frames(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split a dataframe into sorted per probe dataframes."""
    if len(df) == 0:
        return []
    key_cols = [c for c in SERIES_KEY_COLUMNS if c in df.columns]
    if not key_cols:
        return [df.copy()]
    return [grp.copy() for _, grp in df.groupby(key_cols, sort=True, dropna=False)]


def _causal_fill_matrix(values: np.ndarray, channel_means: np.ndarray) -> np.ndarray:
    """Fill NaNs strictly causally forward along time using dev means for leading gaps.

    Input shape: [C, T]. Output shape: [C, T] with no NaNs.
    """
    out = values.astype(np.float64, copy=True)
    n_channels, seq_len = out.shape
    for c in range(n_channels):
        fallback = float(channel_means[c]) if np.isfinite(channel_means[c]) else 0.0
        last = fallback
        for t in range(seq_len):
            val = out[c, t]
            if np.isfinite(val):
                last = val
            else:
                out[c, t] = last
    return out.astype(np.float32)


def _latest_finite(values: np.ndarray) -> float:
    """Return the latest finite value in a 1D array, or NaN if none exist."""
    finite_idx = np.flatnonzero(np.isfinite(values))
    if len(finite_idx) == 0:
        return float("nan")
    return float(values[finite_idx[-1]])


def _seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds for numpy and PyTorch CPU execution."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


class AquaPatchModel(ForecastModel):
    """Strictly causal AquaPatch dual branch Patch TCN forecaster."""

    model_id = "AquaPatch"
    uses_behavior = False

    def __init__(
        self,
        sensor_covariates: Sequence[str] = SENSOR_COVARIATES,
        config: AquaPatchConfig | None = None,
    ) -> None:
        self.sensor_covariates = tuple(sensor_covariates)
        self.config = config if config is not None else AquaPatchConfig()

        self._cadence_h: float = 1.0
        self._cadence: pd.Timedelta = pd.Timedelta(hours=1)
        self._active_covariates: tuple[str, ...] = ()
        self._channel_cols: tuple[str, ...] = ("oxygen_value",)
        self._channel_means: np.ndarray = np.array([0.0], dtype=np.float64)
        self._dev_o2_std: float = 1.0
        self._o2_scale_floor: float = float(self.config.min_window_std)
        self._train_horizons: tuple[float, ...] = ()
        self._horizon_to_idx: dict[float, int] = {}
        self._net: _AquaPatchNet | None = None
        self._device: torch.device = torch.device(self.config.device)
        self._fitted: bool = False
        self.best_val_loss: float = float("nan")
        self.best_epoch: int = 0
        self.n_parameters: int = 0

    def _regularize_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align a single probe series onto its regular UTC grid without filling gaps."""
        work = mask_unobserved_oxygen(df)
        work["time_utc"] = ensure_utc_series(work["time_utc"])
        work = work.sort_values("time_utc", kind="mergesort")
        work = work.drop_duplicates(subset=["time_utc"], keep="last")
        work = work.set_index("time_utc")
        grid = pd.date_range(
            start=work.index.min(),
            end=work.index.max(),
            freq=self._cadence,
            tz="UTC",
        )
        out = pd.DataFrame(index=grid)
        for col in self._channel_cols:
            if col in work.columns:
                out[col] = pd.to_numeric(work[col], errors="coerce").reindex(grid).astype(float)
            else:
                out[col] = np.nan
        return out

    def _build_split_tensors(
        self,
        series_list: list[pd.DataFrame],
        horizons: Sequence[float],
        min_origin_utc: pd.Timestamp | None,
        max_origin_exclusive_utc: pd.Timestamp | None,
        max_target_exclusive_utc: pd.Timestamp | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build causal windows, origin phases, last_y, targets, and valid masks."""
        ctx_len = int(self.config.context_len)
        n_channels = len(self._channel_cols)
        n_horizons = len(horizons)
        steps = [horizon_hours_to_steps(float(h), self._cadence_h) for h in horizons]

        x_list: list[np.ndarray] = []
        phase_list: list[np.ndarray] = []
        last_y_list: list[float] = []
        y_list: list[np.ndarray] = []
        mask_list: list[np.ndarray] = []

        for reg_df in series_list:
            n_rows = len(reg_df)
            if n_rows < 2:
                continue
            times = reg_df.index
            raw_mat = np.stack(
                [reg_df[col].to_numpy(dtype=np.float64) for col in self._channel_cols],
                axis=0,
            )
            o2_raw = raw_mat[0]
            cal = compute_calendar_features(times)
            sin_hour = cal["sin_hour"].to_numpy(dtype=np.float32)
            cos_hour = cal["cos_hour"].to_numpy(dtype=np.float32)

            for idx in range(n_rows):
                origin_ts = pd.Timestamp(times[idx])
                if min_origin_utc is not None and origin_ts < min_origin_utc:
                    continue
                if max_origin_exclusive_utc is not None and origin_ts >= max_origin_exclusive_utc:
                    continue
                if not np.isfinite(o2_raw[idx]):
                    continue

                win_start = idx - ctx_len + 1
                if win_start < 0:
                    pad_len = -win_start
                    padded = np.full((n_channels, ctx_len), np.nan, dtype=np.float64)
                    padded[:, pad_len:] = raw_mat[:, : idx + 1]
                    win_raw = padded
                else:
                    win_raw = raw_mat[:, win_start : idx + 1]

                last_y = _latest_finite(win_raw[0])
                if not np.isfinite(last_y):
                    continue

                targets = np.full(n_horizons, np.nan, dtype=np.float32)
                valid_mask = np.zeros(n_horizons, dtype=bool)
                for h_i, step in enumerate(steps):
                    t_idx = idx + step
                    if t_idx >= n_rows:
                        continue
                    target_ts = pd.Timestamp(times[t_idx])
                    if (
                        max_target_exclusive_utc is not None
                        and target_ts >= max_target_exclusive_utc
                    ):
                        continue
                    t_val = o2_raw[t_idx]
                    if np.isfinite(t_val):
                        targets[h_i] = float(t_val)
                        valid_mask[h_i] = True

                if not valid_mask.any():
                    continue

                x_filled = _causal_fill_matrix(win_raw, self._channel_means)
                x_list.append(x_filled)
                phase_list.append(np.array([sin_hour[idx], cos_hour[idx]], dtype=np.float32))
                last_y_list.append(last_y)
                y_list.append(targets)
                mask_list.append(valid_mask)

        if not x_list:
            return (
                np.empty((0, n_channels, ctx_len), dtype=np.float32),
                np.empty((0, 2), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, n_horizons), dtype=np.float32),
                np.empty((0, n_horizons), dtype=bool),
            )
        return (
            np.stack(x_list, axis=0),
            np.stack(phase_list, axis=0),
            np.asarray(last_y_list, dtype=np.float32),
            np.stack(y_list, axis=0),
            np.stack(mask_list, axis=0),
        )

    def _masked_huber_loss(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        loss_scale: float,
    ) -> torch.Tensor:
        """Compute masked Huber loss scaled by dev oxygen standard deviation."""
        denom = max(float(loss_scale), 1e-3)
        safe_targets = torch.where(valid_mask, targets, preds.detach())
        per_elem = F.huber_loss(
            preds / denom,
            safe_targets / denom,
            reduction="none",
            delta=float(self.config.huber_delta),
        )
        mask_f = valid_mask.to(per_elem.dtype)
        return (per_elem * mask_f).sum() / torch.clamp(mask_f.sum(), min=1.0)

    def fit(
        self,
        df_dev: pd.DataFrame,
        df_val: pd.DataFrame,
        horizons: Sequence[float],
        cadence_h: float | None = None,
        boundaries: SplitBoundaries | None = None,
    ) -> None:
        """Train AquaPatch strictly on dev with early stopping on val."""
        _seed_everything(int(self.config.seed))

        inferred = infer_cadence_hours(df_dev if len(df_dev) > 1 else df_val)
        self._cadence_h = float(cadence_h if cadence_h is not None else inferred)
        self._cadence = hours_to_timedelta(self._cadence_h)
        self._train_horizons = tuple(float(h) for h in horizons)
        self._horizon_to_idx = {h: i for i, h in enumerate(self._train_horizons)}

        if len(df_dev) == 0:
            self._net = None
            self._fitted = True
            return

        dev_masked = mask_unobserved_oxygen(df_dev)
        active_covs: list[str] = []
        for col in self.sensor_covariates:
            if col in dev_masked.columns:
                vals = pd.to_numeric(dev_masked[col], errors="coerce").to_numpy(dtype=np.float64)
                if np.isfinite(vals).any():
                    active_covs.append(col)
        self._active_covariates = tuple(active_covs)
        self._channel_cols = ("oxygen_value", *self._active_covariates)

        means: list[float] = []
        for col in self._channel_cols:
            vals = pd.to_numeric(dev_masked[col], errors="coerce").to_numpy(dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            means.append(float(np.mean(finite)) if len(finite) > 0 else 0.0)
        self._channel_means = np.asarray(means, dtype=np.float64)

        dev_o2 = pd.to_numeric(dev_masked["oxygen_value"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        dev_o2_finite = dev_o2[np.isfinite(dev_o2)]
        self._dev_o2_std = float(np.std(dev_o2_finite)) if len(dev_o2_finite) > 1 else 1.0
        if not np.isfinite(self._dev_o2_std) or self._dev_o2_std <= 1e-3:
            self._dev_o2_std = 1.0
        self._o2_scale_floor = max(float(self.config.min_window_std), 0.1 * self._dev_o2_std)

        # Combine dev and val only (never test) so early val windows can read causal dev history.
        combined_parts = [part for part in (df_dev, df_val) if len(part) > 0]
        combined = pd.concat(combined_parts, ignore_index=True)
        series_list = [self._regularize_series(g) for g in _group_series_frames(combined)]

        if boundaries is not None:
            val_start = boundaries.val_start_utc
            test_start = boundaries.test_start_utc
        else:
            dev_times = ensure_utc_series(df_dev["time_utc"])
            val_times = (
                ensure_utc_series(df_val["time_utc"]) if len(df_val) > 0 else pd.DatetimeIndex([])
            )
            val_start = pd.Timestamp(val_times.min()) if len(val_times) > 0 else None
            test_start = (
                pd.Timestamp(val_times.max()) + self._cadence
                if len(val_times) > 0
                else pd.Timestamp(dev_times.max()) + self._cadence
            )

        x_dev, p_dev, l_dev, y_dev, m_dev = self._build_split_tensors(
            series_list=series_list,
            horizons=self._train_horizons,
            min_origin_utc=None,
            max_origin_exclusive_utc=val_start,
            max_target_exclusive_utc=val_start,
        )
        if val_start is not None:
            x_val, p_val, l_val, y_val, m_val = self._build_split_tensors(
                series_list=series_list,
                horizons=self._train_horizons,
                min_origin_utc=val_start,
                max_origin_exclusive_utc=test_start,
                max_target_exclusive_utc=test_start,
            )
        else:
            x_val = np.empty(
                (0, len(self._channel_cols), self.config.context_len), dtype=np.float32
            )
            p_val = np.empty((0, 2), dtype=np.float32)
            l_val = np.empty((0,), dtype=np.float32)
            y_val = np.empty((0, len(self._train_horizons)), dtype=np.float32)
            m_val = np.empty((0, len(self._train_horizons)), dtype=bool)

        if len(x_dev) == 0:
            self._net = None
            self._fitted = True
            return

        _seed_everything(int(self.config.seed))
        net = _AquaPatchNet(
            in_channels=len(self._channel_cols),
            num_horizons=len(self._train_horizons),
            d_model=int(self.config.d_model),
            kernel_size=int(self.config.kernel_size),
            patch_size=int(self.config.patch_size),
            fast_dilations=self.config.fast_dilations,
            slow_dilations=self.config.slow_dilations,
            dropout=float(self.config.dropout),
            revin_eps=float(self.config.revin_eps),
            min_window_std=float(self.config.min_window_std),
        ).to(self._device)
        self.n_parameters = sum(p.numel() for p in net.parameters())

        optimizer = torch.optim.AdamW(
            net.parameters(),
            lr=float(self.config.learning_rate),
            weight_decay=float(self.config.weight_decay),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(self.config.max_epochs)),
        )

        x_dev_t = torch.from_numpy(x_dev).to(self._device)
        p_dev_t = torch.from_numpy(p_dev).to(self._device)
        l_dev_t = torch.from_numpy(l_dev).to(self._device)
        y_dev_t = torch.from_numpy(y_dev).to(self._device)
        m_dev_t = torch.from_numpy(m_dev).to(self._device)
        floor_t_dev = torch.full(
            (len(x_dev),), self._o2_scale_floor, dtype=torch.float32, device=self._device
        )

        has_val = len(x_val) > 0
        if has_val:
            x_val_t = torch.from_numpy(x_val).to(self._device)
            p_val_t = torch.from_numpy(p_val).to(self._device)
            l_val_t = torch.from_numpy(l_val).to(self._device)
            y_val_t = torch.from_numpy(y_val).to(self._device)
            m_val_t = torch.from_numpy(m_val).to(self._device)
            floor_t_val = torch.full(
                (len(x_val),), self._o2_scale_floor, dtype=torch.float32, device=self._device
            )

        rng = np.random.default_rng(int(self.config.seed))
        batch_size = max(1, int(self.config.batch_size))
        n_train = len(x_dev)

        best_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0
        wait = 0

        for epoch in range(1, int(self.config.max_epochs) + 1):
            net.train()
            perm = rng.permutation(n_train)
            train_loss_sum = 0.0
            train_batches = 0
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(idx).long().to(self._device)
                optimizer.zero_grad(set_to_none=True)
                preds = net(
                    x_dev_t[idx_t],
                    p_dev_t[idx_t],
                    l_dev_t[idx_t],
                    o2_scale_floor=floor_t_dev[idx_t],
                )
                loss = self._masked_huber_loss(
                    preds, y_dev_t[idx_t], m_dev_t[idx_t], self._dev_o2_std
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0)
                optimizer.step()
                train_loss_sum += float(loss.item())
                train_batches += 1
            scheduler.step()

            if has_val:
                net.eval()
                with torch.no_grad():
                    val_preds = net(x_val_t, p_val_t, l_val_t, o2_scale_floor=floor_t_val)
                    monitor_loss = float(
                        self._masked_huber_loss(
                            val_preds, y_val_t, m_val_t, self._dev_o2_std
                        ).item()
                    )
            else:
                monitor_loss = train_loss_sum / max(1, train_batches)

            if monitor_loss < best_loss - 1e-6:
                best_loss = monitor_loss
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if has_val and wait >= int(self.config.patience):
                    break

        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self._net = net
        self.best_val_loss = float(best_loss)
        self.best_epoch = int(best_epoch)
        self._fitted = True

    def _prepare_origin_input(
        self,
        df_history: pd.DataFrame,
        origin_ts: pd.Timestamp,
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        """Build one strictly causal input tuple (x [C, L], phase [2], last_y)."""
        hist = mask_unobserved_oxygen(causal_slice(df_history, origin_ts))
        _, aligned = build_regular_grid_context(
            df_hist=hist,
            origin_utc=origin_ts,
            context_length=int(self.config.context_len),
            cadence=self._cadence,
            value_cols=list(self._channel_cols),
        )
        raw_mat = np.stack(
            [aligned[col].to_numpy(dtype=np.float64) for col in self._channel_cols],
            axis=0,
        )
        last_y = _latest_finite(raw_mat[0])
        if not np.isfinite(last_y):
            # Fall back to latest finite observed oxygen anywhere strictly <= origin_ts.
            all_o2 = pd.to_numeric(hist["oxygen_value"], errors="coerce").to_numpy(dtype=np.float64)
            last_y = _latest_finite(all_o2)
        if not np.isfinite(last_y):
            return None

        x_filled = _causal_fill_matrix(raw_mat, self._channel_means)
        cal = compute_calendar_features(pd.DatetimeIndex([origin_ts]))
        phase = np.array(
            [float(cal["sin_hour"].iloc[0]), float(cal["cos_hour"].iloc[0])],
            dtype=np.float32,
        )
        return x_filled, phase, float(last_y)

    def predict_at_origin(
        self,
        df_history: pd.DataFrame,
        origin_utc: Any,
        horizons: Sequence[float],
        future_timestamps: Sequence[Any] | None = None,
    ) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                f"Model {self.model_id} must be fit before calling predict_at_origin"
            )

        origin_ts = ensure_utc_timestamp(origin_utc)
        if self._net is None:
            return build_point_prediction_frame(
                origin_utc=origin_ts,
                horizons=horizons,
                point_estimates=[np.nan for _ in horizons],
                future_timestamps=future_timestamps,
            )

        prepared = self._prepare_origin_input(df_history, origin_ts)
        if prepared is None:
            return build_point_prediction_frame(
                origin_utc=origin_ts,
                horizons=horizons,
                point_estimates=[np.nan for _ in horizons],
                future_timestamps=future_timestamps,
            )

        x_arr, phase_arr, last_y = prepared
        x_t = torch.from_numpy(x_arr[None, :, :]).to(self._device)
        p_t = torch.from_numpy(phase_arr[None, :]).to(self._device)
        l_t = torch.tensor([last_y], dtype=torch.float32, device=self._device)
        floor_t = torch.tensor([self._o2_scale_floor], dtype=torch.float32, device=self._device)

        self._net.eval()
        with torch.no_grad():
            out_t = self._net(x_t, p_t, l_t, o2_scale_floor=floor_t)[0].detach().cpu().numpy()

        preds: list[float] = []
        for h in horizons:
            h_f = float(h)
            h_idx = self._horizon_to_idx.get(h_f)
            if h_idx is None:
                preds.append(np.nan)
            else:
                val = float(out_t[h_idx])
                preds.append(val if np.isfinite(val) else np.nan)

        return build_point_prediction_frame(
            origin_utc=origin_ts,
            horizons=horizons,
            point_estimates=preds,
            future_timestamps=future_timestamps,
        )

    def predict_origins(
        self,
        df_series: pd.DataFrame,
        origins: Iterable[Any],
        horizons: Sequence[float],
    ) -> pd.DataFrame:
        """Batched causal inference across origins using strict per origin slicing."""
        if not self._fitted:
            raise RuntimeError(f"Model {self.model_id} must be fit before calling predict_origins")

        origin_list = [ensure_utc_timestamp(o) for o in origins]
        if not origin_list:
            return pd.DataFrame(columns=["origin_utc", *SINGLE_ORIGIN_COLUMNS])

        if self._net is None:
            return super().predict_origins(df_series, origin_list, horizons)

        x_batch: list[np.ndarray] = []
        p_batch: list[np.ndarray] = []
        l_batch: list[float] = []
        valid_positions: list[int] = []

        for pos, origin_ts in enumerate(origin_list):
            prepared = self._prepare_origin_input(df_series, origin_ts)
            if prepared is not None:
                x_arr, phase_arr, last_y = prepared
                x_batch.append(x_arr)
                p_batch.append(phase_arr)
                l_batch.append(last_y)
                valid_positions.append(pos)

        pred_matrix = np.full((len(origin_list), len(horizons)), np.nan, dtype=np.float64)
        if valid_positions:
            x_t = torch.from_numpy(np.stack(x_batch, axis=0)).to(self._device)
            p_t = torch.from_numpy(np.stack(p_batch, axis=0)).to(self._device)
            l_t = torch.tensor(l_batch, dtype=torch.float32, device=self._device)
            floor_t = torch.full(
                (len(valid_positions),),
                self._o2_scale_floor,
                dtype=torch.float32,
                device=self._device,
            )
            self._net.eval()
            with torch.no_grad():
                out_np = self._net(x_t, p_t, l_t, o2_scale_floor=floor_t).detach().cpu().numpy()

            for b_idx, pos in enumerate(valid_positions):
                for h_col, h in enumerate(horizons):
                    h_idx = self._horizon_to_idx.get(float(h))
                    if h_idx is not None and np.isfinite(out_np[b_idx, h_idx]):
                        pred_matrix[pos, h_col] = float(out_np[b_idx, h_idx])

        rows: list[dict[str, Any]] = []
        for pos, origin_ts in enumerate(origin_list):
            for h_col, h in enumerate(horizons):
                h_f = float(h)
                val = float(pred_matrix[pos, h_col])
                val_out = val if np.isfinite(val) else np.nan
                rows.append(
                    {
                        "origin_utc": origin_ts,
                        "horizon_h": h_f,
                        "target_utc": origin_ts + hours_to_timedelta(h_f),
                        "point_estimate": val_out,
                        "q05": np.nan,
                        "q10": np.nan,
                        "q25": np.nan,
                        "q50": val_out,
                        "q75": np.nan,
                        "q90": np.nan,
                        "q95": np.nan,
                    }
                )
        df_out = pd.DataFrame(rows, columns=["origin_utc", *SINGLE_ORIGIN_COLUMNS])
        df_out = df_out.sort_values(["origin_utc", "horizon_h"], kind="mergesort").reset_index(
            drop=True
        )
        return df_out
