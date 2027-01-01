"""Layer 1 deterministic causal streaming sensor health monitor.

Every detector in this module is a streaming state machine. The decision emitted at
tick ``t`` is a pure function of the readings delivered at ticks ``<= t``. Nothing here
ever looks ahead, and no detector is fitted on data. All thresholds are explicit
configuration (per site and per channel).

Four detector families are exposed:

* ``stale_or_outage``: NaN streak of at least ``nan_ticks`` ticks (missing heartbeat) or a
  frozen flatline probe (zero spread across ``flat_ticks`` ticks).
* ``air_exposure_or_oob``: physical range rules, impossible single step jumps, depth loss
  and cross channel air exposure indicators (for example marine salinity below 25 PSU).
* ``dual_probe_drift``: causal rolling median absolute residual between a paired reference
  probe and a suspect probe, with trip and clear hysteresis.
* ``maintenance_lockout``: suppression of hypoxia pages while an explicit maintenance flag
  or a confirmed air exposure (plus a settle hold after resubmersion) is active.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from statistics import median

STALE_OR_OUTAGE = "stale_or_outage"
AIR_EXPOSURE_OR_OOB = "air_exposure_or_oob"
DUAL_PROBE_DRIFT = "dual_probe_drift"
MAINTENANCE_LOCKOUT = "maintenance_lockout"


def is_finite(value: float | None) -> bool:
    """Return True for a usable finite float."""
    return value is not None and math.isfinite(value)


@dataclass(frozen=True)
class ChannelSpec:
    """Per channel health configuration.

    Attributes:
        name: Channel identifier used as key in the reading mapping.
        group: Physical probe group (for example ``EXIT`` or ``cage``). Air exposure
            indicators lock out every channel of the same group.
        lo: Hard physical lower bound (strictly below is out of bounds).
        hi: Hard physical upper bound (strictly above is out of bounds).
        max_step: Largest plausible absolute change between consecutive valid ticks.
        nan_ticks: Consecutive missing ticks that declare an outage (``k``). The clock starts
            at the first finite reading, so a probe that was never commissioned is not an outage.
        flat_ticks: Consecutive identical ticks that declare a frozen probe (``m``).
            ``None`` disables the rule (use it for quantised channels).
        flat_tol: Spread tolerated inside the flatline window (0.0 means exact std == 0).
        step_confirm_ticks: Consecutive mutually consistent readings at a new level that
            turn a jump into an accepted level change instead of a glitch.
        hold_ticks: Ticks a hard violation (outage, range, depth loss, flatline) stays
            latched after the last violating tick.
        air_indicator: Out of bounds on this channel means the probe group left the water.
        depth_drop_m: If set, a reading below the causal rolling median by more than this
            amount is a depth loss (probe lifted) and also an air indicator.
        depth_ref_ticks: Rolling reference window for depth loss.
    """

    name: str
    group: str = "site"
    lo: float | None = None
    hi: float | None = None
    max_step: float | None = None
    nan_ticks: int = 3
    flat_ticks: int | None = None
    flat_tol: float = 0.0
    step_confirm_ticks: int = 2
    hold_ticks: int = 2
    air_indicator: bool = False
    depth_drop_m: float | None = None
    depth_ref_ticks: int = 72


@dataclass(frozen=True)
class ChannelHealth:
    """Layer 1 verdict for one channel at one tick."""

    flags: frozenset[str]
    reasons: tuple[str, ...]
    has_value: bool
    air_indicator: bool

    @property
    def ok(self) -> bool:
        """True when a finite reading arrived and no health flag is active."""
        return self.has_value and not self.flags


class ChannelHealthMonitor:
    """Streaming health monitor for a single channel."""

    def __init__(self, spec: ChannelSpec) -> None:
        self.spec = spec
        self._nan_streak = 0
        self._seen = False
        self._flat: deque[float] = deque(maxlen=spec.flat_ticks or 1)
        self._last_good: float | None = None
        self._prev_raw: float | None = None
        self._pending_step = 0
        self._depth_ref: deque[float] = deque(maxlen=spec.depth_ref_ticks)
        self._hold: dict[str, int] = {}
        self._hold_reason: dict[str, str] = {}

    def update(self, value: float | None) -> ChannelHealth:
        """Ingest the reading at the current tick and return the verdict."""
        s = self.spec
        hard: dict[str, str] = {}
        step_reason: str | None = None
        air = False
        finite = is_finite(value)

        if not finite or value is None:
            if self._seen:
                self._nan_streak += 1
            self._flat.clear()
            self._prev_raw = None
            if self._seen and self._nan_streak >= s.nan_ticks:
                hard[STALE_OR_OUTAGE] = f"nan_streak>={s.nan_ticks}"
        else:
            self._seen = True
            self._nan_streak = 0
            if s.lo is not None and value < s.lo:
                hard[AIR_EXPOSURE_OR_OOB] = f"below_lo({s.lo})"
                air = s.air_indicator
            if s.hi is not None and value > s.hi:
                hard[AIR_EXPOSURE_OR_OOB] = f"above_hi({s.hi})"
            if s.depth_drop_m is not None and len(self._depth_ref) >= max(
                3, s.depth_ref_ticks // 4
            ):
                ref = median(self._depth_ref)
                if value < ref - s.depth_drop_m:
                    hard[AIR_EXPOSURE_OR_OOB] = f"depth_loss(ref={ref:.3f})"
                    air = True
            if s.depth_drop_m is not None:
                self._depth_ref.append(value)

            if s.flat_ticks is not None:
                self._flat.append(value)
                if len(self._flat) == s.flat_ticks and (
                    max(self._flat) - min(self._flat) <= s.flat_tol
                ):
                    hard[STALE_OR_OUTAGE] = f"flatline>={s.flat_ticks}"

            oob = AIR_EXPOSURE_OR_OOB in hard
            if s.max_step is not None and self._last_good is not None:
                if abs(value - self._last_good) > s.max_step:
                    consistent = self._prev_raw is not None and (
                        abs(value - self._prev_raw) <= s.max_step
                    )
                    self._pending_step = self._pending_step + 1 if consistent else 1
                    if self._pending_step >= s.step_confirm_ticks and not oob:
                        self._last_good = value
                        self._pending_step = 0
                    else:
                        step_reason = f"step>{s.max_step}"
                else:
                    self._pending_step = 0
                    if not oob:
                        self._last_good = value
            elif not oob:
                self._last_good = value
            self._prev_raw = value

        flags: set[str] = set()
        reasons: list[str] = []
        for kind, why in hard.items():
            self._hold[kind] = s.hold_ticks
            self._hold_reason[kind] = why
            flags.add(kind)
            reasons.append(why)
        for kind in list(self._hold):
            if kind in hard:
                continue
            if self._hold[kind] > 0:
                self._hold[kind] -= 1
                flags.add(kind)
                reasons.append(f"hold:{self._hold_reason[kind]}")
            else:
                del self._hold[kind]
        if step_reason is not None:
            flags.add(AIR_EXPOSURE_OR_OOB)
            reasons.append(step_reason)
        return ChannelHealth(
            flags=frozenset(flags),
            reasons=tuple(reasons),
            has_value=finite,
            air_indicator=air,
        )


@dataclass(frozen=True)
class PairSpec:
    """Configuration of a paired probe drift check.

    ``a`` is the reference probe (for example ``ENTRANCE``) and ``b`` the suspect probe
    (for example ``EXIT``). The residual is ``b - a - expected_offset``.
    """

    name: str
    a: str
    b: str
    expected_offset: float = 0.0
    trip: float = 5.0
    clear: float = 2.0
    window: int = 18
    min_count: int = 9
    trip_ticks: int = 3
    clear_ticks: int = 6
    ref_ticks: int = 72
    default_culprit: str = "b"


@dataclass(frozen=True)
class DriftStatus:
    """Layer 1 verdict for one probe pair at one tick."""

    active: bool
    divergence: float
    culprit: str | None


class DualProbeDriftMonitor:
    """Causal rolling median absolute residual divergence with trip and clear hysteresis."""

    def __init__(self, spec: PairSpec) -> None:
        self.spec = spec
        self._resid: deque[float] = deque(maxlen=spec.window)
        self._hist_a: deque[float] = deque(maxlen=spec.window + spec.ref_ticks)
        self._hist_b: deque[float] = deque(maxlen=spec.window + spec.ref_ticks)
        self._above = 0
        self._below = 0
        self._active = False
        self._culprit: str | None = None
        self._last_div = float("nan")

    def _shift(self, hist: deque[float]) -> float | None:
        w = self.spec.window
        if len(hist) < w + 6:
            return None
        vals = list(hist)
        return abs(median(vals[-w:]) - median(vals[:-w]))

    def _pick_culprit(self) -> str:
        sa = self._shift(self._hist_a)
        sb = self._shift(self._hist_b)
        if sa is not None and sb is not None:
            if sa > 2.0 * sb:
                return self.spec.a
            if sb > 2.0 * sa:
                return self.spec.b
        return self.spec.a if self.spec.default_culprit == "a" else self.spec.b

    def update(
        self, a: float | None, b: float | None, a_ok: bool = True, b_ok: bool = True
    ) -> DriftStatus:
        """Ingest paired readings. Invalid or missing ticks leave the hysteresis untouched."""
        s = self.spec
        if is_finite(a) and is_finite(b) and a_ok and b_ok and a is not None and b is not None:
            self._hist_a.append(a)
            self._hist_b.append(b)
            self._resid.append(b - a - s.expected_offset)
            if len(self._resid) >= s.min_count:
                div = float(median(abs(r) for r in self._resid))
                self._last_div = div
                if div > s.trip:
                    self._above += 1
                    self._below = 0
                elif div < s.clear:
                    self._below += 1
                    self._above = 0
                else:
                    self._above = 0
                    self._below = 0
                if not self._active and self._above >= s.trip_ticks:
                    self._active = True
                    self._culprit = self._pick_culprit()
                elif self._active and self._below >= s.clear_ticks:
                    self._active = False
                    self._culprit = None
        return DriftStatus(
            active=self._active,
            divergence=self._last_div,
            culprit=self._culprit if self._active else None,
        )


def maintenance_lockout(*, maintenance_flag: bool, air_exposure: bool, settle_active: bool) -> bool:
    """Return True when hypoxia pages must be replaced by a maintenance ticket."""
    return bool(maintenance_flag or air_exposure or settle_active)


class MaintenanceLockout:
    """Stateful lockout: explicit maintenance flag or confirmed air exposure plus a settle hold.

    A single tick air indicator is only a suspicion (it blanks that tick). The indicator
    must persist for ``confirm_ticks`` consecutive ticks before it is confirmed. After a
    confirmed exposure ends, the lockout persists for ``settle_ticks`` ticks so the probe
    can re equilibrate after resubmersion (for example the 166 percent DO spike).
    """

    def __init__(self, confirm_ticks: int = 2, settle_ticks: int = 12) -> None:
        self.confirm_ticks = confirm_ticks
        self.settle_ticks = settle_ticks
        self._air_run = 0
        self._confirmed = False
        self._settle = 0

    def update(self, *, maintenance_flag: bool, air_indicator: bool) -> tuple[bool, bool]:
        """Return ``(locked_out, air_suspect)`` for the current tick."""
        if air_indicator:
            self._air_run += 1
            if self._air_run >= self.confirm_ticks:
                self._confirmed = True
            self._settle = 0
        else:
            self._air_run = 0
            if self._confirmed:
                self._confirmed = False
                self._settle = self.settle_ticks
            elif self._settle > 0:
                self._settle -= 1
        locked = maintenance_lockout(
            maintenance_flag=maintenance_flag,
            air_exposure=self._confirmed,
            settle_active=self._settle > 0,
        )
        return locked, air_indicator


@dataclass
class Ticket:
    """One maintenance ticket (deduplicated fault episode)."""

    ticket_id: int
    channel: str
    kind: str
    opened_tick: int
    reason: str
    closed_tick: int | None = None
    last_active_tick: int = 0
    n_active_ticks: int = 0
    extra: dict[str, str] = field(default_factory=dict)


class TicketLedger:
    """Deduplicating maintenance ticket book.

    A ticket opens on the rising edge of a ``(channel, kind)`` fault and closes when the
    fault clears. A fault that re appears within ``cooldown_ticks`` after closing re opens
    the same ticket, so flicker never floods the maintenance queue.
    """

    def __init__(self, cooldown_ticks: int = 36) -> None:
        self.cooldown_ticks = cooldown_ticks
        self.tickets: list[Ticket] = []
        self._open: dict[tuple[str, str], Ticket] = {}
        self._recent: dict[tuple[str, str], Ticket] = {}

    def update(self, tick: int, active: Mapping[tuple[str, str], str]) -> list[Ticket]:
        """Register the active fault keys at ``tick`` and return newly opened tickets."""
        new: list[Ticket] = []
        for key, reason in active.items():
            tk = self._open.get(key)
            if tk is None:
                prev = self._recent.get(key)
                if (
                    prev is not None
                    and prev.closed_tick is not None
                    and tick - prev.closed_tick <= self.cooldown_ticks
                ):
                    prev.closed_tick = None
                    self._open[key] = prev
                    tk = prev
                else:
                    tk = Ticket(
                        ticket_id=len(self.tickets) + 1,
                        channel=key[0],
                        kind=key[1],
                        opened_tick=tick,
                        reason=reason,
                    )
                    self.tickets.append(tk)
                    self._open[key] = tk
                    self._recent[key] = tk
                    new.append(tk)
            tk.last_active_tick = tick
            tk.n_active_ticks += 1
        for key in list(self._open):
            if key not in active:
                tk = self._open.pop(key)
                tk.closed_tick = tick
        return new
