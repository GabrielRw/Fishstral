import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type {
  AerationReplayData,
  AuditData,
  ConformalTriggerData,
  DataSourceMode,
  DatasetEntry,
  DatasetId,
  DatasetsIndex,
  EarlyWarningBlock,
  EarlyWarningThresholdGroup,
  ExternalValidationData,
  FishstralBundle,
  ForecastData,
  ForecastPoint,
  MetricRow,
  MetricsData,
  MpcBenchmarkData,
  PilotProtocolData,
  ProvenanceData,
  SummaryData,
  TimestralOpsData,
  Track2CameraData,
  VirtualProbeData,
  VisionData,
  WeeklyDeltaPoint,
  SafetySupervisorData,
  YoloV2Data,
} from '../lib/types';

function toNum(v: unknown): number | null {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function isPending(obj: unknown): boolean {
  if (!obj || typeof obj !== 'object') return true;
  const rec = obj as Record<string, unknown>;
  return rec.status === 'pending' || rec.status === 'unavailable' || rec.status === 'not_available';
}

async function fetchJsonSafe(url: string, timeoutMs = 2500): Promise<Record<string, unknown> | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { Accept: 'application/json' },
    });
    if (!res.ok) return null;
    const ct = res.headers.get('content-type') ?? '';
    if (!ct.includes('application/json')) return null;
    const payload = await res.json();
    if (!payload || typeof payload !== 'object') return null;
    return payload as Record<string, unknown>;
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}

function normalizeDatasets(raw: Record<string, unknown> | null): DatasetsIndex | null {
  if (!raw || isPending(raw)) return null;
  const list = Array.isArray(raw.datasets) ? (raw.datasets as DatasetEntry[]) : [];
  if (list.length === 0) return null;
  return {
    exported_utc: raw.exported_utc ? String(raw.exported_utc) : undefined,
    default_dataset_id: (raw.default_dataset_id as DatasetId) ?? 'preore_20min',
    overlap_audit:
      raw.overlap_audit && typeof raw.overlap_audit === 'object'
        ? (raw.overlap_audit as DatasetsIndex['overlap_audit'])
        : undefined,
    datasets: list,
  };
}

function normalizePilotProtocol(raw: Record<string, unknown> | null): PilotProtocolData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as PilotProtocolData;
}

function normalizeAerationReplay(raw: Record<string, unknown> | null): AerationReplayData | null {
  if (!raw || isPending(raw)) return null;
  if (!raw.thresholds || typeof raw.thresholds !== 'object') return null;
  return raw as unknown as AerationReplayData;
}

function normalizeTrack2Camera(raw: Record<string, unknown> | null): Track2CameraData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as Track2CameraData;
}

function normalizeTimestralOps(raw: Record<string, unknown> | null): TimestralOpsData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as TimestralOpsData;
}

function normalizeConformalTrigger(
  raw: Record<string, unknown> | null
): ConformalTriggerData | null {
  if (!raw || isPending(raw)) return null;
  if (!raw.pareto || typeof raw.pareto !== 'object') return null;
  return raw as unknown as ConformalTriggerData;
}

function normalizeSafetySupervisor(
  raw: Record<string, unknown> | null
): SafetySupervisorData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as SafetySupervisorData;
}

function normalizeVirtualProbe(raw: Record<string, unknown> | null): VirtualProbeData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as VirtualProbeData;
}

function normalizeMpcBenchmark(raw: Record<string, unknown> | null): MpcBenchmarkData | null {
  if (!raw || isPending(raw)) return null;
  if (!raw.metrics || typeof raw.metrics !== 'object') return null;
  return raw as unknown as MpcBenchmarkData;
}

function normalizeExternalValidation(
  raw: Record<string, unknown> | null
): ExternalValidationData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as ExternalValidationData;
}

function normalizeYoloV2(raw: Record<string, unknown> | null): YoloV2Data | null {
  if (!raw || isPending(raw)) return null;
  if (!raw.held_out_ts_train_comparison || typeof raw.held_out_ts_train_comparison !== 'object') {
    return null;
  }
  return raw as unknown as YoloV2Data;
}

function normalizeSummary(raw: Record<string, unknown> | null): SummaryData | null {
  if (!raw || isPending(raw)) return null;
  const pd =
    raw.primary_decision && typeof raw.primary_decision === 'object'
      ? (raw.primary_decision as Record<string, unknown>)
      : {};

  const mergedDecision = {
    comparison: pd.comparison ? String(pd.comparison) : null,
    horizon_h: toNum(pd.horizon_h ?? raw.primary_horizon_h),
    horizon_min: toNum(pd.horizon_min ?? raw.primary_horizon_min),
    split: pd.split ? String(pd.split) : null,
    subset_name: pd.subset_name ? String(pd.subset_name) : null,
    oxygen_unit: pd.oxygen_unit ? String(pd.oxygen_unit) : null,
    verdict: (pd.verdict ?? raw.verdict ?? 'inconclusive') as string,
    verdict_reason: (pd.verdict_reason ?? raw.verdict_reason ?? raw.decision_rule ?? null) as
      | string
      | null,
    model_a: pd.model_a ? String(pd.model_a) : null,
    model_b: pd.model_b ? String(pd.model_b) : null,
    mae_a: toNum(pd.mae_a ?? raw.t1_mae),
    mae_b: toNum(pd.mae_b ?? raw.t2_mae),
    delta_mae: toNum(pd.delta_mae ?? raw.delta_mae),
    mean_diff: toNum(pd.mean_diff),
    relative_improvement_pct: toNum(pd.relative_improvement_pct),
    ci_low: toNum(pd.ci_low ?? raw.ci_low),
    ci_high: toNum(pd.ci_high ?? raw.ci_high),
    ci_level: toNum(pd.ci_level),
    lag1_autocorr: toNum(pd.lag1_autocorr ?? raw.lag1_autocorr),
    integrated_autocorr_time: toNum(pd.integrated_autocorr_time),
    block_length: toNum(pd.block_length ?? raw.block_length),
    n_independent_blocks: toNum(pd.n_independent_blocks ?? raw.n_blocks),
    n_obs: toNum(pd.n_obs ?? raw.paired_hours),
    n_resamples: toNum(pd.n_resamples),
    seed: toNum(pd.seed),
  };

  return {
    ...(raw as unknown as SummaryData),
    primary_decision: mergedDecision,
    primary_horizon_h: mergedDecision.horizon_h ?? toNum(raw.primary_horizon_h),
    primary_horizon_min: mergedDecision.horizon_min ?? toNum(raw.primary_horizon_min),
    oxygen_unit: String(raw.oxygen_unit ?? 'mg/L'),
    paired_oxygen_and_sonar_hours: toNum(raw.paired_oxygen_and_sonar_hours ?? raw.paired_hours),
    observed_oxygen_hours: toNum(raw.observed_oxygen_hours),
    observed_oxygen_rows: toNum(raw.observed_oxygen_rows),
    total_hours: toNum(raw.total_hours),
    figures: Array.isArray(raw.figures) ? raw.figures.map(String) : [],
    horizons: Array.isArray(raw.horizons) ? raw.horizons.map(Number) : undefined,
    horizons_min: Array.isArray(raw.horizons_min) ? raw.horizons_min.map(Number) : undefined,
    horizon_labels:
      raw.horizon_labels && typeof raw.horizon_labels === 'object'
        ? (raw.horizon_labels as Record<string, string>)
        : undefined,
  };
}

function normalizeMetrics(raw: Record<string, unknown> | null): MetricsData | null {
  if (!raw || isPending(raw)) return null;
  const rawRows = (
    Array.isArray(raw.metrics) ? raw.metrics : Array.isArray(raw.rows) ? raw.rows : []
  ) as Record<string, unknown>[];

  const metrics: MetricRow[] = rawRows.map((r) => ({
    split: r.split ? String(r.split) : undefined,
    subset_name: String(r.subset_name ?? 'sensor_all_hours'),
    horizon_h: Number(r.horizon_h ?? 1),
    horizon_min: toNum(r.horizon_min),
    model_id: String(r.model_id ?? ''),
    oxygen_unit: r.oxygen_unit ? String(r.oxygen_unit) : undefined,
    n_origins: Number(r.n_origins ?? 0),
    n_total_eligible: toNum(r.n_total_eligible),
    n_missing_preds: toNum(r.n_missing_preds),
    mae: toNum(r.mae),
    rmse: toNum(r.rmse),
    bias: toNum(r.bias),
    coverage_80: toNum(r.coverage_80),
    coverage_90: toNum(r.coverage_90),
  }));

  const rawWeekly = (
    Array.isArray(raw.weekly_metrics)
      ? raw.weekly_metrics
      : Array.isArray(raw.weekly)
      ? raw.weekly
      : []
  ) as Record<string, unknown>[];

  const weeklyMap = new Map<string, WeeklyDeltaPoint>();
  for (const w of rawWeekly) {
    const weekStart = String(w.week_start_utc ?? w.week_start ?? '');
    const horizon = Number(w.horizon_h ?? 1);
    if (!weekStart) continue;
    const key = `${weekStart}|${horizon}`;
    const existing = weeklyMap.get(key) ?? {
      week_start_utc: weekStart,
      horizon_h: horizon,
      mae_t1: toNum(w.mae_t1),
      mae_t2: toNum(w.mae_t2),
      delta_mae: toNum(w.delta_mae_T1_minus_T2 ?? w.delta_mae),
      n_origins: Number(w.n_origins ?? 0),
    };
    const modelId = w.model_id ? String(w.model_id) : '';
    if (modelId === 'T1') existing.mae_t1 = toNum(w.mae);
    if (modelId === 'T2') existing.mae_t2 = toNum(w.mae);
    if (existing.delta_mae === null && w.delta_mae_T1_minus_T2 !== undefined) {
      existing.delta_mae = toNum(w.delta_mae_T1_minus_T2);
    }
    if (existing.delta_mae === null && existing.mae_t1 !== null && existing.mae_t2 !== null) {
      existing.delta_mae = existing.mae_t1 - existing.mae_t2;
    }
    if (existing.n_origins === 0) existing.n_origins = Number(w.n_origins ?? 0);
    weeklyMap.set(key, existing);
  }

  return {
    oxygen_unit: String(raw.oxygen_unit ?? 'mg/L'),
    cadence_minutes: toNum(raw.cadence_minutes),
    horizons: Array.isArray(raw.horizons) ? raw.horizons.map(Number) : [1, 3, 6, 12, 24],
    horizons_min: Array.isArray(raw.horizons_min) ? raw.horizons_min.map(Number) : undefined,
    horizon_labels:
      raw.horizon_labels && typeof raw.horizon_labels === 'object'
        ? (raw.horizon_labels as Record<string, string>)
        : undefined,
    metrics,
    weekly: Array.from(weeklyMap.values()).sort((a, b) =>
      a.week_start_utc.localeCompare(b.week_start_utc)
    ),
    comparisons: Array.isArray(raw.comparisons)
      ? (raw.comparisons as MetricsData['comparisons'])
      : [],
    early_warning:
      raw.early_warning && typeof raw.early_warning === 'object'
        ? (raw.early_warning as EarlyWarningBlock)
        : undefined,
    early_warning_all_thresholds:
      raw.early_warning_all_thresholds && typeof raw.early_warning_all_thresholds === 'object'
        ? (raw.early_warning_all_thresholds as Record<string, EarlyWarningThresholdGroup>)
        : undefined,
    missing_sonar_diagnostic:
      raw.missing_sonar_diagnostic && typeof raw.missing_sonar_diagnostic === 'object'
        ? (raw.missing_sonar_diagnostic as MetricsData['missing_sonar_diagnostic'])
        : null,
  };
}

function normalizeForecast(raw: Record<string, unknown> | null): ForecastData | null {
  if (!raw || isPending(raw)) return null;
  const rawByH = (
    raw.series_by_horizon && typeof raw.series_by_horizon === 'object'
      ? raw.series_by_horizon
      : raw.points_by_horizon && typeof raw.points_by_horizon === 'object'
      ? raw.points_by_horizon
      : null
  ) as Record<string, unknown> | null;

  const seriesByHorizon: Record<string, ForecastPoint[]> = {};
  if (rawByH) {
    for (const [hKey, list] of Object.entries(rawByH)) {
      if (!Array.isArray(list)) continue;
      seriesByHorizon[hKey] = list.map((item) => {
        const r = item as Record<string, unknown>;
        return {
          time_utc: String(r.time_utc ?? ''),
          horizon_h: Number(r.horizon_h ?? hKey),
          horizon_min: toNum(r.horizon_min),
          observed_oxygen: toNum(r.actual_oxygen ?? r.observed_oxygen),
          oxygen_observed: Boolean(
            r.oxygen_observed ?? (r.actual_oxygen !== null && r.actual_oxygen !== undefined)
          ),
          school_depth_m: toNum(r.school_depth_m),
          depth_spread_m: toNum(r.depth_spread_m),
          upper_share: toNum(r.upper_share),
          sonar_coverage: toNum(r.sonar_coverage),
          inlet_oxygen_value: toNum(r.inlet_oxygen_value),
          inlet_temperature_c: toNum(r.inlet_temperature_c),
          temperature_c: toNum(r.temperature_c),
          has_paired_sonar: Boolean(r.has_paired_sonar),
          P: toNum(r.P),
          S: toNum(r.S),
          OLS: toNum(r.OLS),
          X: toNum(r.X),
          X_plus: toNum(r.X_plus ?? r['X+']),
          X_plus_lag1: toNum(r.X_plus_lag1 ?? r['X+_lag1']),
          X_res: toNum(r.X_res),
          X_plus_res: toNum(r.X_plus_res ?? r['X+_res']),
          AquaPatch: toNum(r.AquaPatch),
          T0: toNum(r.T0),
          T1: toNum(r.T1),
          T2: toNum(r.T2),
          T2_lag1: toNum(r.T2_lag1),
          T0_28M: toNum(r.T0_28M),
          T1_28M: toNum(r.T1_28M),
          T2_28M: toNum(r.T2_28M),
          t1_q10: toNum(r.T1_q10 ?? r.t1_q10 ?? r.T1_q05),
          t1_q90: toNum(r.T1_q90 ?? r.t1_q90 ?? r.T1_q95),
          t2_q10: toNum(r.T2_q10 ?? r.t2_q10 ?? r.T2_q05),
          t2_q90: toNum(r.T2_q90 ?? r.t2_q90 ?? r.T2_q95),
          t1_28m_q10: toNum(r.T1_28M_q10 ?? r.t1_28m_q10 ?? r.T1_28M_q05),
          t1_28m_q90: toNum(r.T1_28M_q90 ?? r.t1_28m_q90 ?? r.T1_28M_q95),
          t2_28m_q10: toNum(r.T2_28M_q10 ?? r.t2_28m_q10 ?? r.T2_28M_q05),
          t2_28m_q90: toNum(r.T2_28M_q90 ?? r.t2_28m_q90 ?? r.T2_28M_q95),
        };
      });
    }
  }

  const horizons = Array.isArray(raw.horizons)
    ? raw.horizons.map(Number)
    : Object.keys(seriesByHorizon)
        .map(Number)
        .sort((a, b) => a - b);

  return {
    oxygen_unit: String(raw.oxygen_unit ?? 'mg/L'),
    primary_horizon_h: toNum(raw.primary_horizon_h) ?? horizons[0] ?? 1,
    primary_horizon_min: toNum(raw.primary_horizon_min),
    horizons,
    horizons_min: Array.isArray(raw.horizons_min) ? raw.horizons_min.map(Number) : undefined,
    horizon_labels:
      raw.horizon_labels && typeof raw.horizon_labels === 'object'
        ? (raw.horizon_labels as Record<string, string>)
        : undefined,
    models: Array.isArray(raw.models) ? raw.models.map(String) : undefined,
    split_boundaries:
      raw.split_boundaries && typeof raw.split_boundaries === 'object'
        ? (raw.split_boundaries as ForecastData['split_boundaries'])
        : {},
    early_warning_threshold: toNum(raw.early_warning_threshold),
    series_by_horizon: seriesByHorizon,
  };
}

function normalizeAudit(raw: Record<string, unknown> | null): AuditData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as AuditData;
}

function normalizeVision(raw: Record<string, unknown> | null): VisionData | null {
  if (!raw || isPending(raw)) return null;
  return raw as unknown as VisionData;
}

function normalizeProvenance(raw: Record<string, unknown> | null): ProvenanceData | null {
  if (!raw || isPending(raw)) return null;
  const dataManifest = Array.isArray(raw.data_manifest)
    ? raw.data_manifest
    : Array.isArray(raw.manifest)
    ? raw.manifest
    : [];
  const troutManifest = Array.isArray(raw.trout_manifest) ? raw.trout_manifest : [];
  const visionManifest = Array.isArray(raw.vision_manifest) ? raw.vision_manifest : [];
  const visionExpandedManifest = Array.isArray(raw.vision_expanded_manifest)
    ? raw.vision_expanded_manifest
    : [];
  const highfreqManifest = Array.isArray(raw.highfreq_manifest) ? raw.highfreq_manifest : [];
  const feedingManifest = Array.isArray(raw.feeding_manifest) ? raw.feeding_manifest : [];
  const iotRawOpsManifest = Array.isArray(raw.iot_raw_ops_manifest) ? raw.iot_raw_ops_manifest : [];
  const externalManifest = Array.isArray(raw.external_validation_manifest)
    ? raw.external_validation_manifest
    : [];
  const continuousManifest = Array.isArray(raw.continuous_video_manifest)
    ? raw.continuous_video_manifest
    : [];
  const allEntries = Array.isArray(raw.all_manifest_entries) ? raw.all_manifest_entries : undefined;

  const fallbackTotal =
    dataManifest.length +
    troutManifest.length +
    visionManifest.length +
    visionExpandedManifest.length +
    highfreqManifest.length +
    feedingManifest.length +
    continuousManifest.length +
    iotRawOpsManifest.length +
    externalManifest.length;

  return {
    exported_utc: raw.exported_utc ? String(raw.exported_utc) : undefined,
    manifest_group_counts:
      raw.manifest_group_counts && typeof raw.manifest_group_counts === 'object'
        ? (raw.manifest_group_counts as Record<string, number>)
        : undefined,
    data_manifest_count: Number(raw.data_manifest_count ?? dataManifest.length),
    data_manifest: dataManifest as ProvenanceData['data_manifest'],
    trout_manifest_count: Number(raw.trout_manifest_count ?? troutManifest.length),
    trout_manifest: troutManifest as ProvenanceData['trout_manifest'],
    vision_manifest_count: Number(raw.vision_manifest_count ?? visionManifest.length),
    vision_manifest: visionManifest as ProvenanceData['vision_manifest'],
    vision_expanded_manifest_count: Number(
      raw.vision_expanded_manifest_count ?? visionExpandedManifest.length
    ),
    vision_expanded_manifest:
      visionExpandedManifest as ProvenanceData['vision_expanded_manifest'],
    highfreq_manifest_count: Number(raw.highfreq_manifest_count ?? highfreqManifest.length),
    highfreq_manifest: highfreqManifest as ProvenanceData['highfreq_manifest'],
    feeding_manifest_count: Number(raw.feeding_manifest_count ?? feedingManifest.length),
    feeding_manifest: feedingManifest as ProvenanceData['feeding_manifest'],
    continuous_video_manifest_count: Number(
      raw.continuous_video_manifest_count ?? continuousManifest.length
    ),
    continuous_video_manifest: continuousManifest as ProvenanceData['continuous_video_manifest'],
    iot_raw_ops_manifest_count: Number(
      raw.iot_raw_ops_manifest_count ?? iotRawOpsManifest.length
    ),
    iot_raw_ops_manifest: iotRawOpsManifest as ProvenanceData['iot_raw_ops_manifest'],
    external_validation_manifest_count: Number(
      raw.external_validation_manifest_count ?? externalManifest.length
    ),
    external_validation_manifest:
      externalManifest as ProvenanceData['external_validation_manifest'],
    all_manifest_entries: allEntries as ProvenanceData['all_manifest_entries'],
    total_manifest_entries: Number(
      raw.total_manifest_entries ?? (allEntries ? allEntries.length : fallbackTotal)
    ),
    benchmark_config:
      raw.benchmark_config && typeof raw.benchmark_config === 'object'
        ? (raw.benchmark_config as ProvenanceData['benchmark_config'])
        : {},
    package_versions:
      raw.package_versions && typeof raw.package_versions === 'object'
        ? (raw.package_versions as Record<string, string>)
        : {},
  };
}

interface DatasetSlice {
  summary: SummaryData | null;
  metrics: MetricsData | null;
  forecast: ForecastData | null;
  audit: AuditData | null;
}

export type FishstralDataWithVideos = FishstralBundle & {
  videoUrl: (filename: string) => string;
};

export function useFishstralData(): FishstralDataWithVideos {
  const [loading, setLoading] = useState(true);
  const [datasetLoading, setDatasetLoading] = useState(false);
  const [dataSource, setDataSource] = useState<DataSourceMode>('empty');
  const [apiLive, setApiLive] = useState(false);
  const [availableFigures, setAvailableFigures] = useState<string[]>([]);
  const [datasets, setDatasets] = useState<DatasetsIndex | null>(null);
  const [activeDatasetId, setActiveDatasetIdState] = useState<DatasetId>('preore_20min');
  const [aerationReplay, setAerationReplay] = useState<AerationReplayData | null>(null);
  const [track2Camera, setTrack2Camera] = useState<Track2CameraData | null>(null);
  const [timestralOps, setTimestralOps] = useState<TimestralOpsData | null>(null);
  const [conformalTrigger, setConformalTrigger] = useState<ConformalTriggerData | null>(null);
  const [yoloV2, setYoloV2] = useState<YoloV2Data | null>(null);
  const [safetySupervisor, setSafetySupervisor] = useState<SafetySupervisorData | null>(null);
  const [virtualProbe, setVirtualProbe] = useState<VirtualProbeData | null>(null);
  const [mpcBenchmark, setMpcBenchmark] = useState<MpcBenchmarkData | null>(null);
  const [externalValidation, setExternalValidation] = useState<ExternalValidationData | null>(null);
  const [pilotProtocol, setPilotProtocol] = useState<PilotProtocolData | null>(null);
  const [vision, setVision] = useState<VisionData | null>(null);
  const [provenance, setProvenance] = useState<ProvenanceData | null>(null);
  const [activeSlice, setActiveSlice] = useState<DatasetSlice>({
    summary: null,
    metrics: null,
    forecast: null,
    audit: null,
  });
  const [reloadTick, setReloadTick] = useState(0);

  const cacheRef = useRef<Map<DatasetId, DatasetSlice>>(new Map());
  const globalLoadedRef = useRef(false);

  const fetchDatasetSlice = useCallback(
    async (id: DatasetId, useApi: boolean): Promise<DatasetSlice> => {
      const base = import.meta.env.BASE_URL;
      const urls = useApi
        ? [
            `/api/datasets/${id}/summary`,
            `/api/datasets/${id}/metrics`,
            `/api/datasets/${id}/forecast`,
            `/api/datasets/${id}/audit`,
          ]
        : [
            `${base}data/${id}/summary.json`,
            `${base}data/${id}/metrics.json`,
            `${base}data/${id}/forecast_series.json`,
            `${base}data/${id}/audit.json`,
          ];

      const [rawSummary, rawMetrics, rawForecast, rawAudit] = await Promise.all([
        fetchJsonSafe(urls[0], 3500),
        fetchJsonSafe(urls[1], 4000),
        fetchJsonSafe(urls[2], 7000),
        fetchJsonSafe(urls[3], 3500),
      ]);

      return {
        summary: normalizeSummary(rawSummary),
        metrics: normalizeMetrics(rawMetrics),
        forecast: normalizeForecast(rawForecast),
        audit: normalizeAudit(rawAudit),
      };
    },
    []
  );

  const refresh = useCallback(() => {
    cacheRef.current.clear();
    globalLoadedRef.current = false;
    setReloadTick((t) => t + 1);
  }, []);

  const setActiveDatasetId = useCallback((id: DatasetId) => {
    setActiveDatasetIdState(id);
  }, []);

  useEffect(() => {
    let active = true;

    async function loadInitial() {
      setLoading(true);
      const staticOnly = import.meta.env.VITE_STATIC_ONLY === 'true';
      const health = staticOnly ? null : await fetchJsonSafe('/api/health', 1200);
      const live = Boolean(health && health.status === 'ok' && health.service === 'fishstral');
      if (!active) return;

      setApiLive(live);

      const base = import.meta.env.BASE_URL;
      const globalUrls = live
        ? [
            '/api/datasets',
            '/api/aeration-replay',
            '/api/track2-camera',
            '/api/timestral-ops',
            '/api/conformal-trigger',
            '/api/yolo-v2',
            '/api/safety-supervisor',
            '/api/virtual-probe',
            '/api/mpc-benchmark',
            '/api/external-validation',
            '/api/pilot-protocol',
            '/api/vision',
            '/api/provenance',
          ]
        : [
            `${base}data/datasets.json`,
            `${base}data/aeration_replay.json`,
            `${base}data/track2_camera.json`,
            `${base}data/timestral_ops.json`,
            `${base}data/conformal_trigger.json`,
            `${base}data/yolo_v2.json`,
            `${base}data/safety_supervisor.json`,
            `${base}data/virtual_probe.json`,
            `${base}data/mpc_benchmark.json`,
            `${base}data/external_validation.json`,
            `${base}data/pilot_protocol.json`,
            `${base}data/vision.json`,
            `${base}data/provenance.json`,
          ];

      const [
        rawDatasets,
        rawReplay,
        rawTrack2,
        rawTimestralOps,
        rawConformal,
        rawYoloV2,
        rawSafety,
        rawVirtualProbe,
        rawMpc,
        rawExternal,
        rawPilot,
        rawVision,
        rawProvenance,
        slice,
      ] = await Promise.all([
        fetchJsonSafe(globalUrls[0], 2500),
        fetchJsonSafe(globalUrls[1], 3000),
        fetchJsonSafe(globalUrls[2], 4000),
        fetchJsonSafe(globalUrls[3], 4000),
        fetchJsonSafe(globalUrls[4], 4000),
        fetchJsonSafe(globalUrls[5], 3500),
        fetchJsonSafe(globalUrls[6], 4000),
        fetchJsonSafe(globalUrls[7], 3500),
        fetchJsonSafe(globalUrls[8], 3500),
        fetchJsonSafe(globalUrls[9], 3500),
        fetchJsonSafe(globalUrls[10], 2500),
        fetchJsonSafe(globalUrls[11], 3500),
        fetchJsonSafe(globalUrls[12], 3500),
        fetchDatasetSlice(activeDatasetId, live),
      ]);

      if (!active) return;

      const normDatasets = normalizeDatasets(rawDatasets);
      const normReplay = normalizeAerationReplay(rawReplay);
      const normTrack2 = normalizeTrack2Camera(rawTrack2);
      const normTimestralOps = normalizeTimestralOps(rawTimestralOps);
      const normConformal = normalizeConformalTrigger(rawConformal);
      const normYoloV2 = normalizeYoloV2(rawYoloV2);
      const normSafety = normalizeSafetySupervisor(rawSafety);
      const normVirtualProbe = normalizeVirtualProbe(rawVirtualProbe);
      const normMpc = normalizeMpcBenchmark(rawMpc);
      const normExternal = normalizeExternalValidation(rawExternal);
      const normPilot = normalizePilotProtocol(rawPilot);
      const normVision = normalizeVision(rawVision);
      const normProvenance = normalizeProvenance(rawProvenance);

      let figs: string[] = [];
      if (Array.isArray(health?.figures)) {
        figs = health.figures.map(String);
      } else if (slice.summary?.figures && slice.summary.figures.length > 0) {
        figs = slice.summary.figures;
      }

      cacheRef.current.set(activeDatasetId, slice);
      globalLoadedRef.current = true;

      const hasAny = Boolean(
        slice.summary ||
          slice.metrics ||
          slice.forecast ||
          slice.audit ||
          normReplay ||
          normTrack2 ||
          normTimestralOps ||
          normConformal ||
          normYoloV2 ||
          normSafety ||
          normVirtualProbe ||
          normMpc ||
          normExternal ||
          normVision ||
          normProvenance
      );

      setDatasets(normDatasets);
      setAerationReplay(normReplay);
      setTrack2Camera(normTrack2);
      setTimestralOps(normTimestralOps);
      setConformalTrigger(normConformal);
      setYoloV2(normYoloV2);
      setSafetySupervisor(normSafety);
      setVirtualProbe(normVirtualProbe);
      setMpcBenchmark(normMpc);
      setExternalValidation(normExternal);
      setPilotProtocol(normPilot);
      setVision(normVision);
      setProvenance(normProvenance);
      setActiveSlice(slice);
      setAvailableFigures(figs);
      setDataSource(live ? 'api' : hasAny ? 'static' : 'empty');
      setLoading(false);
    }

    void loadInitial();
    return () => {
      active = false;
    };
    // Intentionally keyed on reloadTick; dataset switching uses cache below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reloadTick, fetchDatasetSlice]);

  useEffect(() => {
    if (!globalLoadedRef.current) return;
    const cached = cacheRef.current.get(activeDatasetId);
    if (cached) {
      setActiveSlice(cached);
      return;
    }

    let active = true;
    async function loadDataset() {
      setDatasetLoading(true);
      const slice = await fetchDatasetSlice(activeDatasetId, apiLive);
      if (!active) return;
      cacheRef.current.set(activeDatasetId, slice);
      setActiveSlice(slice);
      setDatasetLoading(false);
    }

    void loadDataset();
    return () => {
      active = false;
    };
  }, [activeDatasetId, apiLive, fetchDatasetSlice]);

  const activeDatasetMeta = useMemo<DatasetEntry | null>(() => {
    if (!datasets?.datasets) return null;
    return datasets.datasets.find((d) => d.id === activeDatasetId) ?? null;
  }, [datasets, activeDatasetId]);

  const figureUrl = useCallback(
    (filename: string) => {
      if (dataSource === 'api') return `/api/figures/${encodeURIComponent(filename)}`;
      return `${import.meta.env.BASE_URL}figures/${encodeURIComponent(filename)}`;
    },
    [dataSource]
  );

  const videoUrl = useCallback(
    (filename: string) => {
      if (dataSource === 'api') return `/api/videos/${encodeURIComponent(filename)}`;
      return `${import.meta.env.BASE_URL}videos/${encodeURIComponent(filename)}`;
    },
    [dataSource]
  );

  return {
    loading,
    datasetLoading,
    dataSource,
    availableFigures,
    datasets,
    activeDatasetId,
    activeDatasetMeta,
    setActiveDatasetId,
    aerationReplay,
    track2Camera,
    timestralOps,
    conformalTrigger,
    yoloV2,
    safetySupervisor,
    virtualProbe,
    mpcBenchmark,
    externalValidation,
    pilotProtocol,
    summary: activeSlice.summary,
    metrics: activeSlice.metrics,
    forecast: activeSlice.forecast,
    audit: activeSlice.audit,
    vision,
    provenance,
    refresh,
    figureUrl,
    videoUrl,
  };
}
