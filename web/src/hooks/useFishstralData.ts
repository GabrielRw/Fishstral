import { useCallback, useEffect, useState } from 'react';
import type {
  AuditData,
  DataSourceMode,
  FishstralBundle,
  ForecastData,
  ForecastPoint,
  MetricRow,
  MetricsData,
  ProvenanceData,
  SummaryData,
  VisionData,
  WeeklyDeltaPoint,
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

async function fetchJsonSafe(url: string, timeoutMs = 1500): Promise<Record<string, unknown> | null> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: controller.signal, headers: { Accept: 'application/json' } });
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

function normalizeSummary(raw: Record<string, unknown> | null): SummaryData | null {
  if (!raw || isPending(raw)) return null;
  const pd =
    raw.primary_decision && typeof raw.primary_decision === 'object'
      ? (raw.primary_decision as Record<string, unknown>)
      : {};

  const mergedDecision = {
    horizon_h: toNum(pd.horizon_h ?? raw.primary_horizon_h),
    verdict: (pd.verdict ?? raw.verdict ?? 'inconclusive') as string,
    verdict_reason: (pd.verdict_reason ?? raw.verdict_reason ?? raw.decision_rule ?? null) as string | null,
    delta_mae: toNum(pd.delta_mae ?? raw.delta_mae),
    ci_low: toNum(pd.ci_low ?? raw.ci_low),
    ci_high: toNum(pd.ci_high ?? raw.ci_high),
    lag1_autocorr: toNum(pd.lag1_autocorr ?? raw.lag1_autocorr),
    block_length: toNum(pd.block_length ?? raw.block_length),
    n_independent_blocks: toNum(pd.n_independent_blocks ?? raw.n_blocks),
    mae_a: toNum(pd.mae_a ?? raw.t1_mae),
    mae_b: toNum(pd.mae_b ?? raw.t2_mae),
    n_obs: toNum(pd.n_obs ?? raw.paired_hours),
    n_resamples: toNum(pd.n_resamples),
    seed: toNum(pd.seed),
  };

  return {
    ...(raw as unknown as SummaryData),
    primary_decision: mergedDecision,
    primary_horizon_h: mergedDecision.horizon_h ?? toNum(raw.primary_horizon_h),
    oxygen_unit: String(raw.oxygen_unit ?? 'pct_sat'),
    paired_oxygen_and_sonar_hours: toNum(raw.paired_oxygen_and_sonar_hours ?? raw.paired_hours),
    observed_oxygen_hours: toNum(raw.observed_oxygen_hours),
    total_hours: toNum(raw.total_hours),
    figures: Array.isArray(raw.figures) ? raw.figures.map(String) : [],
  };
}

function normalizeMetrics(raw: Record<string, unknown> | null): MetricsData | null {
  if (!raw || isPending(raw)) return null;
  const rawRows = (Array.isArray(raw.metrics) ? raw.metrics : Array.isArray(raw.rows) ? raw.rows : []) as Record<
    string,
    unknown
  >[];

  const metrics: MetricRow[] = rawRows.map((r) => ({
    split: r.split ? String(r.split) : undefined,
    subset_name: String(r.subset_name ?? 'paired_sonar'),
    horizon_h: Number(r.horizon_h ?? 1),
    model_id: String(r.model_id ?? ''),
    oxygen_unit: r.oxygen_unit ? String(r.oxygen_unit) : undefined,
    n_origins: Number(r.n_origins ?? 0),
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
    oxygen_unit: String(raw.oxygen_unit ?? 'pct_sat'),
    horizons: Array.isArray(raw.horizons) ? raw.horizons.map(Number) : [1, 3, 6, 12, 24],
    metrics,
    weekly: Array.from(weeklyMap.values()).sort((a, b) =>
      a.week_start_utc.localeCompare(b.week_start_utc)
    ),
    comparisons: Array.isArray(raw.comparisons)
      ? (raw.comparisons as MetricsData['comparisons'])
      : [],
    early_warning:
      raw.early_warning && typeof raw.early_warning === 'object'
        ? (raw.early_warning as Record<string, unknown>)
        : undefined,
    missing_sonar_diagnostic:
      raw.missing_sonar_diagnostic && typeof raw.missing_sonar_diagnostic === 'object'
        ? (raw.missing_sonar_diagnostic as MetricsData['missing_sonar_diagnostic'])
        : null,
  };
}

function normalizeForecast(raw: Record<string, unknown> | null): ForecastData | null {
  if (!raw || isPending(raw)) return null;
  const rawByH =
    (raw.series_by_horizon && typeof raw.series_by_horizon === 'object'
      ? raw.series_by_horizon
      : raw.points_by_horizon && typeof raw.points_by_horizon === 'object'
      ? raw.points_by_horizon
      : null) as Record<string, unknown> | null;

  const seriesByHorizon: Record<string, ForecastPoint[]> = {};
  if (rawByH) {
    for (const [hKey, list] of Object.entries(rawByH)) {
      if (!Array.isArray(list)) continue;
      seriesByHorizon[hKey] = list.map((item) => {
        const r = item as Record<string, unknown>;
        return {
          time_utc: String(r.time_utc ?? ''),
          horizon_h: Number(r.horizon_h ?? hKey),
          observed_oxygen: toNum(r.actual_oxygen ?? r.observed_oxygen),
          oxygen_observed: Boolean(
            r.oxygen_observed ?? (r.actual_oxygen !== null && r.actual_oxygen !== undefined)
          ),
          school_depth_m: toNum(r.school_depth_m),
          depth_spread_m: toNum(r.depth_spread_m),
          upper_share: toNum(r.upper_share),
          sonar_coverage: toNum(r.sonar_coverage),
          has_paired_sonar: Boolean(r.has_paired_sonar),
          P: toNum(r.P),
          S: toNum(r.S),
          X: toNum(r.X),
          X_plus: toNum(r.X_plus ?? r['X+']),
          X_plus_lag1: toNum(r.X_plus_lag1 ?? r['X+_lag1']),
          T0: toNum(r.T0),
          T1: toNum(r.T1),
          T2: toNum(r.T2),
          T2_lag1: toNum(r.T2_lag1),
          t1_q10: toNum(r.T1_q10 ?? r.t1_q10 ?? r.T1_q05),
          t1_q90: toNum(r.T1_q90 ?? r.t1_q90 ?? r.T1_q95),
          t2_q10: toNum(r.T2_q10 ?? r.t2_q10 ?? r.T2_q05),
          t2_q90: toNum(r.T2_q90 ?? r.t2_q90 ?? r.T2_q95),
        };
      });
    }
  }

  const horizons = Array.isArray(raw.horizons)
    ? raw.horizons.map(Number)
    : Object.keys(seriesByHorizon).map(Number).sort((a, b) => a - b);

  return {
    oxygen_unit: String(raw.oxygen_unit ?? 'pct_sat'),
    primary_horizon_h: toNum(raw.primary_horizon_h) ?? horizons[0] ?? 1,
    horizons,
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
  const visionManifest = Array.isArray(raw.vision_manifest) ? raw.vision_manifest : [];
  return {
    exported_utc: raw.exported_utc ? String(raw.exported_utc) : undefined,
    data_manifest_count: Number(raw.data_manifest_count ?? dataManifest.length),
    data_manifest: dataManifest as ProvenanceData['data_manifest'],
    vision_manifest_count: Number(raw.vision_manifest_count ?? visionManifest.length),
    vision_manifest: visionManifest as ProvenanceData['vision_manifest'],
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

export function useFishstralData(): FishstralBundle {
  const [loading, setLoading] = useState(true);
  const [dataSource, setDataSource] = useState<DataSourceMode>('empty');
  const [availableFigures, setAvailableFigures] = useState<string[]>([]);
  const [summary, setSummary] = useState<SummaryData | null>(null);
  const [metrics, setMetrics] = useState<MetricsData | null>(null);
  const [forecast, setForecast] = useState<ForecastData | null>(null);
  const [audit, setAudit] = useState<AuditData | null>(null);
  const [vision, setVision] = useState<VisionData | null>(null);
  const [provenance, setProvenance] = useState<ProvenanceData | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  const refresh = useCallback(() => {
    setReloadTick((t) => t + 1);
  }, []);

  useEffect(() => {
    let active = true;

    async function load() {
      setLoading(true);
      const health = await fetchJsonSafe('/api/health', 1200);
      const apiLive = Boolean(health && health.status === 'ok' && health.service === 'fishstral');

      if (!active) return;

      let rawSummary: Record<string, unknown> | null = null;
      let rawMetrics: Record<string, unknown> | null = null;
      let rawForecast: Record<string, unknown> | null = null;
      let rawAudit: Record<string, unknown> | null = null;
      let rawVision: Record<string, unknown> | null = null;
      let rawProvenance: Record<string, unknown> | null = null;
      let figs: string[] = [];

      if (apiLive) {
        [rawSummary, rawMetrics, rawForecast, rawAudit, rawVision, rawProvenance] =
          await Promise.all([
            fetchJsonSafe('/api/summary', 2500),
            fetchJsonSafe('/api/metrics', 2500),
            fetchJsonSafe('/api/forecast', 4000),
            fetchJsonSafe('/api/audit', 2500),
            fetchJsonSafe('/api/vision', 2500),
            fetchJsonSafe('/api/provenance', 2500),
          ]);
        if (Array.isArray(health?.figures)) {
          figs = health.figures.map(String);
        }
      } else {
        [rawSummary, rawMetrics, rawForecast, rawAudit, rawVision, rawProvenance] =
          await Promise.all([
            fetchJsonSafe('/data/summary.json', 2500),
            fetchJsonSafe('/data/metrics.json', 2500),
            fetchJsonSafe('/data/forecast_series.json', 4000),
            fetchJsonSafe('/data/audit.json', 2500),
            fetchJsonSafe('/data/vision.json', 2500),
            fetchJsonSafe('/data/provenance.json', 2500),
          ]);
        if (rawSummary && Array.isArray(rawSummary.figures)) {
          figs = rawSummary.figures.map(String);
        }
      }

      if (!active) return;

      const normSummary = normalizeSummary(rawSummary);
      const normMetrics = normalizeMetrics(rawMetrics);
      const normForecast = normalizeForecast(rawForecast);
      const normAudit = normalizeAudit(rawAudit);
      const normVision = normalizeVision(rawVision);
      const normProvenance = normalizeProvenance(rawProvenance);

      const hasAny = Boolean(
        normSummary || normMetrics || normForecast || normAudit || normVision || normProvenance
      );

      setSummary(normSummary);
      setMetrics(normMetrics);
      setForecast(normForecast);
      setAudit(normAudit);
      setVision(normVision);
      setProvenance(normProvenance);
      setAvailableFigures(figs);
      setDataSource(apiLive ? 'api' : hasAny ? 'static' : 'empty');
      setLoading(false);
    }

    void load();
    return () => {
      active = false;
    };
  }, [reloadTick]);

  const figureUrl = useCallback(
    (filename: string) => {
      if (dataSource === 'api') return `/api/figures/${encodeURIComponent(filename)}`;
      return `/figures/${encodeURIComponent(filename)}`;
    },
    [dataSource]
  );

  return {
    loading,
    dataSource,
    availableFigures,
    summary,
    metrics,
    forecast,
    audit,
    vision,
    provenance,
    refresh,
    figureUrl,
  };
}
