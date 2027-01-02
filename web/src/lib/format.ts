import type { DatasetId, ForecastPoint, ManifestGroupKey } from './types';

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
  fallback = 'n/a'
): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return fallback;
  }
  return value.toFixed(digits);
}

export function formatSigned(
  value: number | null | undefined,
  digits = 2,
  fallback = 'n/a'
): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return fallback;
  }
  const prefix = value > 0 ? '+' : '';
  return `${prefix}${value.toFixed(digits)}`;
}

export function formatPercent(
  ratio: number | null | undefined,
  digits = 1,
  fallback = 'n/a'
): string {
  if (ratio === null || ratio === undefined || Number.isNaN(ratio) || !Number.isFinite(ratio)) {
    return fallback;
  }
  return `${(ratio * 100).toFixed(digits)}%`;
}

export function formatInteger(
  value: number | null | undefined,
  fallback = 'n/a'
): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.round(value).toLocaleString('en-US');
}

export function formatBytes(value: number | string | null | undefined): string {
  const num = typeof value === 'string' ? Number(value) : value;
  if (num === null || num === undefined || Number.isNaN(num) || !Number.isFinite(num)) {
    return 'n/a';
  }
  if (num < 1024) return `${Math.round(num)} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatUnitLabel(unit: string | null | undefined): string {
  if (!unit) return 'pct saturation';
  if (unit === 'pct_sat') return 'pct saturation';
  if (unit === 'mg_L' || unit === 'mg/L') return 'mg/L';
  return unit.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatHorizonLabel(
  horizonH: number | null | undefined,
  horizonLabels?: Record<string, string>,
  horizonMin?: number | null
): string {
  if (horizonLabels && horizonH !== null && horizonH !== undefined) {
    const exact = horizonLabels[String(horizonH)];
    if (exact) return exact;
    const oneDec = horizonLabels[horizonH.toFixed(1)];
    if (oneDec) return oneDec;
    for (const [k, label] of Object.entries(horizonLabels)) {
      if (Math.abs(Number(k) - horizonH) < 0.005) return label;
    }
  }
  if (horizonMin !== null && horizonMin !== undefined && Number.isFinite(horizonMin)) {
    if (horizonMin >= 180 && horizonMin % 60 === 0) {
      return `${Math.round(horizonMin)} min`;
    }
    if (horizonMin < 180) {
      return `${Math.round(horizonMin)} min`;
    }
    return `${Math.round(horizonMin / 60)} h`;
  }
  if (horizonH === null || horizonH === undefined || !Number.isFinite(horizonH)) {
    return 'n/a';
  }
  if (horizonH < 1) {
    return `${Math.round(horizonH * 60)} min`;
  }
  if (Math.abs(horizonH - Math.round(horizonH)) < 0.005) {
    return `${Math.round(horizonH)} h`;
  }
  return `${Math.round(horizonH * 60)} min`;
}

export function lookupHorizonSeries(
  seriesByHorizon: Record<string, ForecastPoint[]> | undefined,
  horizonH: number
): ForecastPoint[] {
  if (!seriesByHorizon) return [];
  if (seriesByHorizon[String(horizonH)]) return seriesByHorizon[String(horizonH)];
  if (seriesByHorizon[horizonH.toFixed(1)]) return seriesByHorizon[horizonH.toFixed(1)];
  for (const [key, list] of Object.entries(seriesByHorizon)) {
    if (Math.abs(Number(key) - horizonH) < 0.005) {
      return list;
    }
  }
  return [];
}

export function formatUtcShort(iso: string | null | undefined): string {
  if (!iso) return 'n/a';
  const cleaned = iso.replace('T', ' ').replace('Z', ' UTC');
  return cleaned.length > 20 ? `${cleaned.slice(0, 16)} UTC` : cleaned;
}

export function formatUtcTick(iso: string | null | undefined, includeTime = false): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso.slice(5, 10).replace(/-/g, '/');
  const month = dt.toLocaleString('en-US', { month: 'short', timeZone: 'UTC' });
  const day = dt.getUTCDate();
  if (includeTime) {
    const hh = String(dt.getUTCHours()).padStart(2, '0');
    const mm = String(dt.getUTCMinutes()).padStart(2, '0');
    return `${month} ${day} ${hh}:${mm}`;
  }
  return `${month} ${day}`;
}

export function formatVerdictLabel(verdict: string | null | undefined): string {
  if (!verdict) return 'Pending';
  const lower = verdict.toLowerCase();
  if (lower === 'positive') return 'Positive';
  if (lower === 'negative') return 'Negative';
  if (lower === 'inconclusive') return 'Inconclusive';
  return 'Pending';
}

export function formatVerdictReason(reason: string | null | undefined): string {
  if (!reason) return 'Awaiting benchmark evaluation output.';
  const map: Record<string, string> = {
    ci_strictly_above_zero: 'The 95% block bootstrap confidence interval lies strictly above zero.',
    ci_strictly_below_zero: 'The 95% block bootstrap confidence interval lies strictly below zero.',
    ci_spans_zero: 'The 95% block bootstrap confidence interval spans zero.',
    fewer_than_8_independent_blocks:
      'Fewer than 8 independent temporal blocks were available after accounting for autocorrelation.',
  };
  return map[reason] ?? reason.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatModelName(modelId: string): string {
  const names: Record<string, string> = {
    P: 'Persistence (P)',
    S: 'Seasonal 24 h (S)',
    OLS: 'Ridge linear (OLS)',
    X: 'XGBoost sensor only (X)',
    'X+': 'XGBoost with behavior (X+)',
    X_plus: 'XGBoost with behavior (X+)',
    'X+_lag1': 'XGBoost delayed behavior (X+ lag 1)',
    X_plus_lag1: 'XGBoost delayed behavior (X+ lag 1)',
    X_res: 'Residual XGBoost sensor (X res)',
    'X+_res': 'Residual XGBoost behavior (X+ res)',
    X_plus_res: 'Residual XGBoost behavior (X+ res)',
    AquaPatch: 'AquaPatch baseline',
    T0: 'Timestral 5M univariate (T0)',
    T1: 'Timestral 5M sensor only (T1)',
    T2: 'Timestral 5M behavior informed (T2)',
    T2_lag1: 'Timestral 5M delayed behavior (T2 lag 1)',
    T0_28M: 'Timestral 28M univariate (T0 28M)',
    T1_28M: 'Timestral 28M sensor only (T1 28M)',
    T2_28M: 'Timestral 28M behavior informed (T2 28M)',
  };
  return names[modelId] ?? modelId.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatModelShort(modelId: string | null | undefined): string {
  if (!modelId) return 'n/a';
  const map: Record<string, string> = {
    P: 'P',
    S: 'S',
    OLS: 'OLS',
    X: 'X',
    'X+': 'X+',
    X_plus: 'X+',
    X_res: 'X res',
    'X+_res': 'X+ res',
    X_plus_res: 'X+ res',
    AquaPatch: 'AquaPatch',
    T0: 'T0 (5M)',
    T1: 'T1 (5M)',
    T2: 'T2 (5M)',
    T2_lag1: 'T2 lag 1',
    T0_28M: 'T0 (28M)',
    T1_28M: 'T1 (28M)',
    T2_28M: 'T2 (28M)',
  };
  return map[modelId] ?? modelId.replace(/_/g, ' ');
}

export function formatSubsetName(subset: string): string {
  const map: Record<string, string> = {
    paired_sonar: 'Paired sonar hours',
    sensor_all_hours: 'All observed oxygen hours',
    all_observed_oxygen: 'All observed oxygen hours',
    all_hours: 'All observed oxygen hours',
    sonar_missing: 'Missing sonar hours',
  };
  return map[subset] ?? subset.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatQualityFlag(flag: string): string {
  if (!flag || flag.trim() === '') return 'clean';
  return flag.replace(/;/g, ', ').replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatPValue(value: number | null | undefined, fallback = 'n/a'): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return fallback;
  }
  if (value < 0.0001) return '< 0.0001';
  return value.toFixed(4);
}

export function formatDatasetShortLabel(id: DatasetId): string {
  if (id === 'preore_20min') return 'Preore 20 min';
  if (id === 'iot_5min') return 'IoT 5 min';
  if (id === 'preore') return 'Preore 1 h';
  if (id === 'gifas') return 'GIFAS sea cage';
  return 'Royer subset';
}

export function formatManifestGroupLabel(group: ManifestGroupKey | 'all' | string): string {
  const map: Record<string, string> = {
    all: 'All',
    gifas: 'GIFAS',
    trout: 'Trout',
    vision: 'Vision',
    vision_expanded: 'Vision v2',
    highfreq: 'High freq',
    feeding: 'Feeding',
    continuous_video: 'Continuous',
    iot_raw_ops: 'Oman raw 1 min',
    external_validation: 'External',
  };
  return map[group] ?? group.replace(/_/g, ' ');
}

export function formatComparisonLabel(comp: {
  comparison?: string | null;
  model_a?: string | null;
  model_b?: string | null;
}): string {
  if (comp.comparison === 'strongest_baseline_minus_best_timestral') {
    return `Best baseline (${formatModelShort(comp.model_a)}) minus best Timestral (${formatModelShort(comp.model_b)})`;
  }
  if (comp.comparison === 'strongest_baseline_minus_T2') {
    return `Best baseline (${formatModelShort(comp.model_a)}) minus T2 (5M)`;
  }
  if (comp.model_a && comp.model_b) {
    return `${formatModelShort(comp.model_a)} minus ${formatModelShort(comp.model_b)}`;
  }
  return (comp.comparison ?? 'Comparison').replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatThresholdKey(key: string): string {
  const map: Record<string, string> = {
    dev_val_p10: 'Dev plus val p10',
    operational_8_5: 'Operational 8.5 mg/L',
    welfare_7_0: 'Welfare 7.0 mg/L',
    p05_dev_val: '5th percentile (dev and val)',
    p10_dev_val: '10th percentile (dev and val)',
    ref_7mg_l: '7.0 mg/L reference',
  };
  return map[key] ?? key.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatClassifierName(key: string): string {
  const map: Record<string, string> = {
    flow_mean_baseline: 'Mean optical flow baseline',
    diff_mean_baseline: 'Mean frame diff baseline',
    logistic_regression: 'Logistic regression',
    random_forest: 'Random forest',
  };
  return map[key] ?? key.replace(/_/g, ' ');
}

export function formatFaultName(key: string): string {
  const map: Record<string, string> = {
    sudden_freeze_lethargy: 'Sudden freeze lethargy',
    panic_burst_shock: 'Panic burst shock',
    surface_crowding_ramp: 'Surface crowding ramp',
    inlet_piling_shift: 'Inlet piling shift',
  };
  return map[key] ?? key.replace(/_/g, ' ');
}

export function formatFeatureName(key: string): string {
  const map: Record<string, string> = {
    inlet_crowding_index: 'Inlet crowding index',
    spatial_entropy: 'Spatial entropy (3x3 grid)',
    surface_zone_share: 'Surface zone share',
    school_dispersion_norm: 'School dispersion (normalized)',
    optical_flow_mean_px: 'Optical flow mean (px)',
    optical_flow_p95_px: 'Optical flow 95th percentile (px)',
    active_tracks_mean: 'Active tracks mean',
    flow_mean: 'Optical flow mean',
    flow_std: 'Optical flow SD',
    flow_p95: 'Optical flow 95th percentile',
    flow_burst_frac: 'Flow burst fraction',
    diff_mean: 'Frame difference mean',
    diff_p95: 'Frame difference 95th percentile',
    top_third_motion_share: 'Top third motion share',
    grid_motion_entropy: 'Grid motion entropy',
    splash_energy: 'Splash Laplacian energy',
    splash_energy_var: 'Splash energy variance',
  };
  return map[key] ?? key.replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatDateClean(iso: string | null | undefined): string {
  if (!iso) return 'n/a';
  return iso.replace(/-/g, ' ');
}

export function formatDecimalsForUnit(unit: string | null | undefined): number {
  return unit === 'mg/L' || unit === 'mg_L' ? 4 : 3;
}
