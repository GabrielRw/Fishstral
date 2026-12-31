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
  if (unit === 'mg_L') return 'mg/L';
  return unit.replace(/_/g, ' ');
}

export function formatUtcShort(iso: string | null | undefined): string {
  if (!iso) return 'n/a';
  const cleaned = iso.replace('T', ' ').replace('Z', ' UTC');
  return cleaned.length > 20 ? `${cleaned.slice(0, 16)} UTC` : cleaned;
}

export function formatUtcTick(iso: string | null | undefined): string {
  if (!iso) return '';
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso.slice(5, 10);
  const month = dt.toLocaleString('en-US', { month: 'short', timeZone: 'UTC' });
  const day = dt.getUTCDate();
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
    X: 'XGBoost sensor only (X)',
    'X+': 'XGBoost with behavior (X+)',
    X_plus: 'XGBoost with behavior (X+)',
    'X+_lag1': 'XGBoost delayed behavior (X+ lag 1)',
    X_plus_lag1: 'XGBoost delayed behavior (X+ lag 1)',
    T0: 'Timestral univariate (T0)',
    T1: 'Timestral sensor only (T1)',
    T2: 'Timestral behavior informed (T2)',
    T2_lag1: 'Timestral delayed behavior (T2 lag 1)',
  };
  return names[modelId] ?? modelId.replace(/_/g, ' ');
}

export function formatSubsetName(subset: string): string {
  const map: Record<string, string> = {
    paired_sonar: 'Paired sonar hours',
    all_observed_oxygen: 'All observed oxygen hours',
    all_hours: 'All observed oxygen hours',
    sonar_missing: 'Missing sonar hours',
  };
  return map[subset] ?? subset.replace(/_/g, ' ');
}

export function formatQualityFlag(flag: string): string {
  return flag.replace(/;/g, ', ').replace(/_/g, ' ').replace(/-/g, ' ');
}

export function formatPValue(value: number | null | undefined, fallback = 'n/a'): string {
  if (value === null || value === undefined || Number.isNaN(value) || !Number.isFinite(value)) {
    return fallback;
  }
  if (value < 0.0001) return '< 0.0001';
  return value.toFixed(4);
}
