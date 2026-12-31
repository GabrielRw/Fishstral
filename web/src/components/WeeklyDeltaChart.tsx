import type { WeeklyDeltaPoint } from '../lib/types';
import { formatSigned, formatUnitLabel, formatUtcTick } from '../lib/format';
import { EmptyState } from './ui';
import { BarChart3 } from 'lucide-react';

export interface WeeklyDeltaChartProps {
  points: WeeklyDeltaPoint[];
  oxygenUnit?: string;
  horizonH?: number;
}

export function WeeklyDeltaChart({
  points,
  oxygenUnit = 'pct_sat',
  horizonH = 1,
}: WeeklyDeltaChartProps) {
  const valid = points.filter(
    (p) => p.delta_mae !== null && Number.isFinite(p.delta_mae)
  );

  if (valid.length === 0) {
    return (
      <EmptyState
        title="No weekly comparison data yet."
        description="Weekly MAE differences between sensor only (T1) and behavior informed (T2) models appear once evaluation finishes."
        icon={<BarChart3 className="h-5 w-5" />}
      />
    );
  }

  const maxAbs = Math.max(
    0.5,
    ...valid.map((p) => Math.abs(p.delta_mae ?? 0))
  );
  const unitLabel = formatUnitLabel(oxygenUnit);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-[12px] text-[var(--ink-muted)]">
        <span>{`Weekly MAE(T1) minus MAE(T2) at ${horizonH} hour horizon (${unitLabel})`}</span>
        <span className="tabular-nums">Positive favors behavior informed (T2)</span>
      </div>
      <div className="space-y-2.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-4">
        {valid.map((pt) => {
          const val = pt.delta_mae ?? 0;
          const pct = Math.min(100, (Math.abs(val) / maxAbs) * 100);
          const positive = val >= 0;
          return (
            <div
              key={`${pt.week_start_utc}-${pt.horizon_h}`}
              className="grid grid-cols-[92px_1fr_76px] items-center gap-3 text-[12.5px]"
            >
              <div className="tabular-nums text-[var(--ink-secondary)]">
                <div className="font-medium text-[var(--ink-primary)]">
                  {formatUtcTick(pt.week_start_utc)}
                </div>
                <div className="text-[11px] text-[var(--ink-muted)]">
                  {`${pt.n_origins} origins`}
                </div>
              </div>

              <div className="relative flex h-6 items-center">
                {/* Center zero line */}
                <div className="absolute left-1/2 top-0 h-full w-px bg-[var(--border-light)]" />
                {positive ? (
                  <div
                    className="absolute left-1/2 h-4 rounded-r-[4px]"
                    style={{
                      width: `${Math.max(2, pct / 2)}%`,
                      backgroundColor: 'var(--teal-text)',
                    }}
                  />
                ) : (
                  <div
                    className="absolute right-1/2 h-4 rounded-l-[4px]"
                    style={{
                      width: `${Math.max(2, pct / 2)}%`,
                      backgroundColor: '#E51300',
                    }}
                  />
                )}
              </div>

              <div
                className={`text-right font-mono text-[12px] font-medium tabular-nums ${
                  positive ? 'text-[var(--teal-text)]' : 'text-[var(--error-text)]'
                }`}
              >
                {formatSigned(val, 2)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
