import { useMemo, useState, type MouseEvent } from 'react';
import type { ForecastPoint } from '../lib/types';
import { formatNumber, formatUnitLabel, formatUtcShort, formatUtcTick } from '../lib/format';
import { EmptyState } from './ui';
import { Activity } from 'lucide-react';

export interface ForecastChartProps {
  points: ForecastPoint[];
  oxygenUnit?: string;
  horizonH?: number;
  showQuantiles?: boolean;
  showDepthOverlay?: boolean;
  showBaselines?: boolean;
  showDelayed?: boolean;
  showEarlyWarning?: boolean;
  earlyWarningThreshold?: number | null;
  height?: number;
}

interface SeriesSpec {
  key: keyof ForecastPoint;
  label: string;
  color: string;
  width: number;
  dash?: string;
  opacity?: number;
}

interface GapBreak {
  afterIdx: number;
  beforeIdx: number;
  gapHours: number;
  xStart: number;
  xEnd: number;
}

const GAP_THRESHOLD_HOURS = 6;
const GAP_SLOT_UNITS = 14;

function parseUtcMs(iso: string): number {
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : NaN;
}

function buildPath(
  points: ForecastPoint[],
  xAt: (i: number) => number,
  yAt: (v: number) => number,
  getValue: (p: ForecastPoint) => number | null,
  gapAfterSet: Set<number>
): string {
  const parts: string[] = [];
  let penDown = false;
  for (let i = 0; i < points.length; i++) {
    const val = getValue(points[i]);
    if (val === null || !Number.isFinite(val)) {
      penDown = false;
      continue;
    }
    const x = xAt(i).toFixed(1);
    const y = yAt(val).toFixed(1);
    parts.push(`${penDown ? 'L' : 'M'}${x},${y}`);
    penDown = !gapAfterSet.has(i);
  }
  return parts.join(' ');
}

function buildBandSegments(
  points: ForecastPoint[],
  xAt: (i: number) => number,
  yAt: (v: number) => number,
  getLow: (p: ForecastPoint) => number | null,
  getHigh: (p: ForecastPoint) => number | null,
  gapAfterSet: Set<number>
): string[] {
  const paths: string[] = [];
  let upper: string[] = [];
  let lower: string[] = [];

  const flush = () => {
    if (upper.length >= 2) {
      paths.push(`M${upper.join(' L')} L${lower.reverse().join(' L')} Z`);
    }
    upper = [];
    lower = [];
  };

  for (let i = 0; i < points.length; i++) {
    const lo = getLow(points[i]);
    const hi = getHigh(points[i]);
    if (lo === null || hi === null || !Number.isFinite(lo) || !Number.isFinite(hi)) {
      flush();
      continue;
    }
    const x = xAt(i).toFixed(1);
    upper.push(`${x},${yAt(hi).toFixed(1)}`);
    lower.push(`${x},${yAt(lo).toFixed(1)}`);
    if (gapAfterSet.has(i)) {
      flush();
    }
  }
  flush();
  return paths;
}

export function ForecastChart({
  points,
  oxygenUnit = 'pct_sat',
  horizonH = 1,
  showQuantiles = false,
  showDepthOverlay = false,
  showBaselines = false,
  showDelayed = false,
  showEarlyWarning = false,
  earlyWarningThreshold = null,
  height = 320,
}: ForecastChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 900;
  const padLeft = 56;
  const padRight = showDepthOverlay ? 58 : 24;
  const padTop = 26;
  const padBottom = 40;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const seriesList = useMemo<SeriesSpec[]>(() => {
    const list: SeriesSpec[] = [
      { key: 'observed_oxygen', label: 'Observed oxygen', color: 'var(--ink-primary)', width: 2.1 },
      {
        key: 'T1',
        label: 'Sensor only (T1)',
        color: 'var(--ink-secondary)',
        width: 1.7,
        dash: '5 4',
      },
      { key: 'T2', label: 'Behavior informed (T2)', color: '#FA500F', width: 2.2 },
    ];
    if (showDelayed) {
      list.push({
        key: 'T2_lag1',
        label: 'Delayed behavior (T2 lag 1)',
        color: '#FFAF01',
        width: 1.7,
        dash: '6 3',
      });
    }
    if (showBaselines) {
      list.push(
        {
          key: 'P',
          label: 'Persistence (P)',
          color: 'var(--agent-lavender)',
          width: 1.3,
          dash: '2 3',
          opacity: 0.85,
        },
        {
          key: 'S',
          label: 'Seasonal 24 h (S)',
          color: 'var(--audio-olive)',
          width: 1.3,
          dash: '2 3',
          opacity: 0.85,
        },
        {
          key: 'X',
          label: 'XGBoost sensor (X)',
          color: 'var(--info-blue)',
          width: 1.4,
          opacity: 0.9,
        },
        {
          key: 'X_plus',
          label: 'XGBoost behavior (X+)',
          color: '#FF8204',
          width: 1.4,
          dash: '4 3',
          opacity: 0.9,
        }
      );
    }
    return list;
  }, [showBaselines, showDelayed]);

  // Compute broken x coordinates reserving a clear visual band across outage gaps > 6 hours
  const { xPositions, gapBreaks, gapAfterSet } = useMemo(() => {
    const n = points.length;
    if (n === 0) {
      return { xPositions: [] as number[], gapBreaks: [] as GapBreak[], gapAfterSet: new Set<number>() };
    }
    if (n === 1) {
      return {
        xPositions: [padLeft + plotW / 2],
        gapBreaks: [] as GapBreak[],
        gapAfterSet: new Set<number>(),
      };
    }

    const units: number[] = [0];
    const detected: Array<{ afterIdx: number; beforeIdx: number; gapHours: number }> = [];
    const afterSet = new Set<number>();

    for (let i = 1; i < n; i++) {
      const prevMs = parseUtcMs(points[i - 1].time_utc);
      const currMs = parseUtcMs(points[i].time_utc);
      const dtHours =
        Number.isFinite(prevMs) && Number.isFinite(currMs)
          ? (currMs - prevMs) / 3600000
          : 1;
      if (dtHours > GAP_THRESHOLD_HOURS) {
        detected.push({ afterIdx: i - 1, beforeIdx: i, gapHours: dtHours });
        afterSet.add(i - 1);
        units.push(units[i - 1] + GAP_SLOT_UNITS);
      } else {
        units.push(units[i - 1] + Math.max(0.5, dtHours));
      }
    }

    const totalUnits = Math.max(1, units[n - 1]);
    const xs = units.map((u) => padLeft + (u / totalUnits) * plotW);
    const breaks: GapBreak[] = detected.map((g) => ({
      afterIdx: g.afterIdx,
      beforeIdx: g.beforeIdx,
      gapHours: g.gapHours,
      xStart: xs[g.afterIdx],
      xEnd: xs[g.beforeIdx],
    }));

    return { xPositions: xs, gapBreaks: breaks, gapAfterSet: afterSet };
  }, [points, plotW, padLeft]);

  const { yMin, yMax, yTicks, dMin, dMax, dTicks, hasDepthData, hasQuantileData } = useMemo(() => {
    const vals: number[] = [];
    const depths: number[] = [];
    let qFound = false;

    for (const p of points) {
      for (const s of seriesList) {
        const v = p[s.key];
        if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
      }
      if (showQuantiles && p.t2_q10 !== null && p.t2_q90 !== null) {
        vals.push(p.t2_q10, p.t2_q90);
        qFound = true;
      }
      if (p.school_depth_m !== null && Number.isFinite(p.school_depth_m)) {
        depths.push(p.school_depth_m);
      }
    }

    if (showEarlyWarning && earlyWarningThreshold !== null && Number.isFinite(earlyWarningThreshold)) {
      vals.push(earlyWarningThreshold);
    }

    const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
    const rawMax = vals.length > 0 ? Math.max(...vals) : 100;
    const span = Math.max(4, rawMax - rawMin);
    const pad = span * 0.1;
    const lo = Math.floor((rawMin - pad) / 2) * 2;
    const hi = Math.ceil((rawMax + pad) / 2) * 2;

    const tickCount = 5;
    const ticks: number[] = [];
    for (let i = 0; i < tickCount; i++) {
      ticks.push(lo + ((hi - lo) * i) / (tickCount - 1));
    }

    const depthMin = 0;
    const depthMax = depths.length > 0 ? Math.max(10, Math.ceil(Math.max(...depths) / 2) * 2 + 2) : 16;
    const depthTicks: number[] = [0, depthMax * 0.25, depthMax * 0.5, depthMax * 0.75, depthMax];

    return {
      yMin: lo,
      yMax: hi,
      yTicks: ticks,
      dMin: depthMin,
      dMax: depthMax,
      dTicks: depthTicks,
      hasDepthData: depths.length > 0,
      hasQuantileData: qFound,
    };
  }, [points, seriesList, showQuantiles, showEarlyWarning, earlyWarningThreshold]);

  const xAt = (idx: number) => xPositions[idx] ?? padLeft;

  const yAt = (val: number) => {
    const ratio = (val - yMin) / Math.max(1e-6, yMax - yMin);
    return padTop + plotH - ratio * plotH;
  };

  // Inverted depth axis: 0 m surface at top, deeper values lower down
  const yDepthAt = (depth: number) => {
    const ratio = (depth - dMin) / Math.max(1e-6, dMax - dMin);
    return padTop + ratio * plotH;
  };

  const xTickIndices = useMemo(() => {
    const n = points.length;
    if (n === 0) return [];
    const desired = 6;
    if (n <= desired) return points.map((_, i) => i);

    const minSpacingPx = 64;
    const chosen: number[] = [];
    const canPlace = (idx: number) =>
      chosen.every((existing) => Math.abs(xPositions[idx] - xPositions[existing]) >= minSpacingPx);

    chosen.push(0);
    if (canPlace(n - 1)) chosen.push(n - 1);

    for (const g of gapBreaks) {
      if (canPlace(g.afterIdx)) chosen.push(g.afterIdx);
      if (canPlace(g.beforeIdx)) chosen.push(g.beforeIdx);
    }

    const step = Math.max(1, Math.floor(n / (desired - 1)));
    for (let i = step; i < n - 1; i += step) {
      const tooCloseToGap = gapBreaks.some(
        (g) => Math.abs(xPositions[i] - g.xStart) < minSpacingPx || Math.abs(xPositions[i] - g.xEnd) < minSpacingPx
      );
      if (!tooCloseToGap && canPlace(i)) chosen.push(i);
    }
    return chosen.sort((a, b) => a - b);
  }, [points, gapBreaks, xPositions]);

  const bandPaths = useMemo(() => {
    if (!showQuantiles || !hasQuantileData || points.length === 0) return [];
    return buildBandSegments(
      points,
      xAt,
      yAt,
      (p) => p.t2_q10,
      (p) => p.t2_q90,
      gapAfterSet
    );
  }, [points, showQuantiles, hasQuantileData, yMin, yMax, xPositions, gapAfterSet]);

  const depthPath = useMemo(() => {
    if (!showDepthOverlay || !hasDepthData || points.length === 0) return '';
    return buildPath(points, xAt, yDepthAt, (p) => p.school_depth_m, gapAfterSet);
  }, [points, showDepthOverlay, hasDepthData, dMin, dMax, xPositions, gapAfterSet]);

  if (points.length === 0) {
    return (
      <EmptyState
        title="No forecast series available yet."
        description="Once real evaluation predictions are exported, the hourly test split chart will appear here automatically."
        icon={<Activity className="h-5 w-5" />}
      />
    );
  }

  const handleMouseMove = (event: MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || xPositions.length === 0) return;
    const svgX = ((event.clientX - rect.left) / rect.width) * width;
    if (svgX < padLeft - 8 || svgX > width - padRight + 8) {
      setHoverIdx(null);
      return;
    }
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < xPositions.length; i++) {
      const dist = Math.abs(xPositions[i] - svgX);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    setHoverIdx(bestIdx);
  };

  const hovered = hoverIdx !== null ? points[hoverIdx] : null;
  const unitLabel = formatUnitLabel(oxygenUnit);

  return (
    <div className="space-y-3">
      <div className="relative rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label={`Oxygen forecast chart for horizon ${horizonH} hours`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {/* Horizontal gridlines */}
          {yTicks.map((tick) => {
            const y = yAt(tick);
            return (
              <g key={tick}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="var(--border-subtle)"
                  strokeWidth={1}
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  fill="var(--ink-muted)"
                  fontSize="11"
                  style={{ fontVariantNumeric: 'tabular-nums' }}
                >
                  {formatNumber(tick, 0)}
                </text>
              </g>
            );
          })}

          {/* Subtle outage gap vertical break bands */}
          {gapBreaks.map((g, idx) => {
            const midX = (g.xStart + g.xEnd) / 2;
            const bandW = Math.max(8, g.xEnd - g.xStart);
            return (
              <g key={`gap-${idx}`}>
                <rect
                  x={g.xStart}
                  y={padTop}
                  width={bandW}
                  height={plotH}
                  fill="var(--bg-soft)"
                  opacity={0.92}
                />
                <line
                  x1={g.xStart}
                  y1={padTop}
                  x2={g.xStart}
                  y2={padTop + plotH}
                  stroke="var(--border-light)"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
                <line
                  x1={g.xEnd}
                  y1={padTop}
                  x2={g.xEnd}
                  y2={padTop + plotH}
                  stroke="var(--border-light)"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
                <text
                  x={midX}
                  y={padTop + 14}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontSize="9.5"
                  fontWeight="500"
                >
                  Outage gap
                </text>
                <text
                  x={midX}
                  y={padTop + 26}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontSize="9"
                  style={{ fontVariantNumeric: 'tabular-nums' }}
                >
                  {`${Math.round(g.gapHours)} h`}
                </text>
              </g>
            );
          })}

          {/* Primary axis unit label */}
          <text
            x={padLeft}
            y={14}
            fill="var(--ink-muted)"
            fontSize="10.5"
            fontWeight="500"
          >
            {`Oxygen (${unitLabel})`}
          </text>

          {/* Optional inverted right axis for fish school depth */}
          {showDepthOverlay && hasDepthData ? (
            <g>
              {dTicks.map((d) => {
                const y = yDepthAt(d);
                return (
                  <text
                    key={d}
                    x={width - padRight + 8}
                    y={y + 4}
                    textAnchor="start"
                    fill="var(--teal-text)"
                    fontSize="11"
                    style={{ fontVariantNumeric: 'tabular-nums' }}
                  >
                    {`${formatNumber(d, 0)} m`}
                  </text>
                );
              })}
              <text
                x={width - padRight}
                y={14}
                textAnchor="end"
                fill="var(--teal-text)"
                fontSize="10.5"
                fontWeight="500"
              >
                School depth (inverted)
              </text>
            </g>
          ) : null}

          {/* T2 quantile ribbon (10th to 90th percentile) */}
          {bandPaths.map((d, i) => (
            <path key={`band-${i}`} d={d} fill="#FA500F" fillOpacity={0.14} stroke="none" />
          ))}

          {/* Optional early warning threshold line */}
          {showEarlyWarning &&
          earlyWarningThreshold !== null &&
          Number.isFinite(earlyWarningThreshold) ? (
            <g>
              <line
                x1={padLeft}
                y1={yAt(earlyWarningThreshold)}
                x2={width - padRight}
                y2={yAt(earlyWarningThreshold)}
                stroke="#E51300"
                strokeWidth={1.5}
                strokeDasharray="6 4"
              />
              <rect
                x={width - padRight - 144}
                y={yAt(earlyWarningThreshold) - 18}
                width={142}
                height={15}
                rx={4}
                fill="var(--bg-canvas)"
                fillOpacity={0.9}
              />
              <text
                x={width - padRight - 6}
                y={yAt(earlyWarningThreshold) - 7}
                textAnchor="end"
                fill="#E51300"
                fontSize="10"
                fontWeight="500"
                style={{ fontVariantNumeric: 'tabular-nums' }}
              >
                {`Early warning ${formatNumber(earlyWarningThreshold, 1)}`}
              </text>
            </g>
          ) : null}

          {/* Depth overlay curve */}
          {depthPath ? (
            <path
              d={depthPath}
              fill="none"
              stroke="var(--teal-text)"
              strokeWidth={1.6}
              strokeDasharray="3 3"
              opacity={0.9}
            />
          ) : null}

          {/* Forecast and observed series */}
          {seriesList.map((s) => {
            const path = buildPath(
              points,
              xAt,
              yAt,
              (p) => {
                const v = p[s.key];
                return typeof v === 'number' && Number.isFinite(v) ? v : null;
              },
              gapAfterSet
            );
            if (!path) return null;
            return (
              <path
                key={String(s.key)}
                d={path}
                fill="none"
                stroke={s.color}
                strokeWidth={s.width}
                strokeDasharray={s.dash}
                strokeLinejoin="round"
                strokeLinecap="round"
                opacity={s.opacity ?? 1}
              />
            );
          })}

          {/* X axis labels */}
          {xTickIndices.map((idx) => (
            <text
              key={idx}
              x={xAt(idx)}
              y={height - 14}
              textAnchor="middle"
              fill="var(--ink-muted)"
              fontSize="11"
              style={{ fontVariantNumeric: 'tabular-nums' }}
            >
              {formatUtcTick(points[idx].time_utc)}
            </text>
          ))}

          {/* Hover crosshair */}
          {hoverIdx !== null ? (
            <g>
              <line
                x1={xAt(hoverIdx)}
                y1={padTop}
                x2={xAt(hoverIdx)}
                y2={padTop + plotH}
                stroke="var(--border-strong)"
                strokeWidth={1}
                strokeDasharray="3 3"
                opacity={0.55}
              />
              {hovered?.observed_oxygen !== null && hovered?.observed_oxygen !== undefined ? (
                <circle
                  cx={xAt(hoverIdx)}
                  cy={yAt(hovered.observed_oxygen)}
                  r={3.5}
                  fill="var(--ink-primary)"
                  stroke="var(--bg-canvas)"
                  strokeWidth={1.5}
                />
              ) : null}
              {hovered?.T2 !== null && hovered?.T2 !== undefined ? (
                <circle
                  cx={xAt(hoverIdx)}
                  cy={yAt(hovered.T2)}
                  r={4}
                  fill="#FA500F"
                  stroke="var(--bg-canvas)"
                  strokeWidth={1.5}
                />
              ) : null}
            </g>
          ) : null}

          {/* Invisible hit area */}
          <rect
            x={padLeft}
            y={padTop}
            width={plotW}
            height={plotH}
            fill="transparent"
          />
        </svg>

        {hovered && hoverIdx !== null ? (
          <div
            className="pointer-events-none absolute top-3 z-10 w-[236px] rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-elevated)] p-3 text-[12px]"
            style={{
              left: xAt(hoverIdx) > width * 0.6 ? '16px' : undefined,
              right: xAt(hoverIdx) <= width * 0.6 ? '16px' : undefined,
            }}
          >
            <p className="font-mono text-[11px] font-medium text-[var(--ink-muted)] tabular-nums">
              {formatUtcShort(hovered.time_utc)}
            </p>
            <div className="mt-2 space-y-1 tabular-nums">
              {seriesList.map((s) => {
                const v = hovered[s.key];
                const num = typeof v === 'number' && Number.isFinite(v) ? v : null;
                if (num === null) return null;
                return (
                  <div key={String(s.key)} className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 text-[var(--ink-secondary)]">
                      <span
                        className="inline-block h-2 w-2 rounded-full"
                        style={{ backgroundColor: s.color }}
                      />
                      {s.label}
                    </span>
                    <span className="font-medium text-[var(--ink-primary)]">
                      {formatNumber(num, 2)}
                    </span>
                  </div>
                );
              })}
              {showQuantiles && hovered.t2_q10 !== null && hovered.t2_q90 !== null ? (
                <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-1">
                  <span className="text-[var(--ink-secondary)]">T2 p10 to p90</span>
                  <span className="font-medium text-[var(--ink-primary)]">
                    {`${formatNumber(hovered.t2_q10, 1)} to ${formatNumber(hovered.t2_q90, 1)}`}
                  </span>
                </div>
              ) : null}
              {showDepthOverlay && hovered.school_depth_m !== null ? (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--teal-text)]">School depth</span>
                  <span className="font-medium text-[var(--teal-text)]">
                    {`${formatNumber(hovered.school_depth_m, 2)} m`}
                  </span>
                </div>
              ) : null}
            </div>
          </div>
        ) : null}
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-1 text-[12px] text-[var(--ink-secondary)]">
        {seriesList.map((s) => (
          <span key={String(s.key)} className="inline-flex items-center gap-1.5">
            <span
              className="inline-block h-[2.5px] w-4 rounded-full"
              style={{ backgroundColor: s.color, opacity: s.opacity ?? 1 }}
            />
            {s.label}
          </span>
        ))}
        {showQuantiles && hasQuantileData ? (
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-4 rounded-[2px] bg-[#FA500F]/25" />
            T2 uncertainty band (p10 to p90)
          </span>
        ) : null}
        {showDepthOverlay && hasDepthData ? (
          <span className="inline-flex items-center gap-1.5 text-[var(--teal-text)]">
            <span className="inline-block h-[2.5px] w-4 border-t-2 border-dashed border-[var(--teal-text)]" />
            Fish school depth (m)
          </span>
        ) : null}
      </div>
    </div>
  );
}
