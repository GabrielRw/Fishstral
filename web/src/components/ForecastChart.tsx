import { useMemo, useState, type MouseEvent } from 'react';
import type { ForecastPoint } from '../lib/types';
import {
  formatHorizonLabel,
  formatModelShort,
  formatNumber,
  formatUnitLabel,
  formatUtcShort,
  formatUtcTick,
} from '../lib/format';
import { EmptyState } from './ui';
import { Activity } from 'lucide-react';

export interface ForecastChartProps {
  points: ForecastPoint[];
  oxygenUnit?: string;
  horizonH?: number;
  horizonLabel?: string;
  referenceModelId?: string;
  bestModelId?: string;
  hasSonarBehavior?: boolean;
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

function resolveModelField(modelId: string): keyof ForecastPoint {
  if (modelId === 'X+') return 'X_plus';
  if (modelId === 'X+_lag1') return 'X_plus_lag1';
  if (modelId === 'X+_res') return 'X_plus_res';
  const valid: Array<keyof ForecastPoint> = [
    'P',
    'S',
    'OLS',
    'X',
    'X_plus',
    'X_plus_lag1',
    'X_res',
    'X_plus_res',
    'AquaPatch',
    'T0',
    'T1',
    'T2',
    'T2_lag1',
    'T0_28M',
    'T1_28M',
    'T2_28M',
  ];
  return valid.includes(modelId as keyof ForecastPoint)
    ? (modelId as keyof ForecastPoint)
    : 'T2_28M';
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
  horizonLabel,
  referenceModelId,
  bestModelId,
  hasSonarBehavior = true,
  showQuantiles = false,
  showDepthOverlay = false,
  showBaselines = false,
  showDelayed = false,
  showEarlyWarning = false,
  earlyWarningThreshold = null,
  height = 320,
}: ForecastChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const isMgL = oxygenUnit === 'mg/L' || oxygenUnit === 'mg_L';
  const tickDigits = isMgL ? 1 : 0;
  const valDigits = isMgL ? 3 : 2;

  const effRefId = referenceModelId ?? (hasSonarBehavior ? 'T1' : 'P');
  const effBestId = bestModelId ?? (hasSonarBehavior ? 'T2_28M' : 'T1_28M');
  const refField = resolveModelField(effRefId);
  const bestField = resolveModelField(effBestId);

  const width = 900;
  const padLeft = 56;
  const hasDepthPoints = useMemo(
    () => points.some((p) => p.school_depth_m !== null && Number.isFinite(p.school_depth_m)),
    [points]
  );
  const activeDepthOverlay = showDepthOverlay && hasDepthPoints;
  const padRight = activeDepthOverlay ? 58 : 24;
  const padTop = 28;
  const padBottom = 40;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const hasDelayedPoints = useMemo(
    () => points.some((p) => p.T2_lag1 !== null && Number.isFinite(p.T2_lag1)),
    [points]
  );

  const hasInletPoints = useMemo(
    () => points.some((p) => p.inlet_oxygen_value !== null && Number.isFinite(p.inlet_oxygen_value)),
    [points]
  );

  const quantileSpec = useMemo(() => {
    const check = (loKey: keyof ForecastPoint, hiKey: keyof ForecastPoint, label: string) => {
      const ok = points.some((p) => typeof p[loKey] === 'number' && typeof p[hiKey] === 'number');
      return ok ? { loKey, hiKey, label } : null;
    };
    if (bestField === 'T2_28M') {
      return (
        check('t2_28m_q10', 't2_28m_q90', 'T2 (28M)') ??
        check('t2_q10', 't2_q90', 'T2 (5M)') ??
        check('t1_28m_q10', 't1_28m_q90', 'T1 (28M)') ??
        check('t1_q10', 't1_q90', 'T1 (5M)')
      );
    }
    if (bestField === 'T1_28M') {
      return (
        check('t1_28m_q10', 't1_28m_q90', 'T1 (28M)') ??
        check('t1_q10', 't1_q90', 'T1 (5M)')
      );
    }
    return (
      check('t2_q10', 't2_q90', 'T2 (5M)') ??
      check('t1_28m_q10', 't1_28m_q90', 'T1 (28M)') ??
      check('t1_q10', 't1_q90', 'T1 (5M)')
    );
  }, [points, bestField]);

  const seriesList = useMemo<SeriesSpec[]>(() => {
    const list: SeriesSpec[] = [
      { key: 'observed_oxygen', label: 'Observed oxygen', color: 'var(--ink-primary)', width: 2.1 },
    ];
    if (refField !== bestField) {
      list.push({
        key: refField,
        label:
          effRefId === 'T1'
            ? 'Sensor only T1 (5M)'
            : effRefId === 'P'
            ? 'Persistence (P)'
            : formatModelShort(effRefId),
        color: 'var(--ink-secondary)',
        width: 1.65,
        dash: '5 4',
      });
    }
    list.push({
      key: bestField,
      label:
        effBestId === 'T2_28M'
          ? 'Timestral 28M (T2)'
          : effBestId === 'T1_28M'
          ? 'Timestral 28M (T1)'
          : formatModelShort(effBestId),
      color: '#FA500F',
      width: 2.2,
    });

    if (showDelayed && hasDelayedPoints) {
      list.push({
        key: 'T2_lag1',
        label: 'Delayed T2 (lag 1)',
        color: '#FFAF01',
        width: 1.6,
        dash: '6 3',
      });
    }

    if (showBaselines) {
      const baselineCandidates: SeriesSpec[] = [
        {
          key: 'OLS',
          label: 'Ridge linear (OLS)',
          color: '#0F766E',
          width: 1.4,
          dash: '3 2',
          opacity: 0.9,
        },
        {
          key: 'X_res',
          label: 'Residual XGBoost (X res)',
          color: 'var(--info-blue)',
          width: 1.4,
          opacity: 0.9,
        },
        {
          key: 'AquaPatch',
          label: 'AquaPatch',
          color: 'var(--agent-lavender)',
          width: 1.4,
          dash: '5 3',
          opacity: 0.9,
        },
        {
          key: 'P',
          label: 'Persistence (P)',
          color: '#71717A',
          width: 1.2,
          dash: '2 3',
          opacity: 0.78,
        },
        {
          key: 'S',
          label: 'Seasonal 24 h (S)',
          color: 'var(--audio-olive)',
          width: 1.25,
          dash: '2 3',
          opacity: 0.8,
        },
      ];
      for (const spec of baselineCandidates) {
        if (spec.key === refField || spec.key === bestField) continue;
        const present = points.some((p) => {
          const v = p[spec.key];
          return typeof v === 'number' && Number.isFinite(v);
        });
        if (present) list.push(spec);
      }
      if (hasInletPoints) {
        list.push({
          key: 'inlet_oxygen_value',
          label: 'Inlet oxygen',
          color: '#FF8204',
          width: 1.25,
          dash: '2 2',
          opacity: 0.72,
        });
      }
    }
    return list;
  }, [
    refField,
    bestField,
    effRefId,
    effBestId,
    showDelayed,
    hasDelayedPoints,
    showBaselines,
    hasInletPoints,
    points,
  ]);

  // Compute broken x coordinates reserving a clear visual band across outage gaps > 6 hours
  const { xPositions, gapBreaks, gapAfterSet } = useMemo(() => {
    const n = points.length;
    if (n === 0) {
      return {
        xPositions: [] as number[],
        gapBreaks: [] as GapBreak[],
        gapAfterSet: new Set<number>(),
      };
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
        Number.isFinite(prevMs) && Number.isFinite(currMs) ? (currMs - prevMs) / 3600000 : 1;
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

  const { yMin, yMax, yTicks, dMin, dMax, dTicks } = useMemo(() => {
    const vals: number[] = [];
    const depths: number[] = [];

    for (const p of points) {
      for (const s of seriesList) {
        const v = p[s.key];
        if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
      }
      if (showQuantiles && quantileSpec) {
        const lo = p[quantileSpec.loKey];
        const hi = p[quantileSpec.hiKey];
        if (typeof lo === 'number' && Number.isFinite(lo)) vals.push(lo);
        if (typeof hi === 'number' && Number.isFinite(hi)) vals.push(hi);
      }
      if (p.school_depth_m !== null && Number.isFinite(p.school_depth_m)) {
        depths.push(p.school_depth_m);
      }
    }

    if (showEarlyWarning && earlyWarningThreshold !== null && Number.isFinite(earlyWarningThreshold)) {
      vals.push(earlyWarningThreshold);
    }

    const rawMin = vals.length > 0 ? Math.min(...vals) : 0;
    const rawMax = vals.length > 0 ? Math.max(...vals) : isMgL ? 12 : 100;
    const minSpan = isMgL ? 1.5 : 8;
    const span = Math.max(minSpan, rawMax - rawMin);
    const pad = span * 0.1;
    const step = isMgL ? 0.5 : 2;
    const lo = Math.floor((rawMin - pad) / step) * step;
    const hi = Math.ceil((rawMax + pad) / step) * step;

    const tickCount = 5;
    const ticks: number[] = [];
    for (let i = 0; i < tickCount; i++) {
      ticks.push(lo + ((hi - lo) * i) / (tickCount - 1));
    }

    const depthMin = 0;
    const depthMax =
      depths.length > 0 ? Math.max(10, Math.ceil(Math.max(...depths) / 2) * 2 + 2) : 16;
    const depthTicks: number[] = [0, depthMax * 0.25, depthMax * 0.5, depthMax * 0.75, depthMax];

    return {
      yMin: lo,
      yMax: hi,
      yTicks: ticks,
      dMin: depthMin,
      dMax: depthMax,
      dTicks: depthTicks,
    };
  }, [points, seriesList, showQuantiles, quantileSpec, showEarlyWarning, earlyWarningThreshold, isMgL]);

  const xAt = (idx: number) => xPositions[idx] ?? padLeft;

  const yAt = (val: number) => {
    const ratio = (val - yMin) / Math.max(1e-6, yMax - yMin);
    return padTop + plotH - ratio * plotH;
  };

  const yDepthAt = (depth: number) => {
    const ratio = (depth - dMin) / Math.max(1e-6, dMax - dMin);
    return padTop + ratio * plotH;
  };

  const xTickIndices = useMemo(() => {
    const n = points.length;
    if (n === 0) return [];
    const desired = 6;
    if (n <= desired) return points.map((_, i) => i);

    const minSpacingPx = 74;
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
        (g) =>
          Math.abs(xPositions[i] - g.xStart) < minSpacingPx ||
          Math.abs(xPositions[i] - g.xEnd) < minSpacingPx
      );
      if (!tooCloseToGap && canPlace(i)) chosen.push(i);
    }
    return chosen.sort((a, b) => a - b);
  }, [points, gapBreaks, xPositions]);

  const bandPaths = useMemo(() => {
    if (!showQuantiles || !quantileSpec || points.length === 0) return [];
    return buildBandSegments(
      points,
      xAt,
      yAt,
      (p) => {
        const v = p[quantileSpec.loKey];
        return typeof v === 'number' && Number.isFinite(v) ? v : null;
      },
      (p) => {
        const v = p[quantileSpec.hiKey];
        return typeof v === 'number' && Number.isFinite(v) ? v : null;
      },
      gapAfterSet
    );
  }, [points, showQuantiles, quantileSpec, yMin, yMax, xPositions, gapAfterSet]);

  const depthPath = useMemo(() => {
    if (!activeDepthOverlay || points.length === 0) return '';
    return buildPath(points, xAt, yDepthAt, (p) => p.school_depth_m, gapAfterSet);
  }, [points, activeDepthOverlay, dMin, dMax, xPositions, gapAfterSet]);

  const spanHours = useMemo(() => {
    if (points.length < 2) return 0;
    const first = parseUtcMs(points[0].time_utc);
    const last = parseUtcMs(points[points.length - 1].time_utc);
    if (!Number.isFinite(first) || !Number.isFinite(last)) return 0;
    return (last - first) / 3600000;
  }, [points]);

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
  const ewThresholdY =
    earlyWarningThreshold !== null && Number.isFinite(earlyWarningThreshold)
      ? yAt(earlyWarningThreshold)
      : null;

  const showTimeInTicks = spanHours > 0 && spanHours <= 72;
  const resolvedHorizonLabel = horizonLabel ?? formatHorizonLabel(horizonH);

  return (
    <div className="space-y-3">
      <div className="relative rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-auto w-full select-none"
          role="img"
          aria-label={`Oxygen forecast chart for horizon ${resolvedHorizonLabel}`}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHoverIdx(null)}
        >
          {/* Horizontal gridlines */}
          {yTicks.map((tick, i) => {
            const y = yAt(tick);
            return (
              <g key={`${tick}-${i}`}>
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
                  {formatNumber(tick, tickDigits)}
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
                  Gap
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
          <text x={padLeft} y={15} fill="var(--ink-muted)" fontSize="10.5" fontWeight="500">
            {`Oxygen (${unitLabel})`}
          </text>

          {/* Optional inverted right axis for fish school depth */}
          {activeDepthOverlay ? (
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
                y={15}
                textAnchor="end"
                fill="var(--teal-text)"
                fontSize="10.5"
                fontWeight="500"
              >
                School depth (inverted)
              </text>
            </g>
          ) : null}

          {/* Quantile ribbon (10th to 90th percentile) */}
          {bandPaths.map((d, i) => (
            <path key={`band-${i}`} d={d} fill="#FA500F" fillOpacity={0.14} stroke="none" />
          ))}

          {/* Optional early warning threshold line */}
          {showEarlyWarning && ewThresholdY !== null && earlyWarningThreshold !== null ? (
            <line
              x1={padLeft}
              y1={ewThresholdY}
              x2={width - padRight}
              y2={ewThresholdY}
              stroke="#E51300"
              strokeWidth={1.4}
              strokeDasharray="6 4"
            />
          ) : null}

          {/* Depth overlay curve */}
          {depthPath ? (
            <path
              d={depthPath}
              fill="none"
              stroke="var(--teal-text)"
              strokeWidth={1.5}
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

          {/* Early warning threshold pill rendered above curves for crisp legibility */}
          {showEarlyWarning && ewThresholdY !== null && earlyWarningThreshold !== null ? (
            <g>
              <rect
                x={width - padRight - 186}
                y={Math.max(padTop + 4, ewThresholdY - 22)}
                width={182}
                height={18}
                rx={4}
                fill="var(--bg-canvas)"
                fillOpacity={0.96}
                stroke="rgba(229, 19, 0, 0.35)"
                strokeWidth={0.8}
              />
              <text
                x={width - padRight - 10}
                y={Math.max(padTop + 16.5, ewThresholdY - 9.5)}
                textAnchor="end"
                fill="#E51300"
                fontSize="10"
                fontWeight="500"
                style={{ fontVariantNumeric: 'tabular-nums' }}
              >
                {`Alert threshold ${formatNumber(earlyWarningThreshold, isMgL ? 2 : 1)} ${
                  isMgL ? 'mg/L' : 'pct'
                }`}
              </text>
            </g>
          ) : null}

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
              {formatUtcTick(points[idx].time_utc, showTimeInTicks)}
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
              {hovered && typeof hovered[bestField] === 'number' ? (
                <circle
                  cx={xAt(hoverIdx)}
                  cy={yAt(hovered[bestField] as number)}
                  r={4}
                  fill="#FA500F"
                  stroke="var(--bg-canvas)"
                  strokeWidth={1.5}
                />
              ) : null}
            </g>
          ) : null}

          <rect x={padLeft} y={padTop} width={plotW} height={plotH} fill="transparent" />
        </svg>

        {hovered && hoverIdx !== null ? (
          <div
            className="pointer-events-none absolute top-3 z-10 w-[252px] rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-elevated)] p-3 text-[12px]"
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
                      {formatNumber(num, valDigits)}
                    </span>
                  </div>
                );
              })}
              {showQuantiles &&
              quantileSpec &&
              typeof hovered[quantileSpec.loKey] === 'number' &&
              typeof hovered[quantileSpec.hiKey] === 'number' ? (
                <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-1">
                  <span className="text-[var(--ink-secondary)]">{`${quantileSpec.label} p10 to p90`}</span>
                  <span className="font-medium text-[var(--ink-primary)]">
                    {`${formatNumber(hovered[quantileSpec.loKey] as number, isMgL ? 2 : 1)} to ${formatNumber(
                      hovered[quantileSpec.hiKey] as number,
                      isMgL ? 2 : 1
                    )}`}
                  </span>
                </div>
              ) : null}
              {activeDepthOverlay && hovered.school_depth_m !== null ? (
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[var(--teal-text)]">School depth</span>
                  <span className="font-medium text-[var(--teal-text)]">
                    {`${formatNumber(hovered.school_depth_m, 2)} m`}
                  </span>
                </div>
              ) : null}
              {hovered.inlet_temperature_c !== null ? (
                <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-1">
                  <span className="text-[var(--ink-muted)]">Inlet temp</span>
                  <span className="font-medium text-[var(--ink-primary)]">
                    {`${formatNumber(hovered.inlet_temperature_c, 1)} C`}
                  </span>
                </div>
              ) : hovered.temperature_c !== null ? (
                <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-1">
                  <span className="text-[var(--ink-muted)]">Water temp</span>
                  <span className="font-medium text-[var(--ink-primary)]">
                    {`${formatNumber(hovered.temperature_c, 1)} C`}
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
        {showQuantiles && quantileSpec ? (
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-4 rounded-[2px] bg-[#FA500F]/25" />
            {`${quantileSpec.label} uncertainty band (p10 to p90)`}
          </span>
        ) : null}
        {activeDepthOverlay ? (
          <span className="inline-flex items-center gap-1.5 text-[var(--teal-text)]">
            <span className="inline-block h-[2.5px] w-4 border-t-2 border-dashed border-[var(--teal-text)]" />
            Fish school depth (m)
          </span>
        ) : null}
      </div>
    </div>
  );
}
