import { useMemo } from 'react';
import type { ForecastData, ForecastPoint } from '../lib/types';
import { lookupHorizonSeries } from '../lib/format';

export interface SwissHeroCardProps {
  forecast: ForecastData | null;
  onGoRoi: () => void;
  onGoLab: () => void;
  earlyLeadMin?: number;
  faultsIsolated?: number;
  faultsTotal?: number;
  crashesCaught?: number;
  crashesTotal?: number;
}

interface HeroChartSeries {
  pastPoints: Array<{ relIdx: number; value: number }>;
  conePoints: Array<{
    step: number;
    median: number;
    q10: number;
    q90: number;
    label: string;
  }>;
  nowValue: number;
  threshold: number;
  yMin: number;
  yMax: number;
  yTicks: number[];
  isFallback: boolean;
  timeLabel: string;
}

const PILOT_INQUIRY_URL =
  'https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml';
const PARTNER_BRIEF_URL =
  'https://github.com/GabrielRw/Fishstral/blob/main/docs/partner_brief_en.md';

const PREFERRED_ORIGIN_TICK = 185;
const PAST_TICKS = 18;
const DEFAULT_THRESHOLD = 9.63;

function getFinite(v: number | null | undefined): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

function getMedian(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  return getFinite(pt.T1_28M) ?? getFinite(pt.T1);
}

function getLow(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  return getFinite(pt.t1_28m_q10) ?? getFinite(pt.t1_q10) ?? getMedian(pt);
}

function getHigh(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  return getFinite(pt.t1_28m_q90) ?? getFinite(pt.t1_q90) ?? getMedian(pt);
}

function buildFallbackSeries(threshold: number): HeroChartSeries {
  const pastValues = [
    9.35, 9.36, 9.31, 9.35, 9.38, 9.42, 9.46, 9.49, 9.51, 9.48, 9.51, 9.5,
    9.55, 9.63, 9.55, 9.56, 9.62, 9.61, 9.61,
  ];
  const pastPoints = pastValues.map((value, idx) => ({
    relIdx: idx - PAST_TICKS,
    value,
  }));
  return {
    pastPoints,
    conePoints: [
      { step: 1, median: 9.63, q10: 9.55, q90: 9.66, label: '+20' },
      { step: 2, median: 9.62, q10: 9.38, q90: 9.69, label: '+40' },
      { step: 3, median: 9.61, q10: 9.15, q90: 9.74, label: '+60 min' },
    ],
    nowValue: 9.61,
    threshold,
    yMin: 9.0,
    yMax: 9.9,
    yTicks: [9.0, 9.3, 9.6, 9.9],
    isFallback: true,
    timeLabel: 'Preore 20 min preview',
  };
}

function isOriginValid(
  origin: number,
  h20: ForecastPoint[],
  h40: ForecastPoint[],
  h60: ForecastPoint[]
): boolean {
  if (origin < PAST_TICKS || origin + 1 >= h20.length) return false;
  if (getFinite(h20[origin]?.observed_oxygen) === null) return false;
  if (
    getMedian(h20[origin + 1]) === null ||
    getMedian(h40[origin + 1]) === null ||
    getMedian(h60[origin + 1]) === null
  ) {
    return false;
  }
  let validPast = 0;
  for (let i = origin - PAST_TICKS; i <= origin; i++) {
    if (getFinite(h20[i]?.observed_oxygen) !== null) validPast += 1;
  }
  return validPast >= 14;
}

function pickOriginTick(
  h20: ForecastPoint[],
  h40: ForecastPoint[],
  h60: ForecastPoint[]
): number | null {
  if (h20.length === 0) return null;
  if (isOriginValid(PREFERRED_ORIGIN_TICK, h20, h40, h60)) {
    return PREFERRED_ORIGIN_TICK;
  }
  const maxOrigin = Math.min(h20.length, h40.length, h60.length) - 2;
  for (let delta = 1; delta <= maxOrigin; delta++) {
    const down = PREFERRED_ORIGIN_TICK - delta;
    const up = PREFERRED_ORIGIN_TICK + delta;
    if (down >= PAST_TICKS && down <= maxOrigin && isOriginValid(down, h20, h40, h60)) {
      return down;
    }
    if (up >= PAST_TICKS && up <= maxOrigin && isOriginValid(up, h20, h40, h60)) {
      return up;
    }
  }
  return null;
}

function buildNiceAxis(rawMin: number, rawMax: number): {
  yMin: number;
  yMax: number;
  yTicks: number[];
} {
  const paddedMin = rawMin - 0.1;
  const paddedMax = rawMax + 0.12;
  const yMin = Math.floor(paddedMin * 10) / 10;
  const yMax = Math.ceil(paddedMax * 10) / 10;
  const span = Math.max(0.3, yMax - yMin);
  const step = Number((span / 3).toFixed(2));
  const yTicks = [yMin, yMin + step, yMin + step * 2, yMax].map((v) =>
    Number(v.toFixed(1))
  );
  return { yMin, yMax, yTicks };
}

function buildHeroChartSeries(forecast: ForecastData | null): HeroChartSeries {
  const threshold =
    getFinite(forecast?.early_warning_threshold) ?? DEFAULT_THRESHOLD;
  if (!forecast?.series_by_horizon) {
    return buildFallbackSeries(threshold);
  }

  const h20 = lookupHorizonSeries(forecast.series_by_horizon, 0.333333);
  const h40 = lookupHorizonSeries(forecast.series_by_horizon, 0.666667);
  const h60 = lookupHorizonSeries(forecast.series_by_horizon, 1.0);
  const origin = pickOriginTick(h20, h40, h60);
  if (origin === null) {
    return buildFallbackSeries(threshold);
  }

  const pastPoints: Array<{ relIdx: number; value: number }> = [];
  for (let i = origin - PAST_TICKS; i <= origin; i++) {
    const val = getFinite(h20[i]?.observed_oxygen);
    if (val !== null) {
      pastPoints.push({ relIdx: i - origin, value: val });
    }
  }

  const nowValue = getFinite(h20[origin]?.observed_oxygen);
  const f20 = h20[origin + 1];
  const f40 = h40[origin + 1];
  const f60 = h60[origin + 1];

  const coneRaw = [
    { step: 1, pt: f20, label: '+20' },
    { step: 2, pt: f40, label: '+40' },
    { step: 3, pt: f60, label: '+60 min' },
  ];

  const conePoints = coneRaw
    .map(({ step, pt, label }) => {
      const median = getMedian(pt);
      const q10 = getLow(pt);
      const q90 = getHigh(pt);
      if (median === null || q10 === null || q90 === null) return null;
      return {
        step,
        median,
        q10: Math.min(q10, median),
        q90: Math.max(q90, median),
        label,
      };
    })
    .filter(
      (
        item
      ): item is {
        step: number;
        median: number;
        q10: number;
        q90: number;
        label: string;
      } => item !== null
    );

  if (nowValue === null || pastPoints.length < 2 || conePoints.length === 0) {
    return buildFallbackSeries(threshold);
  }

  const allVals = [
    threshold,
    nowValue,
    ...pastPoints.map((p) => p.value),
    ...conePoints.flatMap((c) => [c.median, c.q10, c.q90]),
  ];
  const rawMin = Math.min(...allVals);
  const rawMax = Math.max(...allVals);
  const { yMin, yMax, yTicks } = buildNiceAxis(rawMin, rawMax);

  return {
    pastPoints,
    conePoints,
    nowValue,
    threshold,
    yMin,
    yMax,
    yTicks,
    isFallback: false,
    timeLabel: h20[origin]?.time_utc ?? 'Preore 20 min',
  };
}

export function SwissHeroCard({
  forecast,
  onGoRoi,
  onGoLab,
  earlyLeadMin = 53,
  faultsIsolated = 16,
  faultsTotal = 16,
  crashesCaught = 6,
  crashesTotal = 6,
}: SwissHeroCardProps) {
  const chart = useMemo(() => buildHeroChartSeries(forecast), [forecast]);

  const width = 468;
  const height = 204;
  const padLeft = 56;
  const padRight = 22;
  const padTop = 26;
  const padBottom = 30;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  // Give the 18 past ticks 58% of plot width and the 3 forecast steps 42%
  // so both the history curve and the +20/+40/+60 min labels stay clear.
  const pastSpanW = plotW * 0.58;
  const futureSpanW = plotW * 0.42;
  const xNow = padLeft + pastSpanW;

  const xPast = (relIdx: number) =>
    padLeft + ((relIdx + PAST_TICKS) / PAST_TICKS) * pastSpanW;
  const xFuture = (step: number) => xNow + (step / 3) * futureSpanW;
  const yAt = (v: number) =>
    padTop + ((chart.yMax - v) / Math.max(0.01, chart.yMax - chart.yMin)) * plotH;

  const pastPath = chart.pastPoints
    .map(
      (pt, idx) =>
        `${idx === 0 ? 'M' : 'L'}${xPast(pt.relIdx).toFixed(1)},${yAt(pt.value).toFixed(1)}`
    )
    .join(' ');

  const coneUpperPts = [
    { x: xNow, y: yAt(chart.nowValue) },
    ...chart.conePoints.map((c) => ({ x: xFuture(c.step), y: yAt(c.q90) })),
  ];
  const coneLowerPts = [
    { x: xNow, y: yAt(chart.nowValue) },
    ...chart.conePoints.map((c) => ({ x: xFuture(c.step), y: yAt(c.q10) })),
  ];
  const coneMedianPts = [
    { x: xNow, y: yAt(chart.nowValue) },
    ...chart.conePoints.map((c) => ({ x: xFuture(c.step), y: yAt(c.median) })),
  ];

  const conePolygon = [
    ...coneUpperPts,
    ...[...coneLowerPts].reverse(),
  ]
    .map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(' ');

  const upperEdgePath = coneUpperPts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(' ');
  const lowerEdgePath = coneLowerPts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(' ');
  const medianPath = coneMedianPts
    .map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`)
    .join(' ');

  const yThreshold = yAt(chart.threshold);
  const yNow = yAt(chart.nowValue);
  const thresholdLabelY =
    yThreshold - padTop >= 18 ? yThreshold - 6 : yThreshold + 12;

  const pastXAxisTicks = [
    { relIdx: -18, label: '-360', anchor: 'start' as const },
    { relIdx: -12, label: '-240', anchor: 'middle' as const },
    { relIdx: -6, label: '-120', anchor: 'middle' as const },
    { relIdx: -3, label: '-60', anchor: 'middle' as const },
  ];

  return (
    <section
      aria-label="Fishstral overview"
      className="rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-canvas)] p-6 sm:p-8"
    >
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.12fr_1fr] lg:items-stretch">
        {/* Left column: Industrial positioning and actions */}
        <div className="flex min-w-0 flex-col justify-between gap-5">
          <div className="space-y-4">
            <span className="inline-flex w-fit max-w-full items-center rounded-[5px] border border-[#FA500F]/50 px-2.5 py-1 font-mono text-[10px] font-medium leading-snug tracking-[0.04em] text-[#C2410C] dark:text-[#FDBA74] sm:text-[11px]">
              READ ONLY RETROFIT · OXYGUARD / OPENPLC / SIEMENS
            </span>

            <h1 className="max-w-[590px] text-[30px] font-semibold leading-[1.08] tracking-[-0.028em] sm:text-[38px]">
              <span className="text-[var(--ink-primary)]">
                Predictive Oxygen Intelligence for Legacy Panels.
              </span>{' '}
              <span className="text-[#FA500F]">Zero Valve Interference.</span>
            </h1>

            <p className="max-w-[540px] text-[15px] leading-[1.52] text-[var(--ink-secondary)]">
              Plug in read only beside your existing cabinet. Catch biofouling drift early and cut simulated liquid oxygen waste by 6% to 28% without touching emergency valves.
            </p>
          </div>

          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onGoRoi}
                className="inline-flex items-center justify-center rounded-[8px] border border-[#FA500F] bg-[#FA500F] px-4 py-2.5 text-[14px] font-medium text-white transition-colors hover:border-[#E0450A] hover:bg-[#E0450A] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FA500F] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-canvas)]"
              >
                Estimate my farm ROI
              </button>

              <a
                href={PILOT_INQUIRY_URL}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center justify-center rounded-[8px] border border-[var(--border-light)] bg-[var(--bg-canvas)] px-4 py-2.5 text-[14px] font-medium text-[var(--ink-primary)] transition-colors hover:border-[var(--border-strong)] hover:bg-[var(--bg-soft)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FA500F] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-canvas)]"
              >
                Request 60 day shadow pilot
              </a>
            </div>

            <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 text-[11.5px] text-[var(--ink-muted)]">
              <span className="whitespace-nowrap">Apache 2.0</span>
              <span aria-hidden="true">·</span>
              <span className="whitespace-nowrap">Zero valve writes</span>
              <span aria-hidden="true">·</span>
              <span className="whitespace-nowrap">18 verified benchmarks</span>
              <span aria-hidden="true">·</span>
              <a
                href={PARTNER_BRIEF_URL}
                target="_blank"
                rel="noreferrer"
                className="whitespace-nowrap font-medium text-[var(--ink-secondary)] underline decoration-[var(--border-light)] underline-offset-2 transition-colors hover:text-[var(--ink-primary)] hover:decoration-[var(--ink-primary)]"
              >
                Partner brief (EN / FR)
              </a>
              <span aria-hidden="true">·</span>
              <button
                type="button"
                onClick={onGoLab}
                className="whitespace-nowrap font-medium text-[var(--ink-secondary)] underline decoration-[var(--border-light)] underline-offset-2 transition-colors hover:text-[var(--ink-primary)] hover:decoration-[var(--ink-primary)]"
              >
                Open Technical Lab
              </button>
            </div>
          </div>
        </div>

        {/* Right column: Flat engineering comparison card */}
        <div className="flex min-w-0 flex-col overflow-hidden rounded-[8px] border border-[var(--border-light)] bg-[var(--bg-canvas)]">
          <div className="border-b border-[var(--border-light)] bg-[var(--bg-canvas)] px-4 py-2.5">
            <p className="font-mono text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--ink-muted)]">
              RACEWAY OXYGEN COMPARISON
            </p>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 border-b border-[var(--border-light)] bg-[var(--bg-soft)] px-4 py-2.5 text-[12px]">
            <span className="font-mono font-medium text-[var(--ink-primary)]">
              Standard Panel
            </span>
            <span className="font-mono text-[11px] text-[var(--ink-secondary)]">
              Reacts after drop · +28% LOX on drift (sim)
            </span>
          </div>

          <div className="flex flex-1 flex-col justify-between bg-[var(--bg-canvas)] px-3 pt-3 pb-2 sm:px-4">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
              <span className="font-mono text-[12px] font-medium text-[var(--ink-primary)]">
                Fishstral Layer
              </span>
              <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                {chart.isFallback
                  ? 'Loading Preore 20 min slice'
                  : '6 h past · +1 h q10 to q90 cone'}
              </span>
            </div>

            <svg
              viewBox={`0 0 ${width} ${height}`}
              className="block h-auto w-full"
              role="img"
              aria-label={`Preore 20 minute dissolved oxygen forecast anchored at ${chart.timeLabel}, showing observed history up to NOW and Timestral 28M median with q10 to q90 uncertainty cone ahead of NOW against the ${chart.threshold.toFixed(2)} mg/L pre boost threshold.`}
            >
              {/* Flat forecast zone tint */}
              <rect
                x={xNow}
                y={padTop}
                width={futureSpanW}
                height={plotH}
                fill="#FA500F"
                fillOpacity={0.045}
              />

              {/* Horizontal gridlines and y axis ticks */}
              {chart.yTicks.map((tick) => {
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
                      x={padLeft - 7}
                      y={y + 3}
                      textAnchor="end"
                      fill="var(--ink-muted)"
                      fontSize={9.5}
                      fontFamily="var(--font-mono)"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      {`${tick.toFixed(1)} mg/L`}
                    </text>
                  </g>
                );
              })}

              {/* Crisp left and bottom plot hairlines */}
              <line
                x1={padLeft}
                y1={padTop}
                x2={padLeft}
                y2={padTop + plotH}
                stroke="var(--border-light)"
                strokeWidth={1}
              />
              <line
                x1={padLeft}
                y1={padTop + plotH}
                x2={width - padRight}
                y2={padTop + plotH}
                stroke="var(--border-light)"
                strokeWidth={1}
              />

              {/* Horizontal dashed pre boost threshold */}
              <line
                x1={padLeft}
                y1={yThreshold}
                x2={width - padRight}
                y2={yThreshold}
                stroke="var(--ink-muted)"
                strokeWidth={1}
                strokeDasharray="4 3"
              />
              <text
                x={padLeft + 6}
                y={thresholdLabelY}
                textAnchor="start"
                fill="var(--ink-secondary)"
                fontSize={9.5}
                fontFamily="var(--font-mono)"
                style={{ fontVariantNumeric: 'tabular-nums' }}
              >
                {`${chart.threshold.toFixed(2)} mg/L pre boost`}
              </text>

              {/* Translucent orange q10 to q90 forecast cone */}
              <polygon
                points={conePolygon}
                fill="#FA500F"
                fillOpacity={0.18}
              />
              <path
                d={upperEdgePath}
                fill="none"
                stroke="#FA500F"
                strokeOpacity={0.85}
                strokeWidth={1}
              />
              <path
                d={lowerEdgePath}
                fill="none"
                stroke="#FA500F"
                strokeOpacity={0.85}
                strokeWidth={1}
              />

              {/* Forecast median line */}
              <path
                d={medianPath}
                fill="none"
                stroke="#FA500F"
                strokeWidth={1.75}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Observed history line */}
              <path
                d={pastPath}
                fill="none"
                stroke="var(--ink-primary)"
                strokeWidth={1.75}
                strokeLinecap="round"
                strokeLinejoin="round"
              />

              {/* Dotted vertical NOW divider */}
              <line
                x1={xNow}
                y1={padTop - 4}
                x2={xNow}
                y2={padTop + plotH}
                stroke="var(--ink-primary)"
                strokeWidth={1}
                strokeDasharray="2 3"
              />
              <text
                x={xNow}
                y={padTop - 9}
                textAnchor="middle"
                fill="var(--ink-primary)"
                fontSize={9.5}
                fontWeight={600}
                fontFamily="var(--font-mono)"
              >
                NOW
              </text>

              {/* Anchor point at NOW */}
              <circle
                cx={xNow}
                cy={yNow}
                r={3}
                fill="var(--bg-canvas)"
                stroke="#FA500F"
                strokeWidth={1.75}
              />

              {/* Aligned x axis ticks: past minutes */}
              {pastXAxisTicks.map((t) => {
                const x = xPast(t.relIdx);
                return (
                  <g key={t.label}>
                    <line
                      x1={x}
                      y1={padTop + plotH}
                      x2={x}
                      y2={padTop + plotH + 4}
                      stroke="var(--border-light)"
                      strokeWidth={1}
                    />
                    <text
                      x={x}
                      y={padTop + plotH + 15}
                      textAnchor={t.anchor}
                      fill="var(--ink-muted)"
                      fontSize={9}
                      fontFamily="var(--font-mono)"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      {t.label}
                    </text>
                  </g>
                );
              })}

              {/* Aligned x axis tick: NOW */}
              <line
                x1={xNow}
                y1={padTop + plotH}
                x2={xNow}
                y2={padTop + plotH + 4}
                stroke="var(--ink-primary)"
                strokeWidth={1}
              />
              <text
                x={xNow}
                y={padTop + plotH + 15}
                textAnchor="middle"
                fill="var(--ink-primary)"
                fontSize={9}
                fontWeight={600}
                fontFamily="var(--font-mono)"
              >
                NOW
              </text>

              {/* Aligned x axis ticks: forecast horizon */}
              {chart.conePoints.map((c) => {
                const x = xFuture(c.step);
                const isLast = c.step === 3;
                return (
                  <g key={c.step}>
                    <line
                      x1={x}
                      y1={padTop + plotH}
                      x2={x}
                      y2={padTop + plotH + 4}
                      stroke="var(--border-light)"
                      strokeWidth={1}
                    />
                    <text
                      x={isLast ? x + 8 : x}
                      y={padTop + plotH + 15}
                      textAnchor={isLast ? 'end' : 'middle'}
                      fill="var(--ink-muted)"
                      fontSize={9}
                      fontFamily="var(--font-mono)"
                      style={{ fontVariantNumeric: 'tabular-nums' }}
                    >
                      {c.label}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="grid grid-cols-3 divide-x divide-[var(--border-light)] border-t border-[var(--border-light)] bg-[var(--bg-canvas)]">
            <div className="px-2 py-3 text-center sm:px-3">
              <p className="font-mono text-[14px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums sm:text-[16px]">
                {`+${earlyLeadMin} min`}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                Early lead
              </p>
            </div>

            <div className="px-2 py-3 text-center sm:px-3">
              <p className="font-mono text-[14px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums sm:text-[16px]">
                {`${faultsIsolated} / ${faultsTotal}`}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                Faults isolated
              </p>
            </div>

            <div className="px-2 py-3 text-center sm:px-3">
              <p className="font-mono text-[14px] font-semibold tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums sm:text-[16px]">
                {`${crashesCaught} / ${crashesTotal}`}
              </p>
              <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                Crashes caught
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
