import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  BellOff,
  Camera,
  CheckCircle2,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Video,
} from 'lucide-react';
import type {
  ForecastData,
  ForecastPoint,
  MpcBenchmarkData,
  MpcControllerMetrics,
  SafetySupervisorData,
  Track2CameraData,
} from '../lib/types';
import {
  formatInteger,
  formatNumber,
  formatPercent,
  formatUtcShort,
  formatUtcTick,
  lookupHorizonSeries,
} from '../lib/format';
import { Alert, Badge, Button, Card, EmptyState } from './ui';

interface MpcControllerTrace {
  true_do_mg_l: number[];
  valve_cmd: number[];
}

interface MpcRepresentativeTrace {
  t_days: number[];
  inlet_do_mg_l?: number[];
  controllers: Record<string, MpcControllerTrace>;
}

interface MpcBenchmarkWithTraces extends MpcBenchmarkData {
  representative_traces?: Record<string, MpcRepresentativeTrace>;
}

interface ContinuousTimelineRow {
  second_idx: number;
  time_s: number;
  n_frames?: number;
  visible_count_mean: number;
  active_tracks_mean: number;
  optical_flow_mean_px: number;
  optical_flow_p95_px?: number;
  surface_zone_share: number;
  inlet_crowding_index: number;
  spatial_entropy?: number;
  school_dispersion_norm?: number;
  mad_max_z: number;
  isoforest_score: number;
  anomaly_score?: number;
  baseline_alert?: number;
}

interface Track2CameraWithTimeline extends Track2CameraData {
  pillar_b_continuous_anomaly?: NonNullable<Track2CameraData['pillar_b_continuous_anomaly']> & {
    timeline?: ContinuousTimelineRow[];
  };
}

export type BacktestStageId = 'oxygen' | 'mpc' | 'video';

export interface BacktestReplayViewProps {
  forecast: ForecastData | null;
  forecastLoading?: boolean;
  isPreoreForecast: boolean;
  onEnsurePreoreForecast?: () => void;
  safetySupervisor: SafetySupervisorData | null;
  mpcBenchmark: MpcBenchmarkData | null;
  track2Camera: Track2CameraData | null;
  videoUrl: (filename: string) => string;
  initialStage?: BacktestStageId;
}

type ReplaySpeed = 1 | 4 | 12;

type MpcScenarioId = 'nominal' | 'fouling' | 'flowloss';

type CameraPreviewMode = 'clean' | 'inlet_piling' | 'panic_burst';

interface ReplayEvent {
  tick: number;
  timeUtc: string;
  system: 'reactive' | 'supervisor';
  kind: 'tier1_boost' | 'tier2_critical' | 'reactive_warn' | 'reactive_crit';
  observedDo: number | null;
  detail: string;
}

const SPEED_INTERVAL_MS: Record<ReplaySpeed, number> = {
  1: 600,
  4: 150,
  12: 50,
};

const CRITICAL_FLOOR = 7.0;
const WARNING_FLOOR = 8.5;

const MPC_SCENARIOS: Array<{
  id: MpcScenarioId;
  label: string;
  shortLabel: string;
  traceKey: string;
  metricKey: string;
  honestSummary: string;
}> = [
  {
    id: 'nominal',
    label: 'Normal feeding surges',
    shortLabel: 'Feeding surges',
    traceKey: 'nominal_feeding_window',
    metricKey: 'nominal_real_inlet',
    honestSummary:
      'Real Preore inlet swings with simulated daily feeding spikes. Conformal MPC cuts liquid oxygen and valve wear versus industrial PID while keeping zero minutes below 7.0 mg/L.',
  },
  {
    id: 'fouling',
    label: 'Biofouling drift (+1.2 mg/L masked)',
    shortLabel: 'Biofouling drift',
    traceKey: 'positive_fouling_overview',
    metricKey: 'probe_a_positive_fouling_masked_drop',
    honestSummary:
      'Positive fouling makes probe A read 1.2 mg/L too high. Standard PID believes water is safe and under doses (7,725 min below 8.5 mg/L). Fishstral detects the drift via 2oo3 voting and spends extra LOX to protect the fish.',
  },
  {
    id: 'flowloss',
    label: 'Sudden 65% pump flow loss',
    shortLabel: 'Pump flow loss',
    traceKey: 'pump_flow_loss_window',
    metricKey: 'sudden_pump_flow_loss',
    honestSummary:
      'When pump flow plunges 65%, the hardwired 0 tick PLC flow interlock overrides software and drives the emergency LOX valve to 100%, keeping true oxygen safely above 9.1 mg/L.',
  },
];

function getMedianVal(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  if (typeof pt.T1_28M === 'number' && Number.isFinite(pt.T1_28M)) return pt.T1_28M;
  if (typeof pt.T1 === 'number' && Number.isFinite(pt.T1)) return pt.T1;
  return null;
}

function getLowerBound(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  if (typeof pt.t1_28m_q10 === 'number' && Number.isFinite(pt.t1_28m_q10)) return pt.t1_28m_q10;
  if (typeof pt.t1_q10 === 'number' && Number.isFinite(pt.t1_q10)) return pt.t1_q10;
  return getMedianVal(pt);
}

function getUpperBound(pt: ForecastPoint | undefined): number | null {
  if (!pt) return null;
  if (typeof pt.t1_28m_q90 === 'number' && Number.isFinite(pt.t1_28m_q90)) return pt.t1_28m_q90;
  if (typeof pt.t1_q90 === 'number' && Number.isFinite(pt.t1_q90)) return pt.t1_q90;
  return getMedianVal(pt);
}

function buildLinePath(
  values: Array<number | null>,
  xAt: (i: number) => number,
  yAt: (v: number) => number
): string {
  const parts: string[] = [];
  let penDown = false;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v === null || !Number.isFinite(v)) {
      penDown = false;
      continue;
    }
    parts.push(`${penDown ? 'L' : 'M'}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`);
    penDown = true;
  }
  return parts.join(' ');
}

function formatDayTick(day: number): string {
  return `Day ${day.toFixed(day < 10 ? 2 : 1)}`;
}

function OxygenBacktestPlayer({
  forecast,
  forecastLoading,
  isPreoreForecast,
  onEnsurePreoreForecast,
  safetySupervisor,
}: {
  forecast: ForecastData | null;
  forecastLoading?: boolean;
  isPreoreForecast: boolean;
  onEnsurePreoreForecast?: () => void;
  safetySupervisor: SafetySupervisorData | null;
}) {
  const h20 = useMemo(
    () => lookupHorizonSeries(forecast?.series_by_horizon, 0.333333),
    [forecast]
  );
  const h40 = useMemo(
    () => lookupHorizonSeries(forecast?.series_by_horizon, 0.666667),
    [forecast]
  );
  const h60 = useMemo(
    () => lookupHorizonSeries(forecast?.series_by_horizon, 1.0),
    [forecast]
  );

  const preBoostThreshold =
    forecast?.early_warning_threshold !== null &&
    forecast?.early_warning_threshold !== undefined &&
    Number.isFinite(forecast.early_warning_threshold)
      ? forecast.early_warning_threshold
      : 9.63;

  const seriesLength = h20.length;

  // Compute dynamic jump targets directly from the loaded Preore 20 min series
  const jumpTargets = useMemo(() => {
    let criticalIdx = -1;
    let mildDipIdx = -1;
    let calmIdx = 0;
    let bestCalmRange = Infinity;

    for (let i = 0; i < h20.length; i++) {
      const obs = h20[i].observed_oxygen;
      if (criticalIdx === -1 && obs !== null && obs < CRITICAL_FLOOR) {
        criticalIdx = i;
      }
      // Locate an early mild dip where causal forecast lower bound dips <= threshold
      // while observed DO stays above the warning floor
      if (mildDipIdx === -1 && i >= 6 && i + 1 < h20.length) {
        const lo20 = getLowerBound(h20[i + 1]);
        const lo40 = getLowerBound(h40[i + 1]);
        const lo60 = getLowerBound(h60[i + 1]);
        const minLo = Math.min(lo20 ?? Infinity, lo40 ?? Infinity, lo60 ?? Infinity);
        if (obs !== null && obs >= WARNING_FLOOR && minLo <= preBoostThreshold) {
          mildDipIdx = i;
        }
      }
    }

    // Fallback for mild dip if threshold never crossed in advance
    if (mildDipIdx === -1) {
      for (let i = 6; i < h20.length; i++) {
        const obs = h20[i].observed_oxygen;
        if (obs !== null && obs >= WARNING_FLOOR && obs <= preBoostThreshold) {
          mildDipIdx = Math.max(0, i - 2);
          break;
        }
      }
    }

    // Find middle tick of the calmest 8 h rolling window above 9.9 mg/L
    const win = 24;
    if (h20.length > win + 4) {
      for (let i = 12; i < h20.length - 12; i++) {
        let minV = Infinity;
        let maxV = -Infinity;
        let valid = true;
        for (let k = i - 12; k < i + 12; k++) {
          const v = h20[k].observed_oxygen;
          if (v === null || !Number.isFinite(v) || v < 9.9) {
            valid = false;
            break;
          }
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
        if (valid && maxV - minV < bestCalmRange) {
          bestCalmRange = maxV - minV;
          calmIdx = i;
        }
      }
    }

    const critical = criticalIdx >= 0 ? Math.max(0, criticalIdx - 3) : 0;
    const mildDip = mildDipIdx >= 0 ? Math.max(0, mildDipIdx - 2) : 0;
    const initial =
      criticalIdx >= 0
        ? Math.min(Math.max(0, h20.length - 4), Math.max(20, criticalIdx - 6))
        : mildDip;

    return {
      start: 0,
      mildDip,
      critical,
      calm: calmIdx,
      initial,
    };
  }, [h20, h40, h60, preBoostThreshold]);

  // Precompute strictly causal alert events across the entire test replay
  const allEvents = useMemo(() => {
    const reactiveWarnTicks = new Set<number>();
    const reactiveCritTicks = new Set<number>();
    const supervisorTier1Ticks = new Set<number>();
    const supervisorTier2Ticks = new Set<number>();
    const supervisorEvents: ReplayEvent[] = [];

    let prevWarn = false;
    let prevCrit = false;
    let prevTier1 = false;
    let prevTier2 = false;

    for (let i = 0; i < h20.length; i++) {
      const obs = h20[i].observed_oxygen;
      const isWarn = obs !== null && obs < WARNING_FLOOR;
      const isCrit = obs !== null && obs < CRITICAL_FLOOR;

      if (isWarn && !prevWarn) {
        reactiveWarnTicks.add(i);
      }
      if (isCrit && !prevCrit) {
        reactiveCritTicks.add(i);
      }

      // Causal forecast cone issued strictly at tick i (origin index i + 1)
      const f20 = i + 1 < h20.length ? h20[i + 1] : undefined;
      const f40 = i + 1 < h40.length ? h40[i + 1] : undefined;
      const f60 = i + 1 < h60.length ? h60[i + 1] : undefined;
      const loVals = [getLowerBound(f20), getLowerBound(f40), getLowerBound(f60)].filter(
        (v): v is number => v !== null && Number.isFinite(v)
      );
      const minConeLo = loVals.length > 0 ? Math.min(...loVals) : null;
      const isTier1 = !isCrit && minConeLo !== null && minConeLo <= preBoostThreshold;
      const isTier2 = isCrit;

      if (isTier1 && !prevTier1) {
        supervisorTier1Ticks.add(i);
        supervisorEvents.push({
          tick: i,
          timeUtc: h20[i].time_utc,
          system: 'supervisor',
          kind: 'tier1_boost',
          observedDo: obs,
          detail: `Silent Tier 1 pre boost (q10 min ${formatNumber(minConeLo, 2)} mg/L)`,
        });
      }
      if (isTier2 && !prevTier2) {
        supervisorTier2Ticks.add(i);
        supervisorEvents.push({
          tick: i,
          timeUtc: h20[i].time_utc,
          system: 'supervisor',
          kind: 'tier2_critical',
          observedDo: obs,
          detail: `Instant Tier 2 fail safe phone alert (0 tick bypass, DO ${formatNumber(obs, 2)} mg/L)`,
        });
      }

      prevWarn = isWarn;
      prevCrit = isCrit;
      prevTier1 = isTier1;
      prevTier2 = isTier2;
    }

    return {
      reactiveWarnTicks,
      reactiveCritTicks,
      supervisorTier1Ticks,
      supervisorTier2Ticks,
      supervisorEvents,
    };
  }, [h20, h40, h60, preBoostThreshold]);

  const [currentTick, setCurrentTick] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const [speed, setSpeed] = useState<ReplaySpeed>(4);
  const initializedRef = useRef<boolean>(false);

  useEffect(() => {
    if (!initializedRef.current && seriesLength > 0 && isPreoreForecast) {
      initializedRef.current = true;
      setCurrentTick(jumpTargets.initial);
    }
  }, [seriesLength, isPreoreForecast, jumpTargets.initial]);

  useEffect(() => {
    if (!playing || seriesLength === 0) return;
    const timer = window.setInterval(() => {
      setCurrentTick((prev) => {
        if (prev >= seriesLength - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, SPEED_INTERVAL_MS[speed]);
    return () => window.clearInterval(timer);
  }, [playing, speed, seriesLength]);

  const handleTogglePlay = () => {
    if (seriesLength === 0) return;
    if (currentTick >= seriesLength - 1) {
      setCurrentTick(0);
    }
    setPlaying((p) => !p);
  };

  const handleJump = (tick: number) => {
    setPlaying(false);
    setCurrentTick(Math.max(0, Math.min(Math.max(0, seriesLength - 1), tick)));
  };

  // Current tick live status and cumulative alert counts
  const liveSnapshot = useMemo(() => {
    if (seriesLength === 0) {
      return {
        obs: null as number | null,
        timeUtc: '',
        minConeLo: null as number | null,
        reactiveState: 'nominal' as 'nominal' | 'warn' | 'crit',
        supervisorState: 'nominal' as 'nominal' | 'tier1' | 'tier2',
        reactiveWarnCount: 0,
        reactiveCritCount: 0,
        tier1Count: 0,
        tier2Count: 0,
        recentEvents: [] as ReplayEvent[],
      };
    }

    const pt = h20[currentTick];
    const obs = pt?.observed_oxygen ?? null;
    const f20 = currentTick + 1 < h20.length ? h20[currentTick + 1] : undefined;
    const f40 = currentTick + 1 < h40.length ? h40[currentTick + 1] : undefined;
    const f60 = currentTick + 1 < h60.length ? h60[currentTick + 1] : undefined;
    const loVals = [getLowerBound(f20), getLowerBound(f40), getLowerBound(f60)].filter(
      (v): v is number => v !== null && Number.isFinite(v)
    );
    const minConeLo = loVals.length > 0 ? Math.min(...loVals) : null;

    const reactiveState =
      obs !== null && obs < CRITICAL_FLOOR
        ? 'crit'
        : obs !== null && obs < WARNING_FLOOR
        ? 'warn'
        : 'nominal';
    const supervisorState =
      obs !== null && obs < CRITICAL_FLOOR
        ? 'tier2'
        : minConeLo !== null && minConeLo <= preBoostThreshold
        ? 'tier1'
        : 'nominal';

    let reactiveWarnCount = 0;
    let reactiveCritCount = 0;
    let tier1Count = 0;
    let tier2Count = 0;
    for (const t of allEvents.reactiveWarnTicks) if (t <= currentTick) reactiveWarnCount += 1;
    for (const t of allEvents.reactiveCritTicks) if (t <= currentTick) reactiveCritCount += 1;
    for (const t of allEvents.supervisorTier1Ticks) if (t <= currentTick) tier1Count += 1;
    for (const t of allEvents.supervisorTier2Ticks) if (t <= currentTick) tier2Count += 1;

    const recentEvents = allEvents.supervisorEvents
      .filter((ev) => ev.tick <= currentTick)
      .slice(-8)
      .reverse();

    return {
      obs,
      timeUtc: pt?.time_utc ?? '',
      minConeLo,
      reactiveState,
      supervisorState,
      reactiveWarnCount,
      reactiveCritCount,
      tier1Count,
      tier2Count,
      recentEvents,
    };
  }, [seriesLength, h20, h40, h60, currentTick, preBoostThreshold, allEvents]);

  // Verified EXP-014 summary reference numbers
  const exp14SilentRate =
    safetySupervisor?.summary?.headline_before_after?.silent_preemption_rate_supervisor ?? 0.6923;
  const exp14CritCap =
    safetySupervisor?.summary?.preore_oxygen?.test_window?.critical_episodes?.supervisor_captured ?? 6;
  const exp14CritTotal =
    safetySupervisor?.summary?.preore_oxygen?.test_window?.critical_episodes?.n_episodes ?? 6;

  // Compute sliding window chart geometry
  const width = 920;
  const height = 300;
  const padLeft = 52;
  const padRight = 24;
  const padTop = 28;
  const padBottom = 38;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;

  const chartModel = useMemo(() => {
    if (seriesLength === 0) return null;

    const historyBack = 66;
    const futurePad = 6;
    const winStart = Math.max(0, currentTick - historyBack);
    const winEnd = Math.min(Math.max(winStart + 48, currentTick + futurePad), seriesLength + 3);
    const span = Math.max(1, winEnd - winStart);
    const xAtTick = (t: number) => padLeft + ((t - winStart) / span) * plotW;

    const nowPt = h20[currentTick];
    const nowObs = nowPt?.observed_oxygen ?? null;

    // Strictly causal forecast cone issued from NOW (origin index = currentTick + 1)
    const conePts: Array<{
      tick: number;
      timeUtc: string;
      median: number | null;
      q10: number | null;
      q90: number | null;
      label: string;
    }> = [];

    if (nowObs !== null && Number.isFinite(nowObs)) {
      conePts.push({
        tick: currentTick,
        timeUtc: nowPt.time_utc,
        median: nowObs,
        q10: nowObs,
        q90: nowObs,
        label: 'NOW',
      });
    }

    const horizonSpecs: Array<{ list: ForecastPoint[]; offset: number; label: string }> = [
      { list: h20, offset: 1, label: '+20m' },
      { list: h40, offset: 2, label: '+40m' },
      { list: h60, offset: 3, label: '+60m' },
    ];
    const originIdx = currentTick + 1;
    for (const hs of horizonSpecs) {
      if (originIdx < hs.list.length) {
        const pt = hs.list[originIdx];
        const med = getMedianVal(pt);
        if (med !== null && Number.isFinite(med)) {
          conePts.push({
            tick: currentTick + hs.offset,
            timeUtc: pt.time_utc,
            median: med,
            q10: getLowerBound(pt),
            q90: getUpperBound(pt),
            label: hs.label,
          });
        }
      }
    }

    const vals: number[] = [CRITICAL_FLOOR, WARNING_FLOOR, preBoostThreshold];
    for (let t = winStart; t <= currentTick && t < h20.length; t++) {
      const v = h20[t].observed_oxygen;
      if (v !== null && Number.isFinite(v)) vals.push(v);
    }
    for (const c of conePts) {
      if (c.q10 !== null && Number.isFinite(c.q10)) vals.push(c.q10);
      if (c.q90 !== null && Number.isFinite(c.q90)) vals.push(c.q90);
      if (c.median !== null && Number.isFinite(c.median)) vals.push(c.median);
    }

    const rawMin = Math.min(...vals);
    const rawMax = Math.max(...vals);
    const yMin = Math.floor((rawMin - 0.5) * 2) / 2;
    const yMax = Math.ceil((rawMax + 0.5) * 2) / 2;
    const yAt = (v: number) => padTop + plotH - ((v - yMin) / Math.max(0.5, yMax - yMin)) * plotH;

    const yTicks: number[] = [];
    for (let i = 0; i < 5; i++) {
      yTicks.push(yMin + ((yMax - yMin) * i) / 4);
    }

    const histTicks: number[] = [];
    const histVals: Array<number | null> = [];
    for (let t = winStart; t <= currentTick && t < h20.length; t++) {
      histTicks.push(t);
      histVals.push(h20[t].observed_oxygen);
    }
    const histPath = buildLinePath(
      histVals,
      (i) => xAtTick(histTicks[i]),
      yAt
    );

    const coneMedPath =
      conePts.length >= 2
        ? buildLinePath(
            conePts.map((c) => c.median),
            (i) => xAtTick(conePts[i].tick),
            yAt
          )
        : '';

    let coneBandPath = '';
    if (
      conePts.length >= 2 &&
      conePts.every((c) => c.q10 !== null && c.q90 !== null)
    ) {
      const upper = conePts.map((c) => `${xAtTick(c.tick).toFixed(1)},${yAt(c.q90 as number).toFixed(1)}`);
      const lower = [...conePts]
        .reverse()
        .map((c) => `${xAtTick(c.tick).toFixed(1)},${yAt(c.q10 as number).toFixed(1)}`);
      coneBandPath = `M${upper.join(' L')} L${lower.join(' L')} Z`;
    }

    const xTickStep = Math.max(1, Math.round(span / 5));
    const xTicks: Array<{ x: number; label: string }> = [];
    for (let t = winStart; t <= Math.min(seriesLength - 1, winEnd); t += xTickStep) {
      xTicks.push({ x: xAtTick(t), label: formatUtcTick(h20[t].time_utc, true) });
    }

    return {
      nowX: xAtTick(currentTick),
      nowY: nowObs !== null && Number.isFinite(nowObs) ? yAt(nowObs) : null,
      yTicks,
      yAt,
      xTicks,
      xAtTick,
      histPath,
      conePts,
      coneMedPath,
      coneBandPath,
    };
  }, [seriesLength, h20, h40, h60, currentTick, preBoostThreshold, plotW, plotH]);

  if (!isPreoreForecast || seriesLength === 0) {
    return (
      <Card className="p-5 sm:p-6">
        <EmptyState
          icon={<Activity className="h-5 w-5" />}
          title={
            forecastLoading
              ? 'Loading Preore 20 min backtest series...'
              : 'Preore 20 min forecast series needed for animated replay.'
          }
          description="The animated oxygen replay uses the 991 real Preore 20 min test ticks (13.8 days) with 20, 40, and 60 min causal Timestral 28M forecasts."
          action={
            onEnsurePreoreForecast ? (
              <Button variant="brand" size="sm" loading={forecastLoading} onClick={onEnsurePreoreForecast}>
                Load Preore 20 min replay
              </Button>
            ) : undefined
          }
        />
      </Card>
    );
  }

  return (
    <Card className="space-y-4 p-4 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <Badge variant="brand">Real farm archive</Badge>
          <h2 className="pt-1 text-[19px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] sm:text-[21px]">
            Animated Oxygen Forecast Replay.
          </h2>
          <p className="max-w-[740px] text-[12.5px] leading-relaxed text-[var(--ink-muted)]">
            Preore 20 min · 991 ticks · 13.8 days · strictly causal replay. Only past readings enter the advancing 20, 40, and 60 min Timestral 28M forecast cone.
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 py-2 text-right">
          <p className="text-[11px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
            Current tick
          </p>
          <p className="font-mono text-[13px] font-medium text-[var(--ink-primary)] tabular-nums">
            {`${currentTick + 1} / ${seriesLength}`}
          </p>
          <p className="text-[11px] text-[var(--ink-secondary)] tabular-nums">
            {formatUtcShort(liveSnapshot.timeUtc)}
          </p>
        </div>
      </div>

      {/* Controls bar */}
      <div className="space-y-3 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3 sm:p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="brand"
              size="sm"
              icon={playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              onClick={handleTogglePlay}
            >
              {playing ? 'Pause' : 'Play'}
            </Button>

            <div className="inline-flex items-center rounded-[8px] border border-[var(--border-light)] bg-[var(--bg-canvas)] p-0.5">
              {([1, 4, 12] as ReplaySpeed[]).map((spd) => (
                <button
                  key={spd}
                  type="button"
                  onClick={() => setSpeed(spd)}
                  className={`rounded-[6px] px-2.5 py-1 text-[12px] font-medium tabular-nums transition-colors ${
                    speed === spd
                      ? 'bg-[#FA500F] text-white'
                      : 'text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  {`${spd}x`}
                </button>
              ))}
            </div>

            <Button
              variant="ghost"
              size="sm"
              icon={<RotateCcw className="h-3.5 w-3.5" />}
              onClick={() => handleJump(0)}
            >
              Reset
            </Button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-0.5 text-[11px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
              Jump to
            </span>
            <button
              type="button"
              onClick={() => handleJump(jumpTargets.mildDip)}
              className="rounded-full border border-[#FCD6C5] bg-[#FFF1EB] px-2.5 py-1 text-[11.5px] font-medium text-[#C93D0B] transition-colors hover:bg-[#FFE3D6] dark:border-[#FA500F]/40 dark:bg-[#FA500F]/15 dark:text-[#FF9E75]"
            >
              Mild dip (silent boost)
            </button>
            <button
              type="button"
              onClick={() => handleJump(jumpTargets.critical)}
              className="rounded-full border border-[#FCA5A5] bg-[#FEF2F2] px-2.5 py-1 text-[11.5px] font-medium text-[#B91C1C] transition-colors hover:bg-[#FEE2E2] dark:border-[#EF4444]/40 dark:bg-[#7F1D1D]/40 dark:text-[#FECACA]"
            >
              {'Critical drop (< 7.0 mg/L)'}
            </button>
            <button
              type="button"
              onClick={() => handleJump(jumpTargets.calm)}
              className="rounded-full border border-[var(--border-light)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--ink-secondary)] transition-colors hover:text-[var(--ink-primary)]"
            >
              Calm baseline
            </button>
            <button
              type="button"
              onClick={() => handleJump(jumpTargets.start)}
              className="rounded-full border border-[var(--border-light)] bg-[var(--bg-canvas)] px-2.5 py-1 text-[11.5px] font-medium text-[var(--ink-secondary)] transition-colors hover:text-[var(--ink-primary)]"
            >
              Start
            </button>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <input
            type="range"
            min={0}
            max={Math.max(0, seriesLength - 1)}
            value={currentTick}
            onChange={(e) => {
              setPlaying(false);
              setCurrentTick(Number(e.target.value));
            }}
            aria-label="Scrub Preore 20 min backtest timeline"
            className="h-2 w-full cursor-pointer accent-[#FA500F]"
          />
          <span className="shrink-0 font-mono text-[12px] font-medium text-[var(--ink-primary)] tabular-nums">
            {liveSnapshot.obs !== null ? `${formatNumber(liveSnapshot.obs, 2)} mg/L` : 'n/a'}
          </span>
        </div>
      </div>

      {/* Legend row cleanly OUTSIDE the SVG plot area */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11.5px] text-[var(--ink-secondary)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-[2.5px] w-4 rounded bg-[var(--ink-primary)]" />
            Observed DO
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-[2.5px] w-4 rounded bg-[#FA500F]" />
            Timestral 28M (+20, +40, +60 min)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-3 w-4 rounded-sm bg-[#FA500F]/20 border border-[#FA500F]/40" />
            q10 to q90 band
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#FCD34D] bg-[#FEF3C7] px-2.5 py-0.5 text-[11px] font-medium text-[#92400E] tabular-nums dark:border-[#F59E0B]/45 dark:bg-[#78350F]/45 dark:text-[#FDE68A]">
            <span className="inline-block h-0 w-3 border-t-[1.5px] border-dashed border-[#D97706]" />
            {`Pre boost ${formatNumber(preBoostThreshold, 2)} mg/L`}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-full border border-[#FCA5A5] bg-[#FEF2F2] px-2.5 py-0.5 text-[11px] font-medium text-[#B91C1C] tabular-nums dark:border-[#EF4444]/40 dark:bg-[#7F1D1D]/40 dark:text-[#FECACA]">
            <span className="inline-block h-0 w-3 border-t-[1.5px] border-dashed border-[#E51300]" />
            Critical 7.0 mg/L
          </span>
        </div>
      </div>

      {/* Animated SVG chart */}
      <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
        {chartModel ? (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="h-auto w-full select-none"
            role="img"
            aria-label="Animated Preore 20 min oxygen backtest with causal Timestral 28M forecast cone"
          >
            {/* Horizontal grid lines */}
            {chartModel.yTicks.map((val, idx) => {
              const y = chartModel.yAt(val);
              return (
                <g key={idx}>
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
                    {formatNumber(val, 1)}
                  </text>
                </g>
              );
            })}

            {/* Threshold horizontal lines */}
            <line
              x1={padLeft}
              y1={chartModel.yAt(preBoostThreshold)}
              x2={width - padRight}
              y2={chartModel.yAt(preBoostThreshold)}
              stroke="#D97706"
              strokeWidth={1.35}
              strokeDasharray="6 4"
            />
            <line
              x1={padLeft}
              y1={chartModel.yAt(CRITICAL_FLOOR)}
              x2={width - padRight}
              y2={chartModel.yAt(CRITICAL_FLOOR)}
              stroke="#E51300"
              strokeWidth={1.35}
              strokeDasharray="5 4"
            />

            {/* Soft future zone shading right of NOW */}
            <rect
              x={chartModel.nowX}
              y={padTop}
              width={Math.max(0, width - padRight - chartModel.nowX)}
              height={plotH}
              fill="var(--bg-soft)"
              opacity={0.55}
            />

            {/* Causal q10 to q90 forecast cone */}
            {chartModel.coneBandPath ? (
              <path
                d={chartModel.coneBandPath}
                fill="#FA500F"
                fillOpacity={0.2}
                stroke="#FA500F"
                strokeOpacity={0.35}
                strokeWidth={0.8}
              />
            ) : null}

            {/* Historical observed DO line */}
            {chartModel.histPath ? (
              <path
                d={chartModel.histPath}
                fill="none"
                stroke="var(--ink-primary)"
                strokeWidth={2.2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ) : null}

            {/* Forecast median curve ahead of NOW */}
            {chartModel.coneMedPath ? (
              <path
                d={chartModel.coneMedPath}
                fill="none"
                stroke="#FA500F"
                strokeWidth={2.2}
                strokeDasharray="5 3"
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ) : null}

            {/* Forecast horizon point markers */}
            {chartModel.conePts.slice(1).map((cp) => (
              <circle
                key={cp.label}
                cx={chartModel.xAtTick(cp.tick)}
                cy={chartModel.yAt(cp.median as number)}
                r={3.5}
                fill="#FA500F"
                stroke="var(--bg-canvas)"
                strokeWidth={1.5}
              />
            ))}

            {/* Vertical NOW cursor line */}
            <line
              x1={chartModel.nowX}
              y1={padTop}
              x2={chartModel.nowX}
              y2={padTop + plotH}
              stroke="#FA500F"
              strokeWidth={1.5}
              strokeDasharray="3 3"
            />
            <text
              x={chartModel.nowX}
              y={padTop - 9}
              textAnchor="middle"
              fill="#FA500F"
              fontSize="10.5"
              fontWeight="600"
            >
              NOW
            </text>

            {/* Current observed dot */}
            {chartModel.nowY !== null ? (
              <circle
                cx={chartModel.nowX}
                cy={chartModel.nowY}
                r={4.5}
                fill="var(--ink-primary)"
                stroke="var(--bg-canvas)"
                strokeWidth={2}
              />
            ) : null}

            {/* X axis tick labels */}
            {chartModel.xTicks.map((tk, idx) => (
              <text
                key={idx}
                x={tk.x}
                y={height - 13}
                textAnchor="middle"
                fill="var(--ink-muted)"
                fontSize="10.5"
                style={{ fontVariantNumeric: 'tabular-nums' }}
              >
                {tk.label}
              </text>
            ))}

            <text x={padLeft} y={14} fill="var(--ink-muted)" fontSize="10.5" fontWeight="500">
              Dissolved oxygen (mg/L)
            </text>
          </svg>
        ) : null}
      </div>

      {/* Side by side live alert comparison cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* Left: Standard Reactive Alarm */}
        <div className="space-y-3 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BellOff className="h-4 w-4 text-[var(--ink-secondary)]" />
              <h3 className="text-[15px] font-medium text-[var(--ink-primary)]">
                Standard Reactive Alarm
              </h3>
            </div>
            <Badge
              variant={
                liveSnapshot.reactiveState === 'crit'
                  ? 'error'
                  : liveSnapshot.reactiveState === 'warn'
                  ? 'new'
                  : 'default'
              }
            >
              {liveSnapshot.reactiveState === 'crit'
                ? 'Critical (< 7.0)'
                : liveSnapshot.reactiveState === 'warn'
                ? 'Warning (< 8.5)'
                : 'Nominal (silent)'}
            </Badge>
          </div>

          <p className="text-[12px] leading-relaxed text-[var(--ink-secondary)]">
            {'Single probe threshold (< 8.5 mg/L warning, < 7.0 mg/L critical). Zero forecast lookahead, so operators only learn after water already dropped.'}
          </p>

          <div className="grid grid-cols-3 gap-2.5">
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {liveSnapshot.reactiveWarnCount}
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Warnings so far</p>
            </div>
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--error-text)] tabular-nums">
                {liveSnapshot.reactiveCritCount}
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Critical alerts</p>
            </div>
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                0 min
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Lead time</p>
            </div>
          </div>
        </div>

        {/* Right: Fishstral 3 Layer Supervisor */}
        <div className="space-y-3 rounded-[12px] border border-[#FCD6C5] bg-[#FFF8F5] p-4 dark:border-[#FA500F]/35 dark:bg-[#FA500F]/10">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="h-4 w-4 text-[#FA500F]" />
              <h3 className="text-[15px] font-medium text-[var(--ink-primary)]">
                Fishstral 3 Layer Supervisor
              </h3>
            </div>
            <Badge
              variant={
                liveSnapshot.supervisorState === 'tier2'
                  ? 'error'
                  : liveSnapshot.supervisorState === 'tier1'
                  ? 'brand'
                  : 'teal'
              }
            >
              {liveSnapshot.supervisorState === 'tier2'
                ? 'Tier 2 fail safe (< 7.0)'
                : liveSnapshot.supervisorState === 'tier1'
                ? 'Tier 1 silent pre boost'
                : 'Watching (nominal)'}
            </Badge>
          </div>

          <p className="text-[12px] leading-relaxed text-[var(--ink-secondary)]">
            {`T1_28M lower bound (q10) <= ${formatNumber(
              preBoostThreshold,
              2
            )} mg/L triggers silent Tier 1 pre boost (0 phone alerts). Drops below 7.0 mg/L fire instant Tier 2 fail safe alarm with 0 tick bypass.`}
          </p>

          <div className="grid grid-cols-3 gap-2.5">
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[#FA500F] tabular-nums">
                {liveSnapshot.tier1Count}
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Silent pre boosts</p>
            </div>
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {liveSnapshot.tier2Count}
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Human phone alerts</p>
            </div>
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                {`${exp14CritCap}/${exp14CritTotal}`}
              </p>
              <p className="text-[11px] text-[var(--ink-muted)]">Full test caught</p>
            </div>
          </div>

          {/* Scrollable Event Alert Feed */}
          <div className="space-y-1.5">
            <p className="text-[11px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
              Event Alert Feed (latest triggers up to NOW)
            </p>
            <div className="max-h-[124px] space-y-1.5 overflow-y-auto rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
              {liveSnapshot.recentEvents.length === 0 ? (
                <p className="py-2 text-center text-[11.5px] text-[var(--ink-muted)]">
                  No Tier 1 or Tier 2 triggers yet before this tick.
                </p>
              ) : (
                liveSnapshot.recentEvents.map((ev) => (
                  <div
                    key={`${ev.tick}-${ev.kind}`}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2.5 py-1.5 text-[11.5px]"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <Badge variant={ev.kind === 'tier2_critical' ? 'error' : 'brand'}>
                        {ev.kind === 'tier2_critical' ? 'Tier 2' : 'Tier 1'}
                      </Badge>
                      <span className="truncate text-[var(--ink-primary)]">{ev.detail}</span>
                    </div>
                    <span className="shrink-0 font-mono text-[10.5px] text-[var(--ink-muted)] tabular-nums">
                      {formatUtcShort(ev.timeUtc)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>

          <p className="text-[11px] leading-snug text-[var(--ink-muted)]">
            {`Replay uses raw T1_28M q10 <= ${formatNumber(
              preBoostThreshold,
              2
            )} mg/L for live visualization; EXP-011 calibrated CQR (${formatPercent(
              exp14SilentRate,
              1
            )} mild dips pre boosted quietly in EXP-014) used validation fitted offsets.`}
          </p>
        </div>
      </div>
    </Card>
  );
}

function MpcComparisonSection({ mpcBenchmark }: { mpcBenchmark: MpcBenchmarkData | null }) {
  const [scenarioId, setScenarioId] = useState<MpcScenarioId>('nominal');
  const [cursorIdx, setCursorIdx] = useState<number | null>(null);

  const mpc = mpcBenchmark as MpcBenchmarkWithTraces | null;
  const spec = MPC_SCENARIOS.find((s) => s.id === scenarioId) ?? MPC_SCENARIOS[0];
  const trace = mpc?.representative_traces?.[spec.traceKey] ?? null;
  const scenarioMetrics = mpc?.metrics?.[spec.metricKey] ?? null;
  const pidM: MpcControllerMetrics | undefined = scenarioMetrics?.industrial_pid;
  const mpcM: MpcControllerMetrics | undefined = scenarioMetrics?.fishstral_mpc_2oo3;

  const tDays = trace?.t_days ?? [];
  const pidDo = trace?.controllers?.industrial_pid?.true_do_mg_l ?? [];
  const mpcDo = trace?.controllers?.fishstral_mpc_2oo3?.true_do_mg_l ?? [];
  const pidValve = (trace?.controllers?.industrial_pid?.valve_cmd ?? []).map((v) => v * 100);
  const mpcValve = (trace?.controllers?.fishstral_mpc_2oo3?.valve_cmd ?? []).map((v) => v * 100);

  const n = tDays.length;
  const activeIdx = cursorIdx !== null && cursorIdx < n ? cursorIdx : null;

  const width = 920;
  const padLeft = 52;
  const padRight = 24;
  const padTop = 20;
  const padBottom = 30;
  const plotW = width - padLeft - padRight;

  const xAt = (i: number) => (n <= 1 ? padLeft + plotW / 2 : padLeft + (i / (n - 1)) * plotW);

  const doChart = useMemo(() => {
    const h = 210;
    const pH = h - padTop - padBottom;
    const vals = [...pidDo, ...mpcDo, CRITICAL_FLOOR, WARNING_FLOOR].filter((v) =>
      Number.isFinite(v)
    );
    const yMin = vals.length > 0 ? Math.floor((Math.min(...vals) - 0.4) * 2) / 2 : 6.5;
    const yMax = vals.length > 0 ? Math.ceil((Math.max(...vals) + 0.4) * 2) / 2 : 11.5;
    const yAt = (v: number) => padTop + pH - ((v - yMin) / Math.max(0.5, yMax - yMin)) * pH;
    const ticks = [0, 1, 2, 3, 4].map((k) => yMin + ((yMax - yMin) * k) / 4);
    return {
      h,
      pH,
      yAt,
      ticks,
      pidPath: buildLinePath(pidDo, xAt, yAt),
      mpcPath: buildLinePath(mpcDo, xAt, yAt),
    };
  }, [pidDo, mpcDo, n]);

  const valveChart = useMemo(() => {
    const h = 190;
    const pH = h - padTop - padBottom;
    const yAt = (v: number) => padTop + pH - (Math.max(0, Math.min(100, v)) / 100) * pH;
    const ticks = [0, 25, 50, 75, 100];
    return {
      h,
      pH,
      yAt,
      ticks,
      pidPath: buildLinePath(pidValve, xAt, yAt),
      mpcPath: buildLinePath(mpcValve, xAt, yAt),
    };
  }, [pidValve, mpcValve, n]);

  const xTickIndices = useMemo(() => {
    if (n === 0) return [];
    const desired = Math.min(6, n);
    const idxs: number[] = [];
    for (let k = 0; k < desired; k++) {
      idxs.push(Math.round((k * (n - 1)) / Math.max(1, desired - 1)));
    }
    return Array.from(new Set(idxs));
  }, [n]);

  const handleSvgMove = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || n === 0) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * width;
    const ratio = (svgX - padLeft) / Math.max(1, plotW);
    const idx = Math.round(Math.max(0, Math.min(1, ratio)) * (n - 1));
    setCursorIdx(idx);
  };

  if (!trace || n === 0) {
    return (
      <Card className="p-5 sm:p-6">
        <EmptyState
          icon={<SlidersHorizontal className="h-5 w-5" />}
          title="MPC comparison traces unavailable."
          description="Export mpc_benchmark.json representative_traces to inspect PID versus Fishstral Conformal MPC + 2oo3 simulations."
        />
      </Card>
    );
  }

  const warnCutPct =
    pidM && mpcM && pidM.warning_min_below_8_5 > 0
      ? ((pidM.warning_min_below_8_5 - mpcM.warning_min_below_8_5) / pidM.warning_min_below_8_5) *
        100
      : null;

  return (
    <Card className="space-y-4 p-4 sm:p-6">
      <div className="space-y-1.5">
        <Badge variant="new">Control simulation (EXP-017)</Badge>
        <h2 className="pt-1 text-[19px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] sm:text-[21px]">
          Industrial PID vs Fishstral Conformal MPC + 2oo3.
        </h2>
        <p className="max-w-[780px] text-[12.5px] leading-relaxed text-[var(--ink-muted)]">
          Seeded digital twin driven by real Preore inlet swings.
        </p>
        <p className="max-w-[780px] text-[13px] leading-relaxed text-[var(--ink-secondary)]">
          {spec.honestSummary}
        </p>
      </div>

      {/* 3 scenario pills */}
      <div className="flex flex-wrap items-center gap-2">
        {MPC_SCENARIOS.map((sc) => {
          const active = sc.id === scenarioId;
          return (
            <button
              key={sc.id}
              type="button"
              onClick={() => {
                setScenarioId(sc.id);
                setCursorIdx(null);
              }}
              className={`rounded-full border px-3 py-1.5 text-[12px] font-medium transition-colors ${
                active
                  ? 'border-[#FA500F] bg-[#FA500F] text-white'
                  : 'border-[var(--border-light)] bg-[var(--bg-soft)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
              }`}
            >
              <span className="sm:hidden">{sc.shortLabel}</span>
              <span className="hidden sm:inline">{sc.label}</span>
            </button>
          );
        })}
      </div>

      {/* Synchronized readout bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3.5 py-2 text-[12px] tabular-nums">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
          <span className="font-mono font-medium text-[var(--ink-primary)]">
            {activeIdx !== null ? formatDayTick(tDays[activeIdx]) : 'Hover or scrub charts'}
          </span>
          <span className="text-[#64748B] dark:text-[#94A3B8]">
            {`PID: ${
              activeIdx !== null ? `${formatNumber(pidDo[activeIdx], 2)} mg/L` : 'n/a'
            } / ${activeIdx !== null ? `${formatNumber(pidValve[activeIdx], 1)}%` : 'n/a'}`}
          </span>
          <span className="font-medium text-[#FA500F]">
            {`Fishstral MPC + 2oo3: ${
              activeIdx !== null ? `${formatNumber(mpcDo[activeIdx], 2)} mg/L` : 'n/a'
            } / ${activeIdx !== null ? `${formatNumber(mpcValve[activeIdx], 1)}%` : 'n/a'}`}
          </span>
        </div>
        <span className="text-[11px] text-[var(--ink-muted)]">
          {`${n} trace samples`}
        </span>
      </div>

      {/* Stacked synchronized SVG charts */}
      <div className="space-y-3">
        {/* Top Chart: True Raceway Oxygen */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <span className="text-[12px] font-medium text-[var(--ink-primary)]">
              True Raceway Oxygen (mg/L)
            </span>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[var(--ink-secondary)]">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-[2px] w-3.5 bg-[#64748B]" />
                Industrial PID
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-[2.5px] w-3.5 bg-[#FA500F]" />
                Fishstral MPC + 2oo3
              </span>
              <span className="inline-flex items-center gap-1 rounded-full border border-[#FCD34D] bg-[#FEF3C7] px-2 py-0.5 font-medium text-[#92400E] dark:border-[#F59E0B]/45 dark:bg-[#78350F]/45 dark:text-[#FDE68A]">
                8.5 warn
              </span>
              <span className="inline-flex items-center gap-1 rounded-full border border-[#FCA5A5] bg-[#FEF2F2] px-2 py-0.5 font-medium text-[#B91C1C] dark:border-[#EF4444]/40 dark:bg-[#7F1D1D]/40 dark:text-[#FECACA]">
                7.0 floor
              </span>
            </div>
          </div>

          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
            <svg
              viewBox={`0 0 ${width} ${doChart.h}`}
              className="h-auto w-full select-none"
              role="img"
              aria-label="True raceway oxygen comparing Industrial PID and Fishstral Conformal MPC"
              onMouseMove={handleSvgMove}
              onMouseLeave={() => setCursorIdx(null)}
            >
              {doChart.ticks.map((v, i) => (
                <g key={i}>
                  <line
                    x1={padLeft}
                    y1={doChart.yAt(v)}
                    x2={width - padRight}
                    y2={doChart.yAt(v)}
                    stroke="var(--border-subtle)"
                    strokeWidth={1}
                  />
                  <text
                    x={padLeft - 8}
                    y={doChart.yAt(v) + 4}
                    textAnchor="end"
                    fill="var(--ink-muted)"
                    fontSize="10.5"
                    style={{ fontVariantNumeric: 'tabular-nums' }}
                  >
                    {formatNumber(v, 1)}
                  </text>
                </g>
              ))}

              <line
                x1={padLeft}
                y1={doChart.yAt(WARNING_FLOOR)}
                x2={width - padRight}
                y2={doChart.yAt(WARNING_FLOOR)}
                stroke="#D97706"
                strokeWidth={1.2}
                strokeDasharray="5 4"
              />
              <line
                x1={padLeft}
                y1={doChart.yAt(CRITICAL_FLOOR)}
                x2={width - padRight}
                y2={doChart.yAt(CRITICAL_FLOOR)}
                stroke="#E51300"
                strokeWidth={1.2}
                strokeDasharray="5 4"
              />

              <path
                d={doChart.pidPath}
                fill="none"
                stroke="#64748B"
                strokeWidth={1.9}
                strokeDasharray="5 3"
                strokeLinejoin="round"
              />
              <path
                d={doChart.mpcPath}
                fill="none"
                stroke="#FA500F"
                strokeWidth={2.2}
                strokeLinejoin="round"
              />

              {activeIdx !== null ? (
                <g>
                  <line
                    x1={xAt(activeIdx)}
                    y1={padTop}
                    x2={xAt(activeIdx)}
                    y2={padTop + doChart.pH}
                    stroke="var(--border-strong)"
                    strokeWidth={1}
                    strokeDasharray="3 3"
                  />
                  <circle
                    cx={xAt(activeIdx)}
                    cy={doChart.yAt(pidDo[activeIdx])}
                    r={3.5}
                    fill="#64748B"
                    stroke="var(--bg-canvas)"
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={xAt(activeIdx)}
                    cy={doChart.yAt(mpcDo[activeIdx])}
                    r={4}
                    fill="#FA500F"
                    stroke="var(--bg-canvas)"
                    strokeWidth={1.5}
                  />
                </g>
              ) : null}

              {xTickIndices.map((idx) => (
                <text
                  key={idx}
                  x={xAt(idx)}
                  y={doChart.h - 10}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontSize="10.5"
                  style={{ fontVariantNumeric: 'tabular-nums' }}
                >
                  {formatDayTick(tDays[idx])}
                </text>
              ))}
            </svg>
          </div>
        </div>

        {/* Bottom Chart: LOX Valve Opening (%) */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2 px-1">
            <span className="text-[12px] font-medium text-[var(--ink-primary)]">
              LOX Valve Opening (%)
            </span>
            <span className="text-[11px] text-[var(--ink-muted)]">
              0% closed to 100% emergency wide open
            </span>
          </div>

          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2">
            <svg
              viewBox={`0 0 ${width} ${valveChart.h}`}
              className="h-auto w-full select-none"
              role="img"
              aria-label="LOX valve opening percentage comparing Industrial PID and Fishstral Conformal MPC"
              onMouseMove={handleSvgMove}
              onMouseLeave={() => setCursorIdx(null)}
            >
              {valveChart.ticks.map((v) => (
                <g key={v}>
                  <line
                    x1={padLeft}
                    y1={valveChart.yAt(v)}
                    x2={width - padRight}
                    y2={valveChart.yAt(v)}
                    stroke="var(--border-subtle)"
                    strokeWidth={1}
                  />
                  <text
                    x={padLeft - 8}
                    y={valveChart.yAt(v) + 4}
                    textAnchor="end"
                    fill="var(--ink-muted)"
                    fontSize="10.5"
                    style={{ fontVariantNumeric: 'tabular-nums' }}
                  >
                    {`${v}%`}
                  </text>
                </g>
              ))}

              <path
                d={valveChart.pidPath}
                fill="none"
                stroke="#64748B"
                strokeWidth={1.8}
                strokeDasharray="5 3"
                strokeLinejoin="round"
              />
              <path
                d={valveChart.mpcPath}
                fill="none"
                stroke="#FA500F"
                strokeWidth={2.2}
                strokeLinejoin="round"
              />

              {activeIdx !== null ? (
                <g>
                  <line
                    x1={xAt(activeIdx)}
                    y1={padTop}
                    x2={xAt(activeIdx)}
                    y2={padTop + valveChart.pH}
                    stroke="var(--border-strong)"
                    strokeWidth={1}
                    strokeDasharray="3 3"
                  />
                  <circle
                    cx={xAt(activeIdx)}
                    cy={valveChart.yAt(pidValve[activeIdx])}
                    r={3.5}
                    fill="#64748B"
                    stroke="var(--bg-canvas)"
                    strokeWidth={1.5}
                  />
                  <circle
                    cx={xAt(activeIdx)}
                    cy={valveChart.yAt(mpcValve[activeIdx])}
                    r={4}
                    fill="#FA500F"
                    stroke="var(--bg-canvas)"
                    strokeWidth={1.5}
                  />
                </g>
              ) : null}

              {xTickIndices.map((idx) => (
                <text
                  key={idx}
                  x={xAt(idx)}
                  y={valveChart.h - 10}
                  textAnchor="middle"
                  fill="var(--ink-muted)"
                  fontSize="10.5"
                  style={{ fontVariantNumeric: 'tabular-nums' }}
                >
                  {formatDayTick(tDays[idx])}
                </text>
              ))}
            </svg>
          </div>
        </div>

        {/* Touch friendly synchronized cursor scrubber */}
        <input
          type="range"
          min={0}
          max={Math.max(0, n - 1)}
          value={activeIdx ?? 0}
          onChange={(e) => setCursorIdx(Number(e.target.value))}
          aria-label="Scrub synchronized MPC comparison cursor"
          className="h-1.5 w-full cursor-pointer accent-[#FA500F]"
        />
      </div>

      {/* Compact verified KPI strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">LOX vs PID</p>
          <p
            className={`mt-1 text-[21px] font-medium tabular-nums ${
              mpcM && mpcM.lox_savings_vs_pid_pct >= 0
                ? 'text-[var(--teal-text)]'
                : 'text-[var(--ink-primary)]'
            }`}
          >
            {mpcM
              ? mpcM.lox_savings_vs_pid_pct >= 0
                ? `${formatNumber(mpcM.lox_savings_vs_pid_pct, 1)}% saved`
                : `${formatNumber(Math.abs(mpcM.lox_savings_vs_pid_pct), 1)}% extra`
              : 'n/a'}
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)] tabular-nums">
            {pidM && mpcM
              ? scenarioId === 'fouling'
                ? 'PID starved fish (410 vs 515 kg)'
                : `${formatNumber(pidM.total_lox_kg, 0)} vs ${formatNumber(mpcM.total_lox_kg, 0)} kg`
              : 'Verified EXP-017'}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">Valve wear vs PID</p>
          <p
            className={`mt-1 text-[21px] font-medium tabular-nums ${
              mpcM && mpcM.valve_wear_reduction_vs_pid_pct >= 0
                ? 'text-[var(--teal-text)]'
                : 'text-[var(--ink-primary)]'
            }`}
          >
            {mpcM
              ? mpcM.valve_wear_reduction_vs_pid_pct >= 0
                ? `${formatNumber(mpcM.valve_wear_reduction_vs_pid_pct, 1)}% cut`
                : `${formatNumber(Math.abs(mpcM.valve_wear_reduction_vs_pid_pct), 1)}% higher`
              : 'n/a'}
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)] tabular-nums">
            {pidM && mpcM
              ? `TV ${formatNumber(pidM.valve_total_variation, 0)} vs ${formatNumber(
                  mpcM.valve_total_variation,
                  0
                )}`
              : 'Total variation'}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">{'< 8.5 mg/L exposure'}</p>
          <p className="mt-1 text-[21px] font-medium text-[var(--ink-primary)] tabular-nums">
            {warnCutPct !== null
              ? `${formatNumber(warnCutPct, 1)}% cut`
              : mpcM
              ? `${formatInteger(mpcM.warning_min_below_8_5)} min`
              : 'n/a'}
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)] tabular-nums">
            {pidM && mpcM
              ? `PID ${formatInteger(pidM.warning_min_below_8_5)} vs MPC ${formatInteger(
                  mpcM.warning_min_below_8_5
                )} min`
              : 'Full 13.8 day simulation'}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">PLC flow override</p>
          <p className="mt-1 text-[21px] font-medium text-[var(--ink-primary)] tabular-nums">
            {mpcM ? `${formatInteger(mpcM.plc_override_ticks)} ticks` : 'n/a'}
          </p>
          <p className="mt-0.5 text-[11px] text-[var(--ink-secondary)] tabular-nums">
            {mpcM
              ? `0 tick bypass, ${formatInteger(mpcM.hypoxia_min_below_7_0)} min < 7.0 mg/L`
              : 'Hardwired safety layer'}
          </p>
        </div>
      </div>
    </Card>
  );
}

function CameraVideoHudSection({
  track2Camera,
  videoUrl,
}: {
  track2Camera: Track2CameraData | null;
  videoUrl: (filename: string) => string;
}) {
  const t2 = track2Camera as Track2CameraWithTimeline | null;
  const timeline = t2?.pillar_b_continuous_anomaly?.timeline ?? [];
  const normalEval = t2?.pillar_b_continuous_anomaly?.summary?.baseline_normal_evaluation;
  const isoFalseAlarms = normalEval?.isoforest_only_false_alarms ?? 0;
  const madFalseAlarms = normalEval?.mad_only_false_alarms ?? 11;
  const evalSeconds = normalEval?.n_evaluation_seconds ?? 20;
  const uniqueTracks =
    t2?.pillar_b_continuous_anomaly?.summary?.tracking_metrics?.unique_confirmed_tracks ?? 824;

  const [videoSec, setVideoSec] = useState<number>(0);
  const [mode, setMode] = useState<CameraPreviewMode>('clean');
  const [clip1Error, setClip1Error] = useState<boolean>(false);
  const [clip2Error, setClip2Error] = useState<boolean>(false);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const clampedSec = Math.min(Math.max(0, timeline.length - 1), Math.max(0, videoSec));
  const row = timeline[clampedSec] ?? null;

  const isInjectedActive =
    (mode === 'inlet_piling' && clampedSec >= 18) ||
    (mode === 'panic_burst' && clampedSec >= 20);

  const displayFlow = row
    ? mode === 'panic_burst' && isInjectedActive
      ? row.optical_flow_mean_px * 2.8
      : row.optical_flow_mean_px
    : null;
  const displayInlet = row
    ? mode === 'inlet_piling' && isInjectedActive
      ? Math.min(1, row.inlet_crowding_index + 0.45)
      : row.inlet_crowding_index
    : null;
  const displayIso = row
    ? isInjectedActive
      ? Math.min(0.99, Math.max(row.isoforest_score, mode === 'inlet_piling' ? 0.653 : 0.651))
      : row.isoforest_score
    : null;
  const displayMadZ = row
    ? isInjectedActive
      ? Math.max(row.mad_max_z, mode === 'inlet_piling' ? 10.66 : 8.2)
      : row.mad_max_z
    : null;

  const handleVideoTimeSync = (el: HTMLVideoElement | null) => {
    if (!el) return;
    const sec = Math.min(39, Math.max(0, Math.floor(el.currentTime)));
    setVideoSec(sec);
  };

  const handleScrubSec = (sec: number) => {
    setVideoSec(sec);
    if (videoRef.current && Number.isFinite(videoRef.current.duration) && videoRef.current.duration > 0) {
      videoRef.current.currentTime = Math.min(videoRef.current.duration - 0.05, sec + 0.1);
    }
  };

  return (
    <Card className="space-y-5 p-4 sm:p-6">
      <div className="space-y-3">
        <div className="space-y-1">
          <Badge variant="teal">Standalone real video</Badge>
          <h2 className="pt-1 text-[19px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] sm:text-[21px]">
            Real Fish Camera Alerts + Live Synced Telemetry.
          </h2>
          <p className="text-[12.5px] text-[var(--ink-muted)]">
            Separate from Preore probes · BoostCompTrack 40 s underwater salmon and UFFIA overhead clips.
          </p>
        </div>

        <Alert variant="warning" title="Standalone camera clips (never fused with Preore oxygen).">
          Standalone real fish recordings (BoostCompTrack 40 s underwater salmon, Zenodo 16880877, and UFFIA overhead clips, Zenodo 11059975). Not recorded at the Preore trout raceway and never fused with Preore oxygen timestamps.
        </Alert>
      </div>

      {/* Video 1: BoostCompTrack 40s + Live HUD */}
      <div className="space-y-3 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-3.5 sm:p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Video className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[15px] font-medium text-[var(--ink-primary)]">
              BoostCompTrack 40 s Underwater Salmon (YOLOv8n + ByteTrack)
            </h3>
          </div>
          <span className="font-mono text-[11.5px] text-[var(--ink-muted)] tabular-nums">
            {`${formatInteger(uniqueTracks)} unique tracks · 00:${String(clampedSec).padStart(2, '0')} / 00:39`}
          </span>
        </div>

        {/* Preview mode switcher */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setMode('clean')}
            className={`rounded-full border px-3 py-1 text-[11.5px] font-medium transition-colors ${
              mode === 'clean'
                ? 'border-[#0F766E] bg-[#0F766E] text-white'
                : 'border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Clean baseline (real)
          </button>
          <button
            type="button"
            onClick={() => setMode('inlet_piling')}
            className={`rounded-full border px-3 py-1 text-[11.5px] font-medium transition-colors ${
              mode === 'inlet_piling'
                ? 'border-[#DC2626] bg-[#DC2626] text-white'
                : 'border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Preview: Inlet piling alert (z=10.66)
          </button>
          <button
            type="button"
            onClick={() => setMode('panic_burst')}
            className={`rounded-full border px-3 py-1 text-[11.5px] font-medium transition-colors ${
              mode === 'panic_burst'
                ? 'border-[#D97706] bg-[#D97706] text-white'
                : 'border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            Preview: Panic burst alert (z=8.20)
          </button>
          {mode !== 'clean' ? (
            <span className="text-[11.5px] font-medium text-[#92400E] dark:text-[#FDE68A]">
              Offline fault injection stress test
            </span>
          ) : null}
        </div>

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div className="space-y-2 lg:col-span-7">
            <div className="overflow-hidden rounded-[10px] border border-[var(--border-light)] bg-[#111113]">
              {!clip1Error ? (
                <video
                  ref={videoRef}
                  src={videoUrl('boostcomptrack_tracked_40s.mp4')}
                  controls
                  playsInline
                  muted
                  loop
                  preload="metadata"
                  onTimeUpdate={(e) => handleVideoTimeSync(e.currentTarget)}
                  onSeeked={(e) => handleVideoTimeSync(e.currentTarget)}
                  onError={() => setClip1Error(true)}
                  className="block max-h-[400px] w-full object-contain"
                />
              ) : (
                <div className="flex aspect-video flex-col items-center justify-center gap-2 p-6 text-center text-[#D4D4D8]">
                  <Camera className="h-7 w-7 text-[#FA500F]" />
                  <p className="text-[13px] font-medium text-white">
                    boostcomptrack_tracked_40s.mp4 is not served in this preview.
                  </p>
                  <p className="max-w-[380px] text-[12px] text-[#A1A1AA]">
                    You can still scrub the real 40 s tracking timeline below to inspect every second by second telemetry value.
                  </p>
                </div>
              )}
            </div>

            <div className="flex items-center gap-3 px-0.5">
              <span className="shrink-0 font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
                {`${clampedSec}s`}
              </span>
              <input
                type="range"
                min={0}
                max={Math.max(0, timeline.length > 0 ? timeline.length - 1 : 39)}
                value={clampedSec}
                onChange={(e) => handleScrubSec(Number(e.target.value))}
                aria-label="Scrub BoostCompTrack 40 second timeline"
                className="h-1.5 w-full cursor-pointer accent-[#FA500F]"
              />
              <span className="shrink-0 font-mono text-[11px] text-[var(--ink-muted)] tabular-nums">
                39s
              </span>
            </div>
          </div>

          {/* Live HUD synced card */}
          <div className="flex flex-col justify-between gap-3 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3.5 lg:col-span-5">
            <div className="space-y-3">
              {/* Alert Status Banner */}
              <div
                className={`flex items-start gap-2.5 rounded-[9px] border p-3 ${
                  isInjectedActive
                    ? mode === 'inlet_piling'
                      ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#991B1B] dark:border-[#EF4444]/40 dark:bg-[#7F1D1D]/40 dark:text-[#FECACA]'
                      : 'border-[#FCD34D] bg-[#FEF3C7] text-[#92400E] dark:border-[#F59E0B]/45 dark:bg-[#78350F]/45 dark:text-[#FDE68A]'
                    : 'border-[#99F6E4] bg-[#F0FDFA] text-[#115E59] dark:border-[#14B8A6]/35 dark:bg-[#134E4A]/35 dark:text-[#99F6E4]'
                }`}
              >
                {isInjectedActive ? (
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
                )}
                <div className="min-w-0 space-y-0.5">
                  <p className="text-[12.5px] font-medium">
                    {isInjectedActive
                      ? mode === 'inlet_piling'
                        ? 'Alert: Inlet piling shift detected (injected preview)'
                        : 'Alert: Panic burst shock detected (injected preview)'
                      : mode === 'clean'
                      ? 'Normal schooling (real baseline)'
                      : `Armed: waiting for injection window (${mode === 'inlet_piling' ? '18s' : '20s'} to 39s)`}
                  </p>
                  <p className="text-[11px] opacity-90">
                    {isInjectedActive
                      ? mode === 'inlet_piling'
                        ? 'Offline fault injection stress test (+0.45 crowding step). Peak benchmark z=10.66 at second 26.'
                        : 'Offline fault injection stress test (+180% flow spike). Peak benchmark z=8.20 at second 26.'
                      : `Real IsolationForest baseline: ${isoFalseAlarms}/${evalSeconds} normal false alarms (raw MAD z triggered ${madFalseAlarms}/${evalSeconds}).`}
                  </p>
                </div>
              </div>

              {/* 4 live telemetry readouts */}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-2.5">
                  <p className="text-[11px] text-[var(--ink-muted)]">Tracked Fish Count</p>
                  <p className="mt-0.5 text-[19px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {row ? formatNumber(row.visible_count_mean, 1) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {row ? `${formatNumber(row.active_tracks_mean, 0)} active tracks` : ''}
                  </p>
                </div>

                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-2.5">
                  <p className="text-[11px] text-[var(--ink-muted)]">School Speed</p>
                  <p className="mt-0.5 text-[19px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {displayFlow !== null ? `${formatNumber(displayFlow, 1)}` : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)]">px per frame</p>
                </div>

                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-2.5">
                  <p className="text-[11px] text-[var(--ink-muted)]">Vertical Position</p>
                  <p className="mt-0.5 text-[19px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {row ? formatPercent(row.surface_zone_share, 0) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {displayInlet !== null
                      ? `Inlet idx ${formatNumber(displayInlet, 2)}`
                      : 'Upper zone share'}
                  </p>
                </div>

                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-2.5">
                  <p className="text-[11px] text-[var(--ink-muted)]">IsolationForest</p>
                  <p
                    className={`mt-0.5 text-[19px] font-medium tabular-nums ${
                      isInjectedActive ? 'text-[#DC2626] dark:text-[#FCA5A5]' : 'text-[var(--ink-primary)]'
                    }`}
                  >
                    {displayIso !== null ? formatNumber(displayIso, 3) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {displayMadZ !== null ? `MAD max z ${formatNumber(displayMadZ, 2)}` : ''}
                  </p>
                </div>
              </div>
            </div>

            {/* 40s mini timeline bar showing current playback second */}
            <div className="space-y-1">
              <div className="flex items-center justify-between text-[10.5px] text-[var(--ink-muted)]">
                <span>40 s IsolationForest profile</span>
                <span className="tabular-nums">{`sec ${clampedSec}`}</span>
              </div>
              <div className="flex h-8 items-end gap-[2px] rounded-[6px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-1">
                {timeline.map((pt, idx) => {
                  const injected =
                    (mode === 'inlet_piling' && idx >= 18) ||
                    (mode === 'panic_burst' && idx >= 20);
                  const val = injected ? Math.max(pt.isoforest_score, 0.65) : pt.isoforest_score;
                  const hPct = Math.max(18, Math.min(100, ((val - 0.35) / 0.35) * 100));
                  const isCurrent = idx === clampedSec;
                  return (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => handleScrubSec(idx)}
                      aria-label={`Jump video to second ${idx}`}
                      className={`flex-1 rounded-[1px] transition-all ${
                        isCurrent
                          ? 'bg-[var(--ink-primary)]'
                          : injected
                          ? mode === 'inlet_piling'
                            ? 'bg-[#DC2626]'
                            : 'bg-[#D97706]'
                          : 'bg-[#0F766E]/60'
                      }`}
                      style={{ height: `${hPct}%` }}
                    />
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Video 2: UFFIA side by side feeding comparison */}
      <div className="grid grid-cols-1 gap-4 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-3.5 sm:p-4 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <div className="overflow-hidden rounded-[10px] border border-[var(--border-light)] bg-[#111113]">
            {!clip2Error ? (
              <video
                src={videoUrl('uffia_feeding_comparison.mp4')}
                controls
                playsInline
                muted
                loop
                preload="metadata"
                onError={() => setClip2Error(true)}
                className="block h-auto w-full object-contain"
              />
            ) : (
              <div className="flex aspect-[2/1] flex-col items-center justify-center gap-2 p-5 text-center text-[#D4D4D8]">
                <AlertTriangle className="h-6 w-6 text-[#FFAF01]" />
                <p className="text-[12.5px] font-medium text-white">
                  uffia_feeding_comparison.mp4 is not served in this preview.
                </p>
              </div>
            )}
          </div>
        </div>

        <div className="flex flex-col justify-center space-y-3 lg:col-span-5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            UFFIA overhead clips · same tank 7 min caveat
          </p>
          <h3 className="text-[15.5px] font-medium text-[var(--ink-primary)]">
            Strong feeding frenzy vs No feeding / cessation.
          </h3>
          <div className="grid grid-cols-2 gap-2.5">
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                91.7%
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                Clean 25 fps accuracy (79.2% at 5 fps)
              </p>
            </div>
            <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
              <p className="text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                0.9922
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                Cessation AUROC (TimestralOps 5M)
              </p>
            </div>
          </div>
          <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">
            Telecine duplicate frames audited and removed prior to 25 fps scoring. Honest caveat: clips come from the same tank over 7 min with no independent tank holdout.
          </p>
        </div>
      </div>
    </Card>
  );
}

const STAGE_ITEMS: Array<{
  id: BacktestStageId;
  label: string;
  shortLabel: string;
  subtitle: string;
}> = [
  {
    id: 'oxygen',
    label: '1. Oxygen Forecast Replay',
    shortLabel: '1. Oxygen',
    subtitle: 'Preore 20 min · 991 ticks · causal cone',
  },
  {
    id: 'mpc',
    label: '2. PID vs MPC Savings',
    shortLabel: '2. PID vs MPC',
    subtitle: 'EXP-017 · 3 control scenarios',
  },
  {
    id: 'video',
    label: '3. Real Fish Camera Alerts',
    shortLabel: '3. Fish Video',
    subtitle: 'BoostCompTrack + UFFIA · standalone',
  },
];

export function BacktestReplayView({
  forecast,
  forecastLoading,
  isPreoreForecast,
  onEnsurePreoreForecast,
  safetySupervisor,
  mpcBenchmark,
  track2Camera,
  videoUrl,
  initialStage = 'oxygen',
}: BacktestReplayViewProps) {
  const [stage, setStage] = useState<BacktestStageId>(initialStage);

  return (
    <div className="space-y-4">
      {/* Unified 3 stage showcase switcher (all 3 demos render in the exact same spot) */}
      <div
        role="tablist"
        aria-label="Live demo stages"
        className="grid grid-cols-3 gap-2 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-1.5"
      >
        {STAGE_ITEMS.map((item) => {
          const active = stage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setStage(item.id)}
              className={`flex flex-col items-start rounded-[9px] px-2.5 py-2 text-left transition-colors sm:px-3.5 sm:py-2.5 ${
                active
                  ? 'border border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-primary)] shadow-[0_1px_2px_rgba(15,23,42,0.06)]'
                  : 'border border-transparent text-[var(--ink-secondary)] hover:bg-[var(--bg-canvas)]/50 hover:text-[var(--ink-primary)]'
              }`}
            >
              <span className="flex w-full items-center gap-1.5 text-[12px] font-medium leading-tight sm:text-[13.5px]">
                <span
                  className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                    active ? 'bg-[#FA500F]' : 'bg-[var(--border-strong)]'
                  }`}
                />
                <span className="truncate sm:hidden">{item.shortLabel}</span>
                <span className="hidden truncate sm:inline">{item.label}</span>
              </span>
              <span className="mt-0.5 hidden truncate pl-3 text-[11px] text-[var(--ink-muted)] md:block">
                {item.subtitle}
              </span>
            </button>
          );
        })}
      </div>

      {stage === 'oxygen' ? (
        <OxygenBacktestPlayer
          forecast={forecast}
          forecastLoading={forecastLoading}
          isPreoreForecast={isPreoreForecast}
          onEnsurePreoreForecast={onEnsurePreoreForecast}
          safetySupervisor={safetySupervisor}
        />
      ) : null}

      {stage === 'mpc' ? <MpcComparisonSection mpcBenchmark={mpcBenchmark} /> : null}

      {stage === 'video' ? (
        <CameraVideoHudSection track2Camera={track2Camera} videoUrl={videoUrl} />
      ) : null}
    </div>
  );
}
