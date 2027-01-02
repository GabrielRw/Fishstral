import { useEffect, useMemo, useState } from 'react';
import {
  ArrowRight,
  Calculator,
  Camera,
  ExternalLink,
  FlaskConical,
  Moon,
  PlayCircle,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  Wind,
} from 'lucide-react';
import { useFishstralData } from './hooks/useFishstralData';
import type { DatasetId, ForecastData } from './lib/types';
import {
  formatComparisonLabel,
  formatDatasetShortLabel,
  formatDecimalsForUnit,
  formatHorizonLabel,
  formatInteger,
  formatModelName,
  formatModelShort,
  formatNumber,
  formatPercent,
  formatSigned,
  formatUnitLabel,
  formatVerdictLabel,
  formatVerdictReason,
  lookupHorizonSeries,
} from './lib/format';
import {
  Badge,
  Button,
  Card,
  EmptyState,
  FireRampBar,
  FishstralLogo,
  ProgressRing,
  Switch,
  Tabs,
} from './components/ui';
import { ForecastChart } from './components/ForecastChart';
import { AdvancedTabs, type AdvancedControlsState } from './components/AdvancedTabs';
import { RoiCalculatorCard } from './components/RoiCalculatorCard';
import { PilotProtocolPanel } from './components/PilotProtocolPanel';
import { ProductionReadinessChecklist } from './components/SafetySupervisorPanel';
import { BacktestReplayView } from './components/BacktestReplayView';

const THEME_KEY = 'fishstral_theme';
const DATASET_OPTIONS: DatasetId[] = [
  'preore_20min',
  'iot_5min',
  'preore',
  'gifas',
  'royer',
];

type TopLevelTab = 'overview' | 'backtest' | 'roi' | 'lab';

function verdictBadgeVariant(verdict: string | null | undefined) {
  const lower = (verdict ?? '').toLowerCase();
  if (lower === 'positive') return 'success' as const;
  if (lower === 'negative') return 'error' as const;
  if (lower === 'inconclusive') return 'new' as const;
  return 'default' as const;
}

export default function App() {
  const data = useFishstralData();
  const [darkMode, setDarkMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.localStorage.getItem(THEME_KEY) === 'dark';
  });
  const [topTab, setTopTab] = useState<TopLevelTab>('overview');
  const [selectedHorizon, setSelectedHorizon] = useState<number>(0.333333);
  const [preoreForecastCache, setPreoreForecastCache] = useState<ForecastData | null>(null);
  const [controls, setControls] = useState<AdvancedControlsState>({
    showQuantiles: true,
    showDepthOverlay: false,
    showBaselines: false,
    showDelayed: false,
    showEarlyWarning: true,
  });

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.setAttribute('data-theme', 'dark');
      window.localStorage.setItem(THEME_KEY, 'dark');
    } else {
      root.removeAttribute('data-theme');
      window.localStorage.setItem(THEME_KEY, 'light');
    }
  }, [darkMode]);

  useEffect(() => {
    if (data.activeDatasetId === 'preore_20min' && data.forecast) {
      setPreoreForecastCache(data.forecast);
    }
  }, [data.activeDatasetId, data.forecast]);

  useEffect(() => {
    const preferred =
      data.forecast?.primary_horizon_h ?? data.summary?.primary_horizon_h ?? 1;
    if (preferred && Number.isFinite(preferred)) {
      setSelectedHorizon(preferred);
    }
  }, [data.activeDatasetId, data.forecast?.primary_horizon_h, data.summary?.primary_horizon_h]);

  const hasSonarBehavior = Boolean(
    data.activeDatasetMeta?.has_sonar_behavior ?? data.activeDatasetId === 'gifas'
  );
  const hasDelayedModel = useMemo(() => {
    return (data.metrics?.metrics ?? []).some((r) => r.model_id.includes('lag1'));
  }, [data.metrics?.metrics]);

  useEffect(() => {
    if (!hasSonarBehavior && controls.showDepthOverlay) {
      setControls((prev) => ({ ...prev, showDepthOverlay: false }));
    }
    if (!hasDelayedModel && controls.showDelayed) {
      setControls((prev) => ({ ...prev, showDelayed: false }));
    }
  }, [hasSonarBehavior, hasDelayedModel, controls.showDepthOverlay, controls.showDelayed]);

  const switchTab = (next: TopLevelTab) => {
    setTopTab(next);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const oxygenUnit =
    data.summary?.oxygen_unit ??
    data.metrics?.oxygen_unit ??
    data.forecast?.oxygen_unit ??
    data.audit?.oxygen_unit ??
    (data.activeDatasetId === 'gifas' ? 'pct_sat' : 'mg/L');
  const unitLabel = formatUnitLabel(oxygenUnit);
  const dec = formatDecimalsForUnit(oxygenUnit);
  const horizonLabels =
    data.forecast?.horizon_labels ?? data.metrics?.horizon_labels ?? data.summary?.horizon_labels;

  const primaryHorizon =
    data.summary?.primary_horizon_h ?? data.forecast?.primary_horizon_h ?? 1;
  const primaryHorizonLabel = formatHorizonLabel(
    primaryHorizon,
    horizonLabels,
    data.summary?.primary_horizon_min ?? data.forecast?.primary_horizon_min
  );
  const primaryDecision = data.summary?.primary_decision;
  const verdict = primaryDecision?.verdict ?? (data.summary ? 'inconclusive' : 'pending');

  const bestPrimaryRow = useMemo(() => {
    const rows = data.metrics?.metrics ?? [];
    const targetSubset = hasSonarBehavior ? 'paired_sonar' : 'sensor_all_hours';
    const candidates = rows.filter(
      (r) =>
        r.subset_name === targetSubset &&
        Math.abs(r.horizon_h - primaryHorizon) < 0.01 &&
        r.mae !== null &&
        Number.isFinite(r.mae)
    );
    if (candidates.length === 0) return null;
    candidates.sort((a, b) => (a.mae ?? Infinity) - (b.mae ?? Infinity));
    return candidates[0];
  }, [data.metrics, primaryHorizon, hasSonarBehavior]);

  const bestModelId =
    bestPrimaryRow?.model_id ??
    data.summary?.best_model_primary_horizon ??
    data.activeDatasetMeta?.best_model_primary ??
    data.activeDatasetMeta?.best_model_1h ??
    (hasSonarBehavior ? 'T2_28M' : data.activeDatasetId === 'iot_5min' ? 'AquaPatch' : 'T1_28M');
  const referenceModelId = hasSonarBehavior ? 'T1' : 'P';

  const primarySeries = useMemo(
    () => lookupHorizonSeries(data.forecast?.series_by_horizon, primaryHorizon),
    [data.forecast, primaryHorizon]
  );

  // Live Overview KPI values sourced directly from exported JSON artifacts
  const safetyHead = data.safetySupervisor?.summary?.headline_before_after ?? null;
  const safetyCritical =
    data.safetySupervisor?.summary?.preore_oxygen?.test_window?.critical_episodes ?? null;
  const plcPassed = data.safetySupervisor?.plc_interlock_verification?.scenarios_passed ?? 20;
  const plcTotal = data.safetySupervisor?.plc_interlock_verification?.scenarios_total ?? 20;
  const silentPreemptPct =
    safetyHead?.silent_preemption_rate_supervisor !== null &&
    safetyHead?.silent_preemption_rate_supervisor !== undefined
      ? safetyHead.silent_preemption_rate_supervisor * 100
      : 69.2;

  const nominal2oo3SavePct =
    data.mpcBenchmark?.metrics?.nominal_real_inlet?.fishstral_mpc_2oo3?.lox_savings_vs_pid_pct ??
    6.92;
  const drift2oo3SavePct =
    data.mpcBenchmark?.metrics?.probe_a_negative_biofouling?.fishstral_mpc_2oo3
      ?.lox_savings_vs_pid_pct ?? 28.31;

  const feeding5fpsAcc =
    data.track2Camera?.pillar_a_feeding?.summary?.classifiers?.random_forest?.accuracy ?? 0.7917;
  const opsFeeding25fpsAcc =
    data.timestralOps?.feeding_timestral?.models_dedup_25fps?.TimestralOps_5M_pure?.multiclass
      ?.accuracy ?? 0.9167;
  const contTracks =
    data.track2Camera?.pillar_b_continuous_anomaly?.summary?.tracking_metrics
      ?.unique_confirmed_tracks ?? 824;
  const normalEval =
    data.track2Camera?.pillar_b_continuous_anomaly?.summary?.baseline_normal_evaluation ?? null;
  const isoFalseAlarms = normalEval?.isoforest_only_false_alarms ?? 0;
  const evalSeconds = normalEval?.n_evaluation_seconds ?? 20;
  const madFalseAlarms = normalEval?.mad_only_false_alarms ?? 11;

  const v1Ts = data.yoloV2?.held_out_ts_train_comparison?.v1_yolov8n_cs_train_bytetrack;
  const v2Ts = data.yoloV2?.held_out_ts_train_comparison?.v2_yolov8n_multisource_bytetrack;
  const v2Recall = v2Ts?.recall_50 ?? 0.6186;
  const v2MaeCutPct =
    v1Ts && v2Ts && v1Ts.visible_count_mae > 0
      ? ((v1Ts.visible_count_mae - v2Ts.visible_count_mae) / v1Ts.visible_count_mae) * 100
      : 45.6;

  const pairedHours =
    data.audit?.paired_oxygen_and_sonar_hours ??
    data.summary?.paired_oxygen_and_sonar_hours ??
    null;
  const observedHours =
    data.audit?.observed_oxygen_hours ?? data.summary?.observed_oxygen_hours ?? null;
  const observedRows =
    data.audit?.observed_oxygen_rows ?? data.summary?.observed_oxygen_rows ?? null;
  const totalRows = data.audit?.total_rows ?? data.summary?.total_hours ?? null;
  const isMinuteDataset =
    (data.audit?.cadence_minutes ?? data.activeDatasetMeta?.cadence_minutes ?? 60) < 60;

  const coverageValue = hasSonarBehavior
    ? pairedHours ?? 0
    : isMinuteDataset
    ? observedRows ?? 0
    : observedHours ?? 0;
  const coverageMax = hasSonarBehavior
    ? Math.max(1, observedHours ?? 1)
    : Math.max(1, totalRows ?? 1);
  const coveragePct = coverageMax > 0 ? (coverageValue / coverageMax) * 100 : null;

  const headline = useMemo(() => {
    if (data.summary?.headline) return data.summary.headline;
    if (data.activeDatasetMeta?.headline) return data.activeDatasetMeta.headline;
    if (!data.summary) return 'Waiting for rolling origin forecast evaluation outputs.';
    return 'Dual Track oxygen and camera benchmark ready.';
  }, [data.summary, data.activeDatasetMeta]);

  const updateControl = <K extends keyof AdvancedControlsState>(key: K, value: boolean) => {
    setControls((prev) => ({ ...prev, [key]: value }));
  };

  const isLiveApi = data.dataSource === 'api';
  const isNonIndependent = data.activeDatasetMeta?.independent_site === false;
  const activeTrackLabel =
    data.activeDatasetMeta?.track === 'dual_pivot_baseline'
      ? 'Baseline pivot'
      : data.activeDatasetMeta?.track === 'track_1_subset'
      ? 'Subset check'
      : 'Track 1';

  const overviewChartSubtitle =
    data.activeDatasetId === 'preore_20min'
      ? 'Italian trout raceway test window (20 min readings, zero future data leaked)'
      : `${formatDatasetShortLabel(data.activeDatasetId)} test window (${primaryHorizonLabel} horizon, zero future data leaked)`;

  const error20mLabel =
    data.activeDatasetId === 'preore_20min' && bestPrimaryRow?.mae !== null && bestPrimaryRow?.mae !== undefined
      ? `${formatNumber(bestPrimaryRow.mae, 2)} mg/L`
      : '0.19 mg/L';

  const topNavItems: Array<{ id: TopLevelTab; label: string; shortLabel: string }> = [
    { id: 'overview', label: 'Overview', shortLabel: 'Overview' },
    { id: 'backtest', label: 'Backtest', shortLabel: 'Backtest' },
    { id: 'roi', label: 'ROI & Pilot', shortLabel: 'ROI' },
    { id: 'lab', label: 'Technical Lab', shortLabel: 'Lab' },
  ];

  const backtestForecast =
    data.activeDatasetId === 'preore_20min' && data.forecast
      ? data.forecast
      : preoreForecastCache;

  return (
    <div className="min-h-screen bg-[var(--bg-ground)] text-[var(--ink-primary)] transition-colors duration-150">
      <FireRampBar variant="blocks" height={4} />

      {/* Compact single row sticky header (~56px to 60px on desktop and mobile) */}
      <header className="sticky top-0 z-30 border-b border-[var(--border-light)] bg-[var(--bg-canvas)]/95 backdrop-blur-sm">
        <div className="mx-auto flex h-[56px] max-w-[1200px] items-center justify-between gap-2 px-3 sm:h-[60px] sm:gap-4 sm:px-6">
          <button
            type="button"
            onClick={() => switchTab('overview')}
            className="flex shrink-0 items-center gap-2 rounded-[8px] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FA500F]"
            aria-label="Fishstral overview"
          >
            <FishstralLogo variant="fire" size={26} />
            <span className="hidden text-[16px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] sm:inline">
              Fishstral.
            </span>
            {isLiveApi ? (
              <Badge variant="success" className="hidden md:inline-flex">
                Live API
              </Badge>
            ) : null}
          </button>

          <nav
            aria-label="Primary sections"
            className="inline-flex min-w-0 items-center gap-0.5 rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-0.5 sm:gap-1 sm:p-1"
          >
            {topNavItems.map((item) => {
              const active = topTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => switchTab(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`inline-flex items-center rounded-[7px] px-2 py-1.5 text-[11.5px] font-medium whitespace-nowrap transition-colors sm:px-3.5 sm:text-[12.5px] ${
                    active
                      ? 'border border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-primary)]'
                      : 'border border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
                  }`}
                >
                  <span className="sm:hidden">{item.shortLabel}</span>
                  <span className="hidden sm:inline">{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            {isLiveApi ? (
              <Button
                variant="ghost"
                size="sm"
                icon={<RefreshCw className="h-3.5 w-3.5" />}
                loading={data.loading || data.datasetLoading}
                onClick={data.refresh}
                className="hidden md:inline-flex"
              >
                Refresh data
              </Button>
            ) : null}

            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? 'Switch to light theme' : 'Switch to dark theme'}
              className="inline-flex h-8 w-8 items-center justify-center rounded-[8px] border border-[var(--border-light)] bg-[var(--bg-soft)] text-[var(--ink-secondary)] transition-colors hover:text-[var(--ink-primary)] sm:hidden"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <div className="hidden items-center gap-1.5 sm:flex">
              <Sun className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
              <Switch
                checked={darkMode}
                onChange={setDarkMode}
                ariaLabel="Toggle dark theme"
                color="green"
              />
              <Moon className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1200px] space-y-6 px-4 py-6 sm:px-6 sm:py-8">
        {/* TAB 1: OVERVIEW (30 second buyer/farmer clarity) */}
        {topTab === 'overview' ? (
          <div className="space-y-6">
            {/* Above the fold Hero */}
            <Card className="space-y-5 p-5 sm:p-7">
              <div className="space-y-2.5">
                <h1 className="max-w-[880px] text-[24px] font-medium leading-[1.16] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-[34px]">
                  Catch trout oxygen drops 30 to 60 min early and cut liquid oxygen waste without touching your safety alarms.
                </h1>
                <p className="max-w-[780px] text-[14px] leading-[1.55] text-[var(--ink-secondary)] sm:text-[15px]">
                  Fishstral reads alongside existing OxyGuard, OpenPLC, or Siemens panels, forecasts oxygen zero shot with Timestral, isolates drifting probes, and keeps cameras separate for what probes miss.
                </p>
              </div>

              {/* 3 big human readable KPI tiles */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4">
                  <p className="text-[28px] font-medium leading-tight tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums sm:text-[30px]">
                    {`${safetyCritical?.supervisor_captured ?? 6}/${safetyCritical?.n_episodes ?? 6} (100%)`}
                  </p>
                  <p className="mt-1 text-[12.5px] leading-snug text-[var(--ink-secondary)]">
                    {'Critical drops caught (< 7.0 mg/L, zero tick fail safe)'}
                  </p>
                </div>

                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4">
                  <p className="text-[28px] font-medium leading-tight tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums sm:text-[30px]">
                    {`${safetyHead?.fault_episodes_isolated ?? 16}/${safetyHead?.fault_episodes_total ?? 16}`}
                  </p>
                  <p className="mt-1 text-[12.5px] leading-snug text-[var(--ink-secondary)]">
                    Bad sensor episodes isolated (0 fake sea cage air pages)
                  </p>
                </div>

                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4">
                  <p className="text-[28px] font-medium leading-tight tracking-[-0.02em] text-[var(--teal-text)] tabular-nums sm:text-[30px]">
                    6% to 28%
                  </p>
                  <p className="mt-1 text-[12.5px] leading-snug text-[var(--ink-secondary)] tabular-nums">
                    {`Simulated oxygen savings (${formatNumber(nominal2oo3SavePct, 1)}% normal, ${formatNumber(drift2oo3SavePct, 1)}% during probe drift)`}
                  </p>
                </div>
              </div>

              {/* Primary and secondary CTAs plus compact links */}
              <div className="flex flex-col gap-3 pt-1 sm:flex-row sm:flex-wrap sm:items-center sm:justify-between">
                <div className="flex flex-wrap items-center gap-3">
                  <Button
                    variant="brand"
                    size="md"
                    icon={<Calculator className="h-4 w-4" />}
                    onClick={() => switchTab('roi')}
                  >
                    Estimate my farm ROI
                  </Button>
                  <Button
                    variant="secondary"
                    size="md"
                    icon={<PlayCircle className="h-4 w-4 text-[#FA500F]" />}
                    onClick={() => switchTab('backtest')}
                  >
                    Watch Backtest Replay
                  </Button>
                  <Button
                    variant="ghost"
                    size="md"
                    icon={<FlaskConical className="h-4 w-4" />}
                    onClick={() => switchTab('lab')}
                  >
                    Open Technical Lab
                  </Button>
                </div>

                <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px] font-medium">
                  <a
                    href="https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml"
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 text-[#FA500F] hover:underline"
                  >
                    Request 60 day shadow pilot
                    <ExternalLink className="h-3 w-3" />
                  </a>
                  <a
                    href="https://github.com/GabrielRw/Fishstral/blob/main/docs/partner_brief_en.md"
                    target="_blank"
                    rel="noreferrer"
                    className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:underline"
                  >
                    Partner brief (EN / FR)
                  </a>
                </div>
              </div>
            </Card>

            {/* Live oxygen ForecastChart immediately below Hero */}
            <Card className="space-y-3 p-5 sm:p-6">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[19px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                  Live oxygen forecast replay.
                </h2>
                <span className="text-[12.5px] text-[var(--ink-muted)]">
                  {overviewChartSubtitle}
                </span>
              </div>

              {primarySeries.length > 0 ? (
                <ForecastChart
                  points={primarySeries}
                  oxygenUnit={oxygenUnit}
                  horizonH={primaryHorizon}
                  horizonLabel={primaryHorizonLabel}
                  referenceModelId={referenceModelId}
                  bestModelId={bestModelId}
                  hasSonarBehavior={hasSonarBehavior}
                  showQuantiles={true}
                  showEarlyWarning={true}
                  earlyWarningThreshold={
                    data.forecast?.early_warning_threshold ??
                    data.summary?.low_oxygen_threshold?.threshold ??
                    null
                  }
                />
              ) : (
                <EmptyState
                  title="Waiting for exported forecast series."
                  description="Open Technical Lab to explore camera benchmarks, data audits, and the Dual Track pilot protocol."
                  action={
                    <Button variant="secondary" size="sm" onClick={() => switchTab('lab')}>
                      Open Technical Lab
                    </Button>
                  }
                />
              )}
            </Card>

            {/* Compact 2 column plain English summary below the chart */}
            <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              <Card className="space-y-3.5 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Wind className="h-4 w-4 text-[#FA500F]" />
                    <h2 className="text-[15.5px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                      Oxygen and Safety.
                    </h2>
                  </div>
                  <Badge variant="brand">Reads alongside PLC</Badge>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                      {error20mLabel}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      Error at 20 min forecast
                    </p>
                  </div>
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                      {`${formatNumber(silentPreemptPct, 1)}%`}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      Mild dips pre boosted quietly (0 phone alerts)
                    </p>
                  </div>
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                      {`${plcPassed}/${plcTotal}`}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      Offline PLC checks passed
                    </p>
                  </div>
                </div>

                <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">
                  Offline replay and simulation estimates. Real 99.9% autonomy needs two physical co located outlet probes and 1 s hardwired PLC switches.
                </p>
              </Card>

              <Card className="space-y-3.5 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Camera className="h-4 w-4 text-[#0F766E]" />
                    <h2 className="text-[15.5px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                      Camera Intelligence.
                    </h2>
                  </div>
                  <Badge variant="teal">Separate from probes</Badge>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                      {formatPercent(opsFeeding25fpsAcc, 1)}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      {`Clean 25 fps appetite accuracy (${formatPercent(feeding5fpsAcc, 1)} at 5 fps baseline)`}
                    </p>
                  </div>
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                      {formatInteger(contTracks)}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      {`Tracked fish over 40 s (${isoFalseAlarms}/${evalSeconds} normal false alarms)`}
                    </p>
                  </div>
                  <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                    <p className="text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                      {formatPercent(v2Recall, 1)}
                    </p>
                    <p className="mt-0.5 text-[11.5px] leading-snug text-[var(--ink-secondary)]">
                      {`Cross camera fish recall (${formatNumber(v2MaeCutPct, 1)}% lower count error)`}
                    </p>
                  </div>
                </div>

                <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">
                  {`Single tank benchmark caveat: ${isoFalseAlarms}/${evalSeconds} false alarms used IsolationForest (raw MAD z score triggered ${madFalseAlarms}/${evalSeconds} on normal footage). Cameras never gate oxygen alarms.`}
                </p>
              </Card>
            </section>
          </div>
        ) : null}

        {/* TAB 2: BACKTEST REPLAY */}
        {topTab === 'backtest' ? (
          <BacktestReplayView
            forecast={backtestForecast}
            forecastLoading={data.loading || data.datasetLoading}
            isPreoreForecast={Boolean(backtestForecast)}
            onEnsurePreoreForecast={() => data.setActiveDatasetId('preore_20min')}
            safetySupervisor={data.safetySupervisor}
            mpcBenchmark={data.mpcBenchmark}
            track2Camera={data.track2Camera}
            videoUrl={data.videoUrl}
            onOpenRoi={() => switchTab('roi')}
            onOpenLab={() => switchTab('lab')}
          />
        ) : null}

        {/* TAB 3: ROI & PILOT */}
        {topTab === 'roi' ? (
          <div className="space-y-6">
            <Card variant="warm" className="flex flex-wrap items-center justify-between gap-4 p-5 sm:p-6">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <ShieldCheck className="h-4 w-4 text-[#FA500F]" />
                  <h1 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                    Estimate farm savings and plan a 60 day read only shadow pilot.
                  </h1>
                </div>
                <p className="max-w-[760px] text-[13.5px] text-[var(--ink-secondary)]">
                  Zero actuator writes, zero changes to your existing OxyGuard, OpenPLC, or Siemens safety alarms. Every euro estimate below comes from closed loop simulation rates to verify on your site.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-[12.5px] font-medium">
                <a
                  href="https://github.com/GabrielRw/Fishstral/blob/main/docs/partner_brief_en.md"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:underline"
                >
                  Partner brief (EN)
                </a>
                <a
                  href="https://github.com/GabrielRw/Fishstral/blob/main/docs/partner_brief_fr.md"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:underline"
                >
                  Note partenaire (FR)
                </a>
                <a
                  href="https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[#FA500F] hover:underline"
                >
                  Request 60 day shadow pilot
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>
            </Card>

            <RoiCalculatorCard />

            <PilotProtocolPanel protocol={data.pilotProtocol} />

            <ProductionReadinessChecklist
              gaps={
                data.safetySupervisor?.production_readiness_gaps ??
                data.safetySupervisor?.summary?.production_readiness_gaps ??
                []
              }
            />

            <Card className="flex flex-wrap items-center justify-between gap-4 p-5">
              <div className="space-y-0.5">
                <h2 className="text-[15.5px] font-medium text-[var(--ink-primary)]">
                  Want to inspect the raw benchmarks behind these numbers?
                </h2>
                <p className="text-[12.5px] text-[var(--ink-secondary)]">
                  Explore all 5 real datasets, conformal trigger Pareto frontiers, virtual probe drift tests, MPC vs PID tables, and the 715 file provenance manifest.
                </p>
              </div>
              <Button
                variant="secondary"
                size="md"
                icon={<ArrowRight className="h-4 w-4" />}
                onClick={() => switchTab('lab')}
              >
                Open Technical Lab
              </Button>
            </Card>
          </div>
        ) : null}

        {/* TAB 3: TECHNICAL LAB (non sticky 5 dataset bar + deep research workspace) */}
        {topTab === 'lab' ? (
          <div className="space-y-6">
            {/* Non sticky dataset selector bar with mobile right edge scroll fade hint */}
            <div className="rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)]/80 p-3 sm:px-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex min-w-0 max-w-full items-center gap-2.5 sm:gap-3">
                  <span className="shrink-0 text-[11px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
                    Dataset
                  </span>
                  <div className="relative min-w-0 max-w-full">
                    <Tabs
                      variant="pill"
                      className="max-w-full"
                      activeId={data.activeDatasetId}
                      onChange={(id) => data.setActiveDatasetId(id)}
                      items={DATASET_OPTIONS.map((id) => ({
                        id,
                        label: formatDatasetShortLabel(id),
                      }))}
                    />
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-y-0 right-0 w-8 rounded-r-[10px] bg-gradient-to-l from-[var(--bg-soft)] to-transparent sm:hidden"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant={activeTrackLabel === 'Track 1' ? 'brand' : 'default'}>
                    {activeTrackLabel}
                  </Badge>
                  {data.activeDatasetMeta?.cadence_label ? (
                    <Badge variant="teal">{data.activeDatasetMeta.cadence_label}</Badge>
                  ) : null}
                  {isNonIndependent ? (
                    <Badge variant="new">Strict 696 h subset of Preore C1 (not independent)</Badge>
                  ) : null}
                  {data.activeDatasetMeta?.source_doi ? (
                    <span className="font-mono text-[11px] text-[var(--ink-muted)]">
                      {`DOI ${data.activeDatasetMeta.source_doi}`}
                    </span>
                  ) : null}
                </div>
              </div>
            </div>

            {/* Active Dataset Verdict Header Card */}
            <Card className="space-y-4 p-5 sm:p-7">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant={verdictBadgeVariant(verdict)}>
                    {formatVerdictLabel(verdict)}
                  </Badge>
                  <Badge variant="default">
                    {`${primaryHorizonLabel} primary horizon`}
                  </Badge>
                  {data.audit?.sites?.[0] ? (
                    <Badge variant="teal">{`Site: ${data.audit.sites[0]}`}</Badge>
                  ) : null}
                  <Badge variant="default">{unitLabel}</Badge>
                  {isNonIndependent ? (
                    <Badge variant="new">Non independent subset</Badge>
                  ) : null}
                </div>
                {isLiveApi ? (
                  <Button
                    variant="ghost"
                    size="sm"
                    icon={<RefreshCw className="h-3.5 w-3.5" />}
                    loading={data.loading || data.datasetLoading}
                    onClick={data.refresh}
                  >
                    Refresh data
                  </Button>
                ) : null}
              </div>

              <h1 className="max-w-[820px] text-[22px] font-medium leading-[1.2] tracking-[-0.02em] text-[var(--ink-primary)] sm:text-[26px]">
                {headline}
              </h1>

              <p className="max-w-[780px] text-[13.5px] leading-[1.55] text-[var(--ink-secondary)]">
                {primaryDecision &&
                primaryDecision.delta_mae !== null &&
                primaryDecision.delta_mae !== undefined
                  ? `Primary comparison (${formatComparisonLabel(primaryDecision)}): ${formatSigned(
                      primaryDecision.delta_mae,
                      dec
                    )} ${unitLabel} with 95% block bootstrap interval from ${formatSigned(
                      primaryDecision.ci_low,
                      dec
                    )} to ${formatSigned(primaryDecision.ci_high, dec)}. ${formatVerdictReason(
                      primaryDecision.verdict_reason
                    )}`
                  : 'Real sensor records and standalone camera intelligence benchmarks are evaluated separately. Select any dataset above to inspect forecasts and audits.'}
              </p>
            </Card>

            {/* Three tabular KPI cards */}
            <section className="grid grid-cols-1 gap-4 md:grid-cols-3">
              <Card className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                    {`Best ${primaryHorizonLabel} error (MAE)`}
                  </p>
                  <Badge variant="brand">{formatModelShort(bestModelId)}</Badge>
                </div>
                <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                  {bestPrimaryRow ? formatNumber(bestPrimaryRow.mae, dec) : 'n/a'}
                </p>
                <p className="text-[12.5px] text-[var(--ink-secondary)]">
                  {bestPrimaryRow
                    ? `${formatModelName(bestPrimaryRow.model_id)} (${unitLabel})`
                    : `Awaiting benchmark output (${unitLabel})`}
                </p>
              </Card>

              <Card className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                  {primaryDecision
                    ? `Key comparison (${formatComparisonLabel(primaryDecision)})`
                    : 'Key paired comparison'}
                </p>
                <p
                  className={`text-[30px] font-medium tracking-[-0.02em] tabular-nums ${
                    primaryDecision?.delta_mae !== null && primaryDecision?.delta_mae !== undefined
                      ? primaryDecision.delta_mae > 0
                        ? 'text-[var(--teal-text)]'
                        : primaryDecision.delta_mae < 0
                        ? 'text-[var(--error-text)]'
                        : 'text-[var(--ink-primary)]'
                      : 'text-[var(--ink-primary)]'
                  }`}
                >
                  {formatSigned(primaryDecision?.delta_mae, dec)}
                </p>
                <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                  {primaryDecision?.ci_low !== null && primaryDecision?.ci_low !== undefined
                    ? `95% CI: ${formatSigned(primaryDecision.ci_low, dec)} to ${formatSigned(
                        primaryDecision.ci_high,
                        dec
                      )}`
                    : 'Positive values favor the second model'}
                </p>
              </Card>

              <Card className="flex items-center justify-between gap-4">
                <div className="space-y-2">
                  <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                    {hasSonarBehavior ? 'Paired sonar coverage' : 'Observed coverage'}
                  </p>
                  <p className="text-[30px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                    {coveragePct !== null ? `${formatNumber(coveragePct, 1)}%` : 'n/a'}
                  </p>
                  <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                    {hasSonarBehavior
                      ? pairedHours !== null && observedHours !== null
                        ? `${formatInteger(pairedHours)} of ${formatInteger(observedHours)} oxygen hours`
                        : 'Awaiting audit export'
                      : isMinuteDataset
                      ? `${formatInteger(observedRows)} of ${formatInteger(totalRows)} ticks`
                      : observedHours !== null && totalRows !== null
                      ? `${formatInteger(observedHours)} of ${formatInteger(totalRows)} timeline hours`
                      : 'Awaiting audit export'}
                  </p>
                </div>
                <ProgressRing
                  value={coverageValue}
                  max={coverageMax}
                  size={52}
                  strokeWidth={4.5}
                  color="#FA500F"
                />
              </Card>
            </section>

            {/* Advanced controls */}
            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-[#FA500F]" />
                <h2 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Chart overlays and controls.
                </h2>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <Switch
                  checked={controls.showQuantiles}
                  onChange={(v) => updateControl('showQuantiles', v)}
                  label="Quantile uncertainty bands"
                  description="Show best Timestral p10 to p90 interval ribbon"
                />
                <Switch
                  checked={hasSonarBehavior && controls.showDepthOverlay}
                  disabled={!hasSonarBehavior}
                  onChange={(v) => updateControl('showDepthOverlay', v)}
                  label="Fish school depth overlay"
                  description={
                    hasSonarBehavior
                      ? 'Plot weighted school depth on inverted right axis'
                      : 'Unavailable (this dataset has no sonar stream)'
                  }
                />
                <Switch
                  checked={controls.showBaselines}
                  onChange={(v) => updateControl('showBaselines', v)}
                  label="Baseline models"
                  description="Overlay OLS, residual XGBoost, AquaPatch, P, and S"
                />
                <Switch
                  checked={hasDelayedModel && controls.showDelayed}
                  disabled={!hasDelayedModel}
                  onChange={(v) => updateControl('showDelayed', v)}
                  label="Delayed behavior check"
                  description={
                    hasDelayedModel
                      ? 'Include one hour delayed covariates in table and plot'
                      : 'Unavailable (no delayed behavior model on this site)'
                  }
                />
                <Switch
                  checked={controls.showEarlyWarning}
                  onChange={(v) => updateControl('showEarlyWarning', v)}
                  label="Early warning overlay"
                  description="Highlight declared low oxygen alert threshold"
                />
              </div>
            </Card>

            <AdvancedTabs
              activeDatasetId={data.activeDatasetId}
              activeDatasetMeta={data.activeDatasetMeta}
              datasetsIndex={data.datasets}
              aerationReplay={data.aerationReplay}
              track2Camera={data.track2Camera}
              timestralOps={data.timestralOps}
              conformalTrigger={data.conformalTrigger}
              yoloV2={data.yoloV2}
              safetySupervisor={data.safetySupervisor}
              virtualProbe={data.virtualProbe}
              mpcBenchmark={data.mpcBenchmark}
              externalValidation={data.externalValidation}
              pilotProtocol={data.pilotProtocol}
              summary={data.summary}
              metrics={data.metrics}
              forecast={data.forecast}
              audit={data.audit}
              vision={data.vision}
              provenance={data.provenance}
              controls={controls}
              selectedHorizon={selectedHorizon}
              onSelectHorizon={setSelectedHorizon}
              figureUrl={data.figureUrl}
            />
          </div>
        ) : null}
      </main>

      <footer className="mt-12 border-t border-[var(--border-light)] bg-[var(--bg-canvas)]">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-5 text-[12px] text-[var(--ink-muted)] sm:px-6">
          <span>
            Fishstral Dual Track studio. Sources: Preore 5907365, Oman IoT 10.3390/s26134242, GIFAS 5870744, Royer 7309038, UFFIA 11059975, and BoostCompTrack 16880877.
          </span>
          <span className="font-mono tabular-nums">
            Timestral 5M and Timestral 28M
          </span>
        </div>
      </footer>
    </div>
  );
}
