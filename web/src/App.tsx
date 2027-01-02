import { useEffect, useMemo, useState } from 'react';
import { ArrowRight, Camera, Moon, RefreshCw, SlidersHorizontal, Sun, Wind } from 'lucide-react';
import { useFishstralData } from './hooks/useFishstralData';
import type { DatasetId } from './lib/types';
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

const THEME_KEY = 'fishstral_theme';
const DATASET_OPTIONS: DatasetId[] = [
  'preore_20min',
  'iot_5min',
  'preore',
  'gifas',
  'royer',
];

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
  const [advancedMode, setAdvancedMode] = useState(false);
  const [selectedHorizon, setSelectedHorizon] = useState<number>(0.333333);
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

  // Live Track 1 replay summary values (from aeration_replay.json and conformal_trigger.json)
  const p10Replay = data.aerationReplay?.thresholds?.dev_val_p10?.policies;
  const replayMedianRate = p10Replay?.T1_28M_median?.preemption_rate ?? null;
  const replayQ10Rate = p10Replay?.T1_28M_q10?.preemption_rate ?? null;
  const cqrSweet15 =
    data.conformalTrigger?.pareto?.thresholds?.dev_val_p10?.conformal_families?.T1_28M_CQR
      ?.val_budget_points?.['1.5'] ?? null;
  const cqrSweet15Rate = cqrSweet15?.test_preemption_rate ?? null;
  const cqrSweet15Fa = cqrSweet15?.test_false_alerts_per_day ?? null;

  // Live Track 2 summary values (from track2_camera.json, vision.json, and yolo_v2.json)
  const feedingSummary = data.track2Camera?.pillar_a_feeding?.summary;
  const feedingRfAcc = feedingSummary?.classifiers?.random_forest?.accuracy ?? null;
  const feedingCessAuroc =
    feedingSummary?.binary_tasks?.feeding_vs_cessation?.random_forest?.cessation_positive?.auroc ??
    null;
  const feedingRealtime = feedingSummary?.latency?.realtime_factor_vs_1s_window ?? null;

  const continuousTracking = data.track2Camera?.pillar_b_continuous_anomaly?.summary?.tracking_metrics;
  const contTracks = continuousTracking?.unique_confirmed_tracks ?? null;
  const contMaxDur = continuousTracking?.max_track_duration_s ?? null;

  const v1Ts = data.yoloV2?.held_out_ts_train_comparison?.v1_yolov8n_cs_train_bytetrack;
  const v2Ts = data.yoloV2?.held_out_ts_train_comparison?.v2_yolov8n_multisource_bytetrack;
  const v2Recall = v2Ts?.recall_50 ?? null;
  const v2MaeCutPct =
    v1Ts && v2Ts && v1Ts.visible_count_mae > 0
      ? ((v1Ts.visible_count_mae - v2Ts.visible_count_mae) / v1Ts.visible_count_mae) * 100
      : null;

  // Live safety supervisor summary values (from safety_supervisor.json)
  const safetyHead = data.safetySupervisor?.summary?.headline_before_after ?? null;
  const safetyCritical =
    data.safetySupervisor?.summary?.preore_oxygen?.test_window?.critical_episodes ?? null;

  // Live Timestral Ops summary values (from timestral_ops.json)
  const opsImputationMetrics = data.timestralOps?.imputation?.metrics ?? [];
  const opsImputationWins = useMemo(() => {
    const groups = new Map<string, typeof opsImputationMetrics>();
    for (const m of opsImputationMetrics) {
      const k = `${m.site_id}|${m.gap_len_steps}`;
      const list = groups.get(k) ?? [];
      list.push(m);
      groups.set(k, list);
    }
    let wins = 0;
    for (const list of groups.values()) {
      const best = list.reduce((a, b) => (b.mae < a.mae ? b : a));
      if (best.method === 'timestral_ops_5m_bidir' || best.method === 'timestral_ops_28m_bidir') {
        wins += 1;
      }
    }
    return { wins, total: groups.size };
  }, [opsImputationMetrics]);

  const opsFeedingPure =
    data.timestralOps?.feeding_timestral?.models_dedup_25fps?.TimestralOps_5M_pure;
  const opsFeedingAcc = opsFeedingPure?.multiclass?.accuracy ?? null;
  const opsFeedingCessAuroc =
    opsFeedingPure?.binary_tasks?.feeding_vs_cessation?.cessation_positive?.auroc ?? null;

  const opsEventP10 = data.timestralOps?.event_classifier?.thresholds?.dev_val_p10?.models;
  const opsEventPureAuroc = opsEventP10?.TimestralOps_5M_pure?.pre_onset_auroc ?? null;
  const opsEventRegAuroc = opsEventP10?.T1_28M_regression?.pre_onset_auroc ?? null;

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

  const statusBadge =
    data.dataSource === 'api'
      ? { variant: 'success' as const, label: 'Live API' }
      : data.dataSource === 'static'
      ? { variant: 'teal' as const, label: 'Static export' }
      : { variant: 'default' as const, label: 'Awaiting data' };

  const updateControl = <K extends keyof AdvancedControlsState>(key: K, value: boolean) => {
    setControls((prev) => ({ ...prev, [key]: value }));
  };

  const isNonIndependent = data.activeDatasetMeta?.independent_site === false;
  const activeTrackLabel =
    data.activeDatasetMeta?.track === 'dual_pivot_baseline'
      ? 'Baseline pivot'
      : data.activeDatasetMeta?.track === 'track_1_subset'
      ? 'Subset check'
      : 'Track 1';

  return (
    <div className="min-h-screen bg-[var(--bg-ground)] text-[var(--ink-primary)] transition-colors duration-150">
      <FireRampBar variant="blocks" height={4} />

      <header className="sticky top-0 z-30 border-b border-[var(--border-light)] bg-[var(--bg-canvas)]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <FishstralLogo variant="fire" size={30} />
            <div className="flex items-baseline gap-2.5">
              <span className="text-[17px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                Fishstral.
              </span>
              <span className="hidden text-[12.5px] text-[var(--ink-muted)] sm:inline">
                Dual Track aquaculture studio
              </span>
            </div>
            <Badge variant={statusBadge.variant}>{statusBadge.label}</Badge>
          </div>

          <div className="flex items-center gap-5">
            <div className="flex items-center gap-2">
              <span className="text-[12.5px] font-medium text-[var(--ink-secondary)]">
                {advancedMode ? 'Advanced mode' : 'Simple mode'}
              </span>
              <Switch
                checked={advancedMode}
                onChange={setAdvancedMode}
                ariaLabel="Toggle advanced mode"
                color="brand"
              />
            </div>

            <div className="h-4 w-px bg-[var(--border-light)]" aria-hidden="true" />

            <div className="flex items-center gap-1.5">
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

        {/* Persistent 5 dataset selector bar (Simple and Advanced mode) */}
        <div className="border-t border-[var(--border-subtle)] bg-[var(--bg-soft)]/60">
          <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-2 sm:px-6">
            <div className="flex flex-wrap items-center gap-3">
              <span className="text-[11.5px] font-medium uppercase tracking-[0.04em] text-[var(--ink-muted)]">
                Dataset
              </span>
              <div className="overflow-x-auto">
                <Tabs
                  variant="pill"
                  activeId={data.activeDatasetId}
                  onChange={(id) => data.setActiveDatasetId(id)}
                  items={DATASET_OPTIONS.map((id) => ({
                    id,
                    label: formatDatasetShortLabel(id),
                  }))}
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
      </header>

      <main className="mx-auto max-w-[1200px] space-y-6 px-4 py-8 sm:px-6">
        {/* Dual Track Summary Strip (Simple Mode executive overview) */}
        {!advancedMode ? (
          <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <Card className="space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Wind className="h-4 w-4 text-[#FA500F]" />
                  <h2 className="text-[15px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                    Track 1: Oxygen control (sensor first).
                  </h2>
                </div>
                <Badge variant="brand">{formatDatasetShortLabel(data.activeDatasetId)}</Badge>
              </div>
              <p className="text-[13px] leading-relaxed text-[var(--ink-secondary)]">
                {headline}
              </p>
              <div className="grid grid-cols-2 gap-3 pt-1">
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                  <p className="text-[11px] font-medium text-[var(--ink-muted)]">
                    {`Best MAE (${primaryHorizonLabel})`}
                  </p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {bestPrimaryRow
                      ? `${formatNumber(bestPrimaryRow.mae, dec)} ${oxygenUnit === 'mg/L' ? 'mg/L' : 'pct'}`
                      : 'n/a'}
                  </p>
                  <p className="text-[11px] text-[var(--ink-secondary)]">
                    {formatModelShort(bestModelId)}
                  </p>
                </div>
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                  <p className="text-[11px] font-medium text-[var(--ink-muted)]">
                    Conformal trigger (p10)
                  </p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                    {cqrSweet15Rate !== null
                      ? formatPercent(cqrSweet15Rate, 1)
                      : replayQ10Rate !== null
                      ? formatPercent(replayQ10Rate, 1)
                      : 'n/a'}
                  </p>
                  <p className="text-[11px] text-[var(--ink-secondary)] tabular-nums">
                    {cqrSweet15Fa !== null
                      ? `${formatNumber(cqrSweet15Fa, 2)} FA/day (${replayMedianRate !== null ? formatPercent(replayMedianRate, 1) : 'n/a'} median)`
                      : `q10 preemption (${replayMedianRate !== null ? formatPercent(replayMedianRate, 1) : 'n/a'} median)`}
                  </p>
                </div>
              </div>
            </Card>

            <Card className="space-y-3 p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Camera className="h-4 w-4 text-[#0F766E]" />
                  <h2 className="text-[15px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                    Track 2: Camera intelligence (what probes miss).
                  </h2>
                </div>
                <Badge variant="teal">Standalone video</Badge>
              </div>
              <p className="text-[13px] leading-relaxed text-[var(--ink-secondary)]">
                Overhead feeding cessation, continuous occlusion robust school tracking, and cross camera detector gains run strictly separate from water quality probes.
              </p>
              <div className="grid grid-cols-3 gap-2.5 pt-1">
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                  <p className="text-[11px] font-medium text-[var(--ink-muted)]">UFFIA feeding</p>
                  <p className="mt-1 text-[18px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {feedingRfAcc !== null ? formatPercent(feedingRfAcc, 1) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {`${formatNumber(feedingCessAuroc, 3)} AUROC, ${formatNumber(feedingRealtime, 1)}x CPU`}
                  </p>
                </div>
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                  <p className="text-[11px] font-medium text-[var(--ink-muted)]">40 s tracking</p>
                  <p className="mt-1 text-[18px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {contTracks !== null ? formatInteger(contTracks) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {`Tracks, ${formatNumber(contMaxDur, 1)} s max`}
                  </p>
                </div>
                <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                  <p className="text-[11px] font-medium text-[var(--ink-muted)]">YOLOv8n v2 recall</p>
                  <p className="mt-1 text-[18px] font-medium text-[var(--teal-text)] tabular-nums">
                    {v2Recall !== null ? formatPercent(v2Recall, 1) : 'n/a'}
                  </p>
                  <p className="text-[10.5px] text-[var(--ink-secondary)] tabular-nums">
                    {v2MaeCutPct !== null
                      ? `${formatSigned(-v2MaeCutPct, 1)}% MAE vs v1`
                      : 'cross camera TS train'}
                  </p>
                </div>
              </div>
            </Card>
          </section>
        ) : null}

        {/* Compact Timestral Ops live outcome strip (Simple Mode) */}
        {!advancedMode && data.timestralOps ? (
          <Card className="p-4 sm:p-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-[13px] font-medium text-[var(--ink-primary)]">
                  Timestral Ops benchmarks.
                </span>
                <Badge variant="default">
                  {`v${data.timestralOps.package?.version ?? '0.2.1'}`}
                </Badge>
              </div>
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-[12.5px] tabular-nums">
                <div className="flex items-center gap-2">
                  <Badge variant="success">
                    {opsImputationWins.total > 0
                      ? `Imputation: wins ${opsImputationWins.wins}/${opsImputationWins.total} offline`
                      : 'Imputation: offline'}
                  </Badge>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="teal">
                    {opsFeedingAcc !== null
                      ? `Feeding 25 fps: ${formatPercent(opsFeedingAcc, 1)} acc (${formatNumber(opsFeedingCessAuroc, 3)} AUROC)`
                      : 'Feeding 25 fps: pending'}
                  </Badge>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="error">
                    {opsEventPureAuroc !== null && opsEventRegAuroc !== null
                      ? `Event clf: trails T1 28M regression (${formatNumber(opsEventPureAuroc, 3)} vs ${formatNumber(opsEventRegAuroc, 3)})`
                      : 'Event clf: trails T1 28M regression'}
                  </Badge>
                </div>
              </div>
            </div>
          </Card>
        ) : null}

        {/* Compact safety supervisor honest status line (Simple Mode) */}
        {!advancedMode && safetyHead ? (
          <Card className="p-4 sm:p-5">
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-[13px] font-medium text-[var(--ink-primary)]">
                    3 layer safety supervisor.
                  </span>
                  <Badge variant="default">Offline replay</Badge>
                  {data.safetySupervisor?.plc_interlock_verification?.is_offline_hardware_emulation ? (
                    <Badge variant="teal">PLC interlock emulated</Badge>
                  ) : null}
                </div>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12.5px] tabular-nums">
                  <Badge variant="success">
                    {`Faults isolated ${safetyHead.fault_episodes_isolated ?? 0}/${safetyHead.fault_episodes_total ?? 0}`}
                  </Badge>
                  <Badge variant="success">
                    {`Critical capture ${safetyCritical?.supervisor_captured ?? 0}/${safetyCritical?.n_episodes ?? 0} (0 tick bypass)`}
                  </Badge>
                  <Badge variant="success">
                    {`Pages per day ${formatNumber(safetyHead.human_pages_per_day_test_supervisor, 2)} vs ${formatNumber(safetyHead.human_pages_per_day_test_naive_8_5, 2)}`}
                  </Badge>
                  <Badge variant="brand">99.9% / 0 FA needs hardware</Badge>
                </div>
              </div>
              <p className="text-[11.5px] leading-relaxed text-[var(--ink-muted)]">
                All 8 archive drops below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lifts, so real farm autonomy still requires physical 1 s PLC switches and two co located outlet probes.
              </p>
            </div>
          </Card>
        ) : null}

        {/* Active Dataset Verdict Header Card */}
        <Card className="space-y-4 p-6 sm:p-8">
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
            <Button
              variant="ghost"
              size="sm"
              icon={<RefreshCw className="h-3.5 w-3.5" />}
              loading={data.loading || data.datasetLoading}
              onClick={data.refresh}
            >
              Refresh data
            </Button>
          </div>

          <h1 className="max-w-[820px] text-[24px] font-medium leading-[1.18] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-[30px]">
            {headline}
          </h1>

          <p className="max-w-[780px] text-[14.5px] leading-[1.55] text-[var(--ink-secondary)]">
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

        {/* Three tabular KPI cards (shown in Advanced mode for deeper metric context) */}
        {advancedMode ? (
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
        ) : null}

        {/* Simple Mode vs Advanced Mode */}
        {!advancedMode ? (
          <div className="space-y-6">
            <Card className="space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                  {`Test split forecast preview (${formatDatasetShortLabel(data.activeDatasetId)}).`}
                </h2>
                <span className="text-[12.5px] text-[var(--ink-muted)]">
                  {`Observed oxygen, ${formatModelShort(referenceModelId)}, and ${formatModelShort(bestModelId)} (${primaryHorizonLabel})`}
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
                  description="Toggle Advanced mode to explore Track 2 camera benchmarks, data audits, and the Dual Track pilot protocol."
                  action={
                    <Button variant="secondary" size="sm" onClick={() => setAdvancedMode(true)}>
                      Open Advanced mode
                    </Button>
                  }
                />
              )}
            </Card>

            <Card variant="warm" className="flex flex-wrap items-center justify-between gap-4">
              <div className="space-y-1">
                <h3 className="text-[16px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Explore Track 1 replay, Track 2 camera lab, data audit, and pilot protocol.
                </h3>
                <p className="text-[13px] text-[var(--ink-secondary)]">
                  Enable Advanced mode for all 5 datasets, split CQR trigger Pareto frontier, virtual third probe, Conformal MPC vs PID simulation, external validation audit, UFFIA feeding appetite, BoostCompTrack 40 s tracking, multi source YOLOv8n v2, 715 entry provenance manifest, and the Dual Track French trout pilot.
                </p>
              </div>
              <Button
                variant="brand"
                size="md"
                icon={<ArrowRight className="h-4 w-4" />}
                onClick={() => setAdvancedMode(true)}
              >
                Enable Advanced mode
              </Button>
            </Card>

            <Card className="flex flex-wrap items-center justify-between gap-3 p-4 sm:px-5">
              <div className="space-y-0.5">
                <p className="text-[13px] font-medium text-[var(--ink-primary)]">
                  Partnering or planning a 60 day read only shadow pilot?
                </p>
                <p className="text-[12px] text-[var(--ink-secondary)]">
                  Open source under Apache 2.0. Zero actuator writes during shadow auditing alongside OxyGuard, OpenPLC, or Siemens S7 cabinets.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-4 text-[12.5px] font-medium">
                <a
                  href="https://github.com/GabrielRw/Fishstral/blob/main/docs/partner_brief_en.md"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] hover:underline"
                >
                  Partner brief (EN / FR)
                </a>
                <a
                  href="https://github.com/GabrielRw/Fishstral/issues/new?template=pilot_inquiry.yml"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#FA500F] hover:underline"
                >
                  Request shadow pilot
                </a>
              </div>
            </Card>
          </div>
        ) : (
          <div className="space-y-6">
            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-[#FA500F]" />
                <h2 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Advanced controls.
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
        )}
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
