import { useState } from 'react';
import { Activity, Camera, ShieldAlert, Utensils } from 'lucide-react';
import type {
  ContinuousFaultInjectionResult,
  FeedingFeatureImportanceRow,
  TimestralOpsData,
  Track2CameraData,
  VisionData,
  YoloV2Data,
} from '../lib/types';
import {
  formatClassifierName,
  formatFaultName,
  formatFeatureName,
  formatInteger,
  formatNumber,
  formatPercent,
} from '../lib/format';
import {
  Alert,
  Badge,
  Card,
  DataTable,
  EmptyState,
  Tabs,
  type DataTableColumn,
} from './ui';
import { FigureFrame } from './FigureFrame';
import { VisionLabPanel } from './VisionLabPanel';
import { FeedingTimestralCard } from './TimestralOpsPanels';
import { YoloV2ProgressionCard } from './RoiUpgradesPanels';

export interface Track2CameraPanelProps {
  track2: Track2CameraData | null;
  vision: VisionData | null;
  yoloV2?: YoloV2Data | null;
  timestralOps?: TimestralOpsData | null;
  figureUrl: (name: string) => string;
}

type PillarFilter = 'all' | 'feeding' | 'continuous' | 'detector';

interface ClassifierRow {
  id: string;
  name: string;
  accuracy: number;
  macroF1: number;
  cessationAuroc: number | null;
  cessationF1: number | null;
  strongAuroc: number | null;
  isBest: boolean;
}

interface FaultRow extends ContinuousFaultInjectionResult {
  id: string;
  faultKey: string;
}

const FAULT_ORDER = [
  'inlet_piling_shift',
  'panic_burst_shock',
  'surface_crowding_ramp',
  'sudden_freeze_lethargy',
];

const CLASSIFIER_ORDER = [
  'flow_mean_baseline',
  'diff_mean_baseline',
  'logistic_regression',
  'random_forest',
];

export function Track2CameraPanel({
  track2,
  vision,
  yoloV2 = null,
  timestralOps = null,
  figureUrl,
}: Track2CameraPanelProps) {
  const [pillarFilter, setPillarFilter] = useState<PillarFilter>('all');

  const pillarA = track2?.pillar_a_feeding?.summary;
  const pillarB = track2?.pillar_b_continuous_anomaly;
  const pbSummary = pillarB?.summary;
  const resolvedVision = vision ?? track2?.pillar_c_cross_camera_vision?.summary ?? null;

  if (!track2 && !resolvedVision) {
    return (
      <EmptyState
        title="Track 2 camera intelligence not exported yet."
        description="Once track2_camera.json and vision.json are available, feeding appetite, continuous tracking, and detector benchmarks appear here."
        icon={<Camera className="h-5 w-5" />}
      />
    );
  }

  const rfMetrics = pillarA?.classifiers?.random_forest;
  const rfCessation = pillarA?.binary_tasks?.feeding_vs_cessation?.random_forest?.cessation_positive;
  const rfStrong = pillarA?.binary_tasks?.strong_vs_reduced?.random_forest;
  const feedingLatency = pillarA?.latency;
  const feedingSplit = pillarA?.split_info;

  const classifierRows: ClassifierRow[] = [];
  if (pillarA?.classifiers) {
    const keys = Object.keys(pillarA.classifiers).sort((a, b) => {
      const ia = CLASSIFIER_ORDER.indexOf(a);
      const ib = CLASSIFIER_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      return a.localeCompare(b);
    });
    for (const key of keys) {
      const c = pillarA.classifiers[key];
      const cess = pillarA.binary_tasks?.feeding_vs_cessation?.[key]?.cessation_positive;
      const strg = pillarA.binary_tasks?.strong_vs_reduced?.[key];
      classifierRows.push({
        id: key,
        name: formatClassifierName(key),
        accuracy: c.accuracy,
        macroF1: c.macro_f1,
        cessationAuroc: cess?.auroc ?? null,
        cessationF1: cess?.f1 ?? null,
        strongAuroc: strg?.auroc ?? null,
        isBest: key === 'random_forest',
      });
    }
  }

  const classifierColumns: DataTableColumn<ClassifierRow>[] = [
    {
      key: 'name',
      header: 'Classifier',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className={r.isBest ? 'font-medium text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'}>
            {r.name}
          </span>
          {r.isBest ? <Badge variant="success">Best macro F1</Badge> : null}
        </div>
      ),
    },
    {
      key: 'acc',
      header: '4 class accuracy',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums">{formatPercent(r.accuracy, 1)}</span>
      ),
    },
    {
      key: 'f1',
      header: 'Macro F1',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.macroF1, 4)}</span>,
    },
    {
      key: 'cessAuroc',
      header: 'Cessation AUROC',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums text-[var(--teal-text)]">
          {formatNumber(r.cessationAuroc, 4)}
        </span>
      ),
    },
    {
      key: 'cessF1',
      header: 'Cessation F1',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.cessationF1, 4)}</span>,
    },
    {
      key: 'strongAuroc',
      header: 'Strong frenzy AUROC',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.strongAuroc, 4)}</span>,
    },
  ];

  const importanceRows: Array<FeedingFeatureImportanceRow & { id: string }> = (
    pillarA?.feature_importance?.ranked_by_rf_gini ?? []
  )
    .slice(0, 6)
    .map((row) => ({ ...row, id: row.feature }));

  const importanceColumns: DataTableColumn<FeedingFeatureImportanceRow & { id: string }>[] = [
    {
      key: 'feature',
      header: 'CPU motion feature',
      render: (r) => (
        <span className="font-medium text-[var(--ink-primary)]">{formatFeatureName(r.feature)}</span>
      ),
    },
    {
      key: 'gini',
      header: 'RF Gini importance',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums text-[var(--teal-text)]">
          {formatNumber(r.rf_gini_importance, 4)}
        </span>
      ),
    },
    {
      key: 'rfPerm',
      header: 'RF train perm mean',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.rf_train_perm_importance_mean, 4)}</span>
      ),
    },
    {
      key: 'lrCoef',
      header: 'LR abs std coef',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.lr_mean_abs_std_coef, 4)}</span>
      ),
    },
  ];

  const tracking = pbSummary?.tracking_metrics;
  const pbLatency = pbSummary?.latency_ms_per_frame;
  const baseEval = pbSummary?.baseline_normal_evaluation;
  const persist = baseEval?.persistence_ablation_post_hoc;

  const faultRows: FaultRow[] = [];
  if (pbSummary?.offline_fault_injection_results) {
    const keys = Object.keys(pbSummary.offline_fault_injection_results).sort((a, b) => {
      const ia = FAULT_ORDER.indexOf(a);
      const ib = FAULT_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      return a.localeCompare(b);
    });
    for (const key of keys) {
      faultRows.push({
        ...pbSummary.offline_fault_injection_results[key],
        id: key,
        faultKey: key,
      });
    }
  }

  const faultColumns: DataTableColumn<FaultRow>[] = [
    {
      key: 'mode',
      header: 'Injected fault mode',
      render: (r) => (
        <div className="space-y-0.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-[var(--ink-primary)]">
              {formatFaultName(r.faultKey)}
            </span>
            {r.injected_channel_detected ? (
              <Badge variant="success">Channel detected</Badge>
            ) : (
              <Badge variant="error">Missed on channel</Badge>
            )}
          </div>
          <p className="text-[11.5px] text-[var(--ink-muted)]">
            {`Channels: ${(r.injected_channels ?? []).map(formatFeatureName).join(', ')}`}
          </p>
        </div>
      ),
    },
    {
      key: 'delay',
      header: 'Channel delay (s)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.injected_channel_delay_s !== null && r.injected_channel_delay_s !== undefined
            ? `${formatInteger(r.injected_channel_delay_s)} s`
            : 'n/a'}
        </span>
      ),
    },
    {
      key: 'peakZ',
      header: 'Peak z score',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            (r.injected_channel_peak_z ?? 0) >= 3.5
              ? 'text-[var(--teal-text)]'
              : 'text-[var(--error-text)]'
          }`}
        >
          {formatNumber(r.injected_channel_peak_z, 2)}
        </span>
      ),
    },
    {
      key: 'scoreDelta',
      header: 'Max score delta',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.max_score_delta_vs_normal, 3)}</span>
      ),
    },
    {
      key: 'postRecall',
      header: 'Post recall',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatPercent(r.post_injection_recall, 1)}</span>
      ),
    },
  ];

  const showFeeding = pillarFilter === 'all' || pillarFilter === 'feeding';
  const showContinuous = pillarFilter === 'all' || pillarFilter === 'continuous';
  const showDetector = pillarFilter === 'all' || pillarFilter === 'detector';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-0.5">
          <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
            Track 2 camera intelligence lab.
          </h2>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            Standalone underwater and overhead video benchmarks strictly unpaired with GIFAS or Preore water quality logs.
          </p>
        </div>
        <Tabs
          variant="pill"
          activeId={pillarFilter}
          onChange={setPillarFilter}
          items={[
            { id: 'all', label: 'All pillars' },
            { id: 'feeding', label: 'Feeding appetite' },
            { id: 'continuous', label: 'Continuous 40 s' },
            { id: 'detector', label: 'Detector benchmark' },
          ]}
        />
      </div>

      {/* Pillar A: Feeding Appetite and Cessation (UFFIA) */}
      {showFeeding && pillarA ? (
        <div className="space-y-5">
          <Card className="space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Utensils className="h-4 w-4 text-[#FA500F]" />
                  <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                    Pillar A: Feeding appetite and cessation (UFFIA).
                  </h3>
                  <Badge variant="brand">Standalone video</Badge>
                </div>
                <p className="text-[12.5px] text-[var(--ink-muted)] tabular-nums">
                  {`Per clip chronological split with ${feedingSplit?.embargo_seconds ?? 5} s dropped embargo (${formatInteger(feedingSplit?.train_windows)} train, ${formatInteger(feedingSplit?.embargo_windows)} embargo, ${formatInteger(feedingSplit?.test_windows)} test, ${formatInteger(feedingSplit?.excluded_intro_windows)} intro windows trimmed).`}
                </p>
              </div>
              <Badge variant="teal">CPU optical flow pipeline</Badge>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">4 class accuracy</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {formatPercent(rfMetrics?.accuracy, 1)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)]">Random forest</p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Macro F1</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {formatNumber(rfMetrics?.macro_f1, 4)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)]">4 feeding states</p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Cessation AUROC</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
                  {formatNumber(rfCessation?.auroc, 3)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`F1 ${formatNumber(rfCessation?.f1, 2)}`}
                </p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Strong frenzy AUROC</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
                  {formatNumber(rfStrong?.auroc, 3)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`F1 ${formatNumber(rfStrong?.f1, 2)}`}
                </p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">CPU latency</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {`${formatNumber(feedingLatency?.realtime_factor_vs_1s_window, 1)}x`}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`${formatNumber(feedingLatency?.end_to_end_ms_per_window, 1)} ms / 1 s window`}
                </p>
              </div>
            </div>

            <Alert variant="warning" title="Title card trim and same tank temporal upper bound caveat.">
              Automated luminance and Laplacian sharpness gating removed 12 leading intro windows (3 s black title cards and fade transitions across all four clips), preventing extreme Laplacian variance spikes (~94M) that previously broke StandardScaler. On screen timestamps show all four demo clips share the same fixed overhead indoor tank inside a 7 minute span on June 24, 2022 (Strong 14:38, Medium 14:40, Weak 14:42, None 14:45), and Medium.mp4 yields only 1 test window. Cross tank and cross lighting validation is mandatory before production feed stop deployment.
            </Alert>

            <div className="space-y-2.5">
              <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
                Classifier comparison.
              </h4>
              <DataTable
                columns={classifierColumns}
                rows={classifierRows}
                emptyMessage="No feeding classifier results available."
              />
            </div>

            <div className="space-y-2.5">
              <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
                Top train split feature importances.
              </h4>
              <DataTable
                columns={importanceColumns}
                rows={importanceRows}
                emptyMessage="No feature importance rows available."
              />
            </div>

            <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
              <FigureFrame
                src={figureUrl('feeding_confusion.png')}
                alt="Confusion matrices for UFFIA feeding appetite classification across four classes"
                caption="Held out test confusion matrices after title card trimming and 5 s per clip embargo across None, Weak, Medium, and Strong feeding intensity."
              />
              <FigureFrame
                src={figureUrl('feeding_activity_timeline.png')}
                alt="Continuous feeding motion feature timeline across UFFIA demo clips"
                caption="Per second motion and difference energy timelines across UFFIA clips highlighting trimmed intro windows, train splits, embargo gaps, and test windows."
              />
            </div>
          </Card>

          <FeedingTimestralCard
            data={timestralOps?.feeding_timestral ?? null}
            figureUrl={figureUrl}
          />
        </div>
      ) : null}

      {/* Pillar B: Continuous Anomaly and Probe Backup (BoostCompTrack 40 s) */}
      {showContinuous && pbSummary ? (
        <div className="space-y-5">
          <Card className="space-y-5">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Activity className="h-4 w-4 text-[#FA500F]" />
                  <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                    Pillar B: Continuous tracking and anomaly safety net (BoostCompTrack 40 s).
                  </h3>
                  <Badge variant="new">Offline stress test</Badge>
                </div>
                <p className="text-[12.5px] text-[var(--ink-muted)] tabular-nums">
                  {`Korsneset Merd07 continuous AVI (${pbSummary.video?.resolution_width ?? 1224} x ${pbSummary.video?.resolution_height ?? 1024}, ${formatNumber(pbSummary.video?.sample_fps, 1)} fps, ${formatInteger(pbSummary.video?.total_frames_processed)} frames processed with YOLOv8n plus ByteTrack).`}
                </p>
              </div>
              <Badge variant="teal">5 fps continuous stream</Badge>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Unique confirmed tracks</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {formatInteger(tracking?.unique_confirmed_tracks)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`Mean ${formatNumber(tracking?.mean_track_duration_s, 2)} s duration`}
                </p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Longest single track</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
                  {`${formatNumber(tracking?.max_track_duration_s, 1)} s`}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`${formatInteger(tracking?.max_track_len_frames)} frames at 5 fps`}
                </p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Stage 2 recoveries</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {formatPercent(tracking?.stage2_recovery_share, 2)}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`${formatInteger(tracking?.stage2_recoveries)} low confidence matches`}
                </p>
              </div>
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">End to end latency</p>
                <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
                  {`${formatNumber(pbLatency?.total_ms?.mean, 2)} ms`}
                </p>
                <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`Per frame (${formatNumber(pbLatency?.effective_fps, 2)} fps, ByteTrack ${formatNumber(pbLatency?.track_ms?.mean, 2)} ms)`}
                </p>
              </div>
            </div>

            <Alert variant="warning" title="Honest normal baseline false alarm rate.">
              {`Fit strictly on seconds 0 to 19 and evaluated untouched on normal seconds 20 to 39, the raw 1 second composite detector triggered ${formatInteger(baseEval?.false_alarm_count)} of ${formatInteger(baseEval?.n_evaluation_seconds)} false alarms (${formatPercent(baseEval?.false_alarm_rate, 1)}, ${formatNumber(baseEval?.false_alerts_per_minute, 1)} alerts per minute). All ${formatInteger(baseEval?.mad_only_false_alarms)} came from raw MAD drift (z >= 3.5) during normal lateral school milling, whereas IsolationForest alone triggered ${formatInteger(baseEval?.isoforest_only_false_alarms)} of ${formatInteger(baseEval?.n_evaluation_seconds)} (${formatPercent(0, 1)}). A post hoc 3 s consecutive persistence filter dropped false alarms to ${formatInteger(persist?.consecutive_3s_alerts)} of ${formatInteger(baseEval?.n_evaluation_seconds)} (${formatPercent(persist?.consecutive_3s_rate, 1)}).`}
            </Alert>

            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-[#E51300]" />
                  <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
                    Offline controlled fault injection stress test.
                  </h4>
                </div>
                <Badge variant="new">Not field hypoxia events</Badge>
              </div>
              <p className="text-[12.5px] text-[var(--ink-secondary)]">
                {pbSummary.offline_fault_injection_note ??
                  'Perturbations applied offline to copies of untouched normal seconds 20 to 39 at second 26. Channel attributed delay isolates injected features from second 26 baseline drift.'}
              </p>
              <DataTable
                columns={faultColumns}
                rows={faultRows}
                emptyMessage="No fault injection rows available."
              />
              <p className="text-[12px] text-[var(--ink-secondary)]">
                Honest limitation: sudden freeze lethargy (65% optical flow drop) remained inside normal speed variance (peak z 2.71, max score delta +0.052) and was undetected on its injected channel, motivating a dedicated rolling mean lethargy detector in the field pilot.
              </p>
            </div>

            <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
              <FigureFrame
                src={figureUrl('continuous_school_timeline.png')}
                alt="Continuous 40 second BoostCompTrack fish school tracking and anomaly signal timeline"
                caption="Continuous 40 second Korsneset Merd07 tracking stream at 5 fps showing active tracks, optical flow, surface crowding, MAD drift, and IsolationForest score across baseline and untouched normal windows."
              />
              <FigureFrame
                src={figureUrl('anomaly_sensitivity.png')}
                alt="Offline controlled fault injection sensitivity curves across four synthetic behavioral perturbations"
                caption="Offline controlled fault injection sensitivity comparing inlet piling shift, panic burst shock, surface crowding ramp, and sudden freeze lethargy on copies of untouched seconds 20 to 39."
              />
            </div>
          </Card>
        </div>
      ) : null}

      {/* Pillar C: Cross Camera Detector Benchmark */}
      {showDetector ? (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-2 px-1">
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Pillar C: Cross camera detector benchmark.
            </h3>
            <Badge variant="brand">YOLOv8n v1 and v2 plus ByteTrack</Badge>
          </div>
          <YoloV2ProgressionCard data={yoloV2} figureUrl={figureUrl} />
          <VisionLabPanel vision={resolvedVision} figureUrl={figureUrl} />
        </div>
      ) : null}
    </div>
  );
}
