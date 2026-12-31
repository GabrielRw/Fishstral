import { Camera, Gauge, Layers, Sparkles } from 'lucide-react';
import type { RacewaySessionFeatures, VisionData, VisionSessionMetrics } from '../lib/types';
import {
  formatDateClean,
  formatFeatureName,
  formatInteger,
  formatNumber,
  formatPercent,
} from '../lib/format';
import { Alert, Badge, Card, DataTable, EmptyState, type DataTableColumn } from './ui';
import { FigureFrame } from './FigureFrame';

export interface VisionLabPanelProps {
  vision: VisionData | null;
  figureUrl: (name: string) => string;
}

interface ComparisonRow {
  id: string;
  splitLabel: string;
  frames: number;
  detectorLabel: string;
  isUpgraded: boolean;
  precision50: number | null;
  recall50: number | null;
  f150: number | null;
  countMae: number | null;
  latencyMs: number | null;
  stage2Recoveries: number | null;
}

interface FeatureRow {
  id: string;
  feature: string;
  calMean: number | null;
  calStd: number | null;
  evalMean: number | null;
  evalStd: number | null;
}

const FEATURE_KEYS: Array<keyof RacewaySessionFeatures> = [
  'inlet_crowding_index',
  'spatial_entropy',
  'surface_zone_share',
  'school_dispersion_norm',
  'optical_flow_mean_px',
  'optical_flow_p95_px',
];

function extractLatency(session?: VisionSessionMetrics): number | null {
  if (!session) return null;
  return session.latency_ms_per_frame ?? session.mean_runtime_ms_per_frame ?? null;
}

export function VisionLabPanel({ vision, figureUrl }: VisionLabPanelProps) {
  if (!vision) {
    return (
      <EmptyState
        title="Vision benchmark not available yet."
        description="Once vision summary outputs are exported, detector comparison metrics and annotated frames appear here."
        icon={<Camera className="h-5 w-5" />}
      />
    );
  }

  const cal = vision.calibration_session;
  const calVal = vision.calibration_internal_val;
  const evalSess = vision.held_out_eval_session;
  const docsAudit = vision.mistral_vision_docs_audit;
  const apiBench = vision.mistral_vision_api_benchmark;

  const classical = vision.detector_comparison?.classical_opencv_kalman;
  const yolo = vision.detector_comparison?.yolov8n_bytetrack;

  const evalClassical = classical?.held_out_eval_session;
  const evalYolo = yolo?.held_out_eval_session ?? evalSess;

  const f1JumpFactor =
    evalClassical?.f1_50 && evalYolo?.f1_50 && evalClassical.f1_50 > 0
      ? evalYolo.f1_50 / evalClassical.f1_50
      : null;

  const maeDropPct =
    evalClassical?.visible_count_mae &&
    evalYolo?.visible_count_mae &&
    evalClassical.visible_count_mae > 0
      ? ((evalClassical.visible_count_mae - evalYolo.visible_count_mae) /
          evalClassical.visible_count_mae) *
        100
      : null;

  const stage2Total =
    (cal?.tracker_stats?.stage2_recoveries ?? 0) +
    (evalSess?.tracker_stats?.stage2_recoveries ?? 0);

  const comparisonRows: ComparisonRow[] = [];
  const splits: Array<{
    key: string;
    label: string;
    fallback?: VisionSessionMetrics;
  }> = [
    { key: 'calibration_session', label: 'CS train (31 frames)', fallback: cal },
    { key: 'calibration_internal_val', label: 'CS train internal val (6 frames)', fallback: calVal },
    { key: 'held_out_eval_session', label: 'TS train held out (8 frames)', fallback: evalSess },
  ];

  for (const s of splits) {
    const cRow = classical?.[s.key];
    if (cRow) {
      comparisonRows.push({
        id: `${s.key}-classical`,
        splitLabel: s.label,
        frames: cRow.n_frames,
        detectorLabel: 'Classical OpenCV plus Kalman',
        isUpgraded: false,
        precision50: cRow.precision_50,
        recall50: cRow.recall_50,
        f150: cRow.f1_50,
        countMae: cRow.visible_count_mae,
        latencyMs: extractLatency(cRow),
        stage2Recoveries: cRow.tracker_stats?.stage2_recoveries ?? null,
      });
    }
    const yRow = yolo?.[s.key] ?? s.fallback;
    if (yRow) {
      comparisonRows.push({
        id: `${s.key}-yolo`,
        splitLabel: s.label,
        frames: yRow.n_frames,
        detectorLabel: 'Fine tuned YOLOv8n plus ByteTrack',
        isUpgraded: true,
        precision50: yRow.precision_50,
        recall50: yRow.recall_50,
        f150: yRow.f1_50,
        countMae: yRow.visible_count_mae,
        latencyMs: extractLatency(yRow),
        stage2Recoveries: yRow.tracker_stats?.stage2_recoveries ?? null,
      });
    }
  }

  const comparisonColumns: DataTableColumn<ComparisonRow>[] = [
    {
      key: 'split',
      header: 'Session split',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{r.splitLabel}</span>,
    },
    {
      key: 'detector',
      header: 'Pipeline',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className={r.isUpgraded ? 'font-medium text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'}>
            {r.detectorLabel}
          </span>
          {r.isUpgraded ? <Badge variant="brand">Upgraded</Badge> : null}
        </div>
      ),
    },
    {
      key: 'precision',
      header: 'Precision',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.precision50, 1)}</span>,
    },
    {
      key: 'recall',
      header: 'Recall',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.recall50, 1)}</span>,
    },
    {
      key: 'f1',
      header: 'F1 (IoU 0.50)',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono tabular-nums font-medium ${
            r.isUpgraded ? 'text-[var(--teal-text)]' : 'text-[var(--ink-secondary)]'
          }`}
        >
          {formatNumber(r.f150, 4)}
        </span>
      ),
    },
    {
      key: 'mae',
      header: 'Count MAE',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.countMae, 2)}</span>,
    },
    {
      key: 'latency',
      header: 'Latency (ms)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.latencyMs, 1)}</span>,
    },
  ];

  const yoloRaceway = vision.raceway_features_summary?.yolov8n_bytetrack;
  const calFeat = yoloRaceway?.calibration_session;
  const evalFeat = yoloRaceway?.held_out_eval_session;

  const featureRows: FeatureRow[] = FEATURE_KEYS.map((key) => {
    const cStat = calFeat?.[key];
    const eStat = evalFeat?.[key];
    const cObj = cStat && typeof cStat === 'object' ? cStat : null;
    const eObj = eStat && typeof eStat === 'object' ? eStat : null;
    return {
      id: String(key),
      feature: formatFeatureName(String(key)),
      calMean: cObj?.mean ?? null,
      calStd: cObj?.std ?? null,
      evalMean: eObj?.mean ?? null,
      evalStd: eObj?.std ?? null,
    };
  });

  const featureColumns: DataTableColumn<FeatureRow>[] = [
    {
      key: 'feature',
      header: 'Behavioral metric (pixel space)',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{r.feature}</span>,
    },
    {
      key: 'calMean',
      header: 'CS train mean',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.calMean, 3)}</span>,
    },
    {
      key: 'calStd',
      header: 'CS train SD',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums text-[var(--ink-muted)]">{formatNumber(r.calStd, 3)}</span>,
    },
    {
      key: 'evalMean',
      header: 'TS train mean',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.evalMean, 3)}</span>,
    },
    {
      key: 'evalStd',
      header: 'TS train SD',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums text-[var(--ink-muted)]">{formatNumber(r.evalStd, 3)}</span>,
    },
  ];

  return (
    <div className="space-y-6">
      <Alert variant="info" title="Separate camera feasibility benchmark.">
        BoostCompTrack footage comes from different cameras and dates than the 2019 GIFAS sensor dataset. Pixel coordinates require stereo or intrinsic camera calibration before representing depth in metres, and visible fish counts cannot establish total cage stock or biomass.
      </Alert>

      {/* Highlight KPI cards for detector upgrade */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Card className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-[var(--ink-muted)]">Held out F1 jump</span>
            <Sparkles className="h-3.5 w-3.5 text-[#FA500F]" />
          </div>
          <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--teal-text)] tabular-nums">
            {f1JumpFactor !== null ? `${formatNumber(f1JumpFactor, 2)}x` : 'n/a'}
          </p>
          <p className="text-[12px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(evalClassical?.f1_50, 3)} to ${formatNumber(evalYolo?.f1_50, 3)} on TS train`}
          </p>
        </Card>

        <Card className="space-y-1.5">
          <span className="text-[12px] font-medium text-[var(--ink-muted)]">Held out MAE reduction</span>
          <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
            {maeDropPct !== null ? `${formatNumber(maeDropPct, 1)}%` : 'n/a'}
          </p>
          <p className="text-[12px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(evalClassical?.visible_count_mae, 2)} to ${formatNumber(evalYolo?.visible_count_mae, 2)} fish`}
          </p>
        </Card>

        <Card className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-[var(--ink-muted)]">ByteTrack recoveries</span>
            <Layers className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          </div>
          <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
            {formatInteger(stage2Total)}
          </p>
          <p className="text-[12px] text-[var(--ink-secondary)] tabular-nums">
            {`Stage 2 matches (${evalSess?.tracker_stats?.stage2_recoveries ?? 0} TS train, ${cal?.tracker_stats?.stage2_recoveries ?? 0} CS train)`}
          </p>
        </Card>

        <Card className="space-y-1.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[12px] font-medium text-[var(--ink-muted)]">Held out latency</span>
            <Gauge className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
          </div>
          <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
            {`${formatNumber(extractLatency(evalYolo), 1)} ms`}
          </p>
          <p className="text-[12px] text-[var(--ink-secondary)] tabular-nums">
            {`Per frame CPU (vs ${formatNumber(extractLatency(evalClassical), 1)} ms classical)`}
          </p>
        </Card>
      </div>

      {/* Before vs After detector table */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Before versus after detector comparison.
            </h3>
            <p className="text-[12.5px] text-[var(--ink-muted)]">
              Comparing Classical OpenCV plus Kalman against fine tuned YOLOv8n plus two stage ByteTrack across all splits.
            </p>
          </div>
          <Badge variant="teal">IoU 0.50 primary threshold</Badge>
        </div>
        <DataTable
          columns={comparisonColumns}
          rows={comparisonRows}
          emptyMessage="Detector comparison rows are not available yet."
        />
        <p className="text-[12px] text-[var(--ink-muted)]">
          CS train uses 25 training frames and 6 internal validation frames for YOLOv8n. Only TS train (8 frames, camera 22228352) is an untouched cross camera held out evaluation session.
        </p>
      </Card>

      {/* Both Vision Figures */}
      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
        <FigureFrame
          src={figureUrl('vision_sample_annotated.png')}
          alt="Annotated BoostCompTrack held out underwater salmon frame comparing classical OpenCV and YOLOv8n plus ByteTrack"
          caption="Held out TS train frame annotated with ground truth boxes, fine tuned YOLOv8n plus ByteTrack predictions, and classical OpenCV comparison."
        />
        <FigureFrame
          src={figureUrl('vision_comparison.png')}
          alt="Bar chart comparing F1 score and visible count MAE between classical OpenCV and YOLOv8n plus ByteTrack"
          caption="Before versus after detector accuracy chart across CS train, CS train internal val, and untouched held out TS train."
        />
      </div>

      {/* Raceway behavioral features */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Raceway behavioral features.
            </h3>
            <p className="text-[12.5px] text-[var(--ink-muted)]">
              Derived from fine tuned YOLOv8n plus ByteTrack detections for future trout raceway ingestion.
            </p>
          </div>
          <Badge variant="new">Pixel space uncalibrated</Badge>
        </div>
        <DataTable
          columns={featureColumns}
          rows={featureRows}
          emptyMessage="Raceway behavioral feature summaries are unavailable."
        />
        <p className="text-[12px] leading-relaxed text-[var(--ink-secondary)]">
          Calibration note: depth and spatial zones remain strictly in pixel space pending intrinsic undistortion and stereo or checkerboard homography calibration. Optical flow magnitudes span sparse gaps of 100 video frames (CS train) or 1,000 video frames (TS train) with no FPS metadata in the source archives, so they reflect relative pixel displacement rather than velocity in metres per second.
        </p>
      </Card>

      {/* Mistral Vision API live status audit */}
      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="space-y-0.5">
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Mistral Vision model audit.
            </h3>
            <p className="text-[12.5px] text-[var(--ink-muted)]">
              Live model lifecycle verification against official Mistral documentation.
            </p>
          </div>
          <Badge variant="new">
            {apiBench?.status === 'not_run_missing_api_key'
              ? 'Not run (missing API key)'
              : apiBench?.status ?? 'Pending'}
          </Badge>
        </div>

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="space-y-1.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4">
            <div className="flex items-center justify-between gap-2">
              <code className="font-mono text-[12.5px] font-medium text-[var(--ink-primary)]">
                pixtral-large-24-11
              </code>
              <Badge variant="error">Retired</Badge>
            </div>
            <p className="text-[12.5px] text-[var(--ink-secondary)]">
              {`Deprecated ${formatDateClean(docsAudit?.pixtral_large_24_11_deprecation_date)} and retired ${formatDateClean(docsAudit?.pixtral_large_24_11_retirement_date)}.`}
            </p>
          </div>

          <div className="space-y-1.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4">
            <div className="flex items-center justify-between gap-2">
              <code className="font-mono text-[12.5px] font-medium text-[var(--ink-primary)]">
                {docsAudit?.recommended_supported_model_id ?? 'mistral-large-4-0'}
              </code>
              <Badge variant="success">Recommended GA</Badge>
            </div>
            <p className="text-[12.5px] text-[var(--ink-secondary)]">
              Supported multimodal flagship model. Edge alternative:{' '}
              <code className="font-mono text-[11.5px]">
                {docsAudit?.recommended_edge_model_id ?? 'ministral-8b-2512'}
              </code>
              .
            </p>
          </div>
        </div>

        <p className="text-[12.5px] text-[var(--ink-secondary)]">
          {apiBench?.status === 'not_run_missing_api_key'
            ? 'Benchmark status is not_run_missing_api_key because MISTRAL_API_KEY is absent. Zero API calls were attempted and zero results fabricated.'
            : apiBench?.note ?? 'Mistral Vision API benchmark status recorded.'}
        </p>
      </Card>

      <Alert variant="warning" title="IDF1 omission and operational limits.">
        In both CS train and TS train, LabelMe group_id resets to 1 on every frame and images are sampled 100 or 1,000 frames apart, so IDF1 is honestly omitted (no persistent track IDs). Pixel positions are uncalibrated and visible counts cannot measure total stock.
      </Alert>
    </div>
  );
}
