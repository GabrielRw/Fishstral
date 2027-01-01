import { useEffect, useMemo, useState } from 'react';
import { ShieldCheck, Sliders, Sparkles } from 'lucide-react';
import type {
  ConformalTriggerData,
  YoloV2Data,
  YoloV2GenMetrics,
  YoloV2SourceAudit,
} from '../lib/types';
import { formatInteger, formatNumber, formatPercent, formatSigned } from '../lib/format';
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

const FAMILY_LABELS: Record<string, string> = {
  T1_28M_CQR: 'T1 28M CQR',
  T1_5M_CQR: 'T1 5M CQR',
  Blend_T1_28M_AquaPatch_Conformal: 'Blend T1 28M plus AquaPatch',
  Blend_T1_5M_AquaPatch_Conformal: 'Blend T1 5M plus AquaPatch',
  AquaPatch_Conformal: 'AquaPatch residual',
  X_res_Conformal: 'X res residual',
};

const FAMILY_ORDER = [
  'T1_28M_CQR',
  'T1_5M_CQR',
  'Blend_T1_28M_AquaPatch_Conformal',
  'Blend_T1_5M_AquaPatch_Conformal',
  'AquaPatch_Conformal',
  'X_res_Conformal',
];

const SOURCE_LABELS: Record<string, string> = {
  CS_train: 'CS train (Zenodo)',
  CS_val: 'CS val (Zenodo)',
  TBW_train_1: 'TBW train 1 (Zenodo)',
  TBW_train_2: 'TBW train 2 (Zenodo)',
  TBW_train_3: 'TBW train 3 (Zenodo)',
  healthy_loser_salmon: 'Healthy and Loser Salmon (Mendeley)',
};

interface ParetoRow {
  id: string;
  policyLabel: string;
  category: string;
  isHighlight: boolean;
  alpha: number | null;
  valFaPerDay: number | null;
  preemptedText: string;
  rate: number | null;
  meanLeadMin: number | null;
  avoidedMin: number | null;
  dutyOverheadH: number | null;
  faPerDay: number | null;
}

interface CqrCoverageRow {
  id: string;
  modelLabel: string;
  target: string;
  rawCov: number;
  cqrCov: number;
  rawWidth: number;
  cqrWidth: number;
  widthPctChange: number;
}

export interface ConformalTriggerCardProps {
  data: ConformalTriggerData | null;
  figureUrl: (name: string) => string;
}

export function ConformalTriggerCard({ data, figureUrl }: ConformalTriggerCardProps) {
  const thresholdKeys = useMemo(() => {
    const keys = Object.keys(data?.pareto?.thresholds ?? {});
    const preferred = ['dev_val_p10', 'operational_8_5'];
    keys.sort((a, b) => {
      const ia = preferred.indexOf(a);
      const ib = preferred.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });
    return keys;
  }, [data?.pareto?.thresholds]);

  const [selectedThr, setSelectedThr] = useState<string>('dev_val_p10');

  useEffect(() => {
    if (thresholdKeys.length > 0 && !thresholdKeys.includes(selectedThr)) {
      setSelectedThr(thresholdKeys[0]);
    }
  }, [thresholdKeys, selectedThr]);

  const activeBlock = data?.pareto?.thresholds?.[selectedThr] ?? null;
  const t128mCqr = activeBlock?.conformal_families?.T1_28M_CQR;
  const t128mBudget10 = t128mCqr?.val_budget_points?.['1.0'] ?? null;
  const t128mBudget15 = t128mCqr?.val_budget_points?.['1.5'] ?? null;
  const medianAnchor = activeBlock?.uncalibrated_anchors?.T1_28M_median_raw ?? null;
  const q10Anchor = activeBlock?.uncalibrated_anchors?.T1_28M_q10_raw ?? null;

  const paretoRows = useMemo<ParetoRow[]>(() => {
    if (!activeBlock) return [];
    const rows: ParetoRow[] = [];
    const anchors = activeBlock.uncalibrated_anchors ?? {};
    for (const key of ['reactive_probe', 'T1_28M_median_raw', 'T1_28M_q10_raw']) {
      const a = anchors[key];
      if (!a) continue;
      rows.push({
        id: `anchor-${key}`,
        policyLabel: a.label ?? key,
        category: 'Uncalibrated anchor',
        isHighlight: false,
        alpha: null,
        valFaPerDay: null,
        preemptedText: `${formatInteger(a.episodes_preempted)}/${formatInteger(a.episodes_total)}`,
        rate: a.preemption_rate,
        meanLeadMin: a.mean_lead_min,
        avoidedMin: a.avoided_exposure_min,
        dutyOverheadH: a.duty_overhead_hours_per_day,
        faPerDay: a.false_alerts_per_day,
      });
    }

    const families = activeBlock.conformal_families ?? {};
    const orderedKeys = Object.keys(families).sort((a, b) => {
      const ia = FAMILY_ORDER.indexOf(a);
      const ib = FAMILY_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      return a.localeCompare(b);
    });

    for (const famKey of orderedKeys) {
      const fam = families[famKey];
      const budgets = famKey === 'T1_28M_CQR' ? ['1.0', '1.5'] : ['1.5'];
      for (const bKey of budgets) {
        const pt = fam.val_budget_points?.[bKey];
        if (!pt) continue;
        rows.push({
          id: `${famKey}-${bKey}`,
          policyLabel: `${FAMILY_LABELS[famKey] ?? famKey} (<= ${bKey} FA/d)`,
          category: 'Val calibrated',
          isHighlight: famKey === 'T1_28M_CQR',
          alpha: pt.alpha,
          valFaPerDay: pt.val_false_alerts_per_day,
          preemptedText: `${formatInteger(pt.test_episodes_preempted)}/${formatInteger(pt.test_episodes_total)}`,
          rate: pt.test_preemption_rate,
          meanLeadMin: pt.test_mean_lead_min,
          avoidedMin: pt.test_avoided_exposure_min,
          dutyOverheadH: pt.test_duty_overhead_hours_per_day,
          faPerDay: pt.test_false_alerts_per_day,
        });
      }
    }

    return rows;
  }, [activeBlock]);

  const cqrRows = useMemo<CqrCoverageRow[]>(() => {
    const twoSided = data?.cqr?.two_sided_cqr ?? {};
    const rows: CqrCoverageRow[] = [];
    for (const modelKey of ['T1_28M', 'T1']) {
      const byLevel = twoSided[modelKey];
      if (!byLevel) continue;
      for (const levelKey of ['80', '90']) {
        const entry = byLevel[levelKey];
        if (!entry) continue;
        const pctDelta =
          entry.mean_raw_width > 0
            ? ((entry.mean_cqr_width - entry.mean_raw_width) / entry.mean_raw_width) * 100
            : 0;
        rows.push({
          id: `${modelKey}-${levelKey}`,
          modelLabel: modelKey === 'T1_28M' ? 'Timestral 28M (T1 28M)' : 'Timestral 5M (T1)',
          target: `${levelKey}%`,
          rawCov: entry.mean_raw_coverage,
          cqrCov: entry.mean_cqr_coverage,
          rawWidth: entry.mean_raw_width,
          cqrWidth: entry.mean_cqr_width,
          widthPctChange: pctDelta,
        });
      }
    }
    return rows;
  }, [data?.cqr?.two_sided_cqr]);

  if (!data || !activeBlock) {
    return (
      <EmptyState
        title="Conformal trigger frontier not exported yet."
        description="Run src.forecast.conformal_trigger and export_web_data to load split CQR coverage and offline trigger Pareto curves."
        icon={<Sliders className="h-5 w-5" />}
      />
    );
  }

  const blend28 = data.blends?.Blend_T1_28M_AquaPatch;
  const blend28Mae = blend28?.mean_test_mae_across_horizons ?? null;
  const ref28Mae = blend28?.mean_ref_test_mae_across_horizons?.T1_28M ?? null;
  const refAquaMae = blend28?.mean_ref_test_mae_across_horizons?.AquaPatch ?? null;

  const paretoColumns: DataTableColumn<ParetoRow>[] = [
    {
      key: 'policy',
      header: 'Policy (untouched test)',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={
              r.isHighlight
                ? 'font-medium text-[var(--ink-primary)]'
                : 'text-[var(--ink-secondary)]'
            }
          >
            {r.policyLabel}
          </span>
          {r.isHighlight ? <Badge variant="brand">Zero shot CQR</Badge> : null}
          {r.category === 'Uncalibrated anchor' ? <Badge variant="default">Anchor</Badge> : null}
        </div>
      ),
    },
    {
      key: 'alpha',
      header: 'Alpha',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums text-[var(--ink-muted)]">
          {r.alpha !== null ? formatNumber(r.alpha, 3) : 'n/a'}
        </span>
      ),
    },
    {
      key: 'preempted',
      header: 'Preempted',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.preemptedText}</span>,
    },
    {
      key: 'rate',
      header: 'Rate',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.isHighlight ? 'text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatPercent(r.rate, 1)}
        </span>
      ),
    },
    {
      key: 'lead',
      header: 'Mean lead',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.meanLeadMin !== null ? `${formatNumber(r.meanLeadMin, 1)} min` : 'n/a'}
        </span>
      ),
    },
    {
      key: 'avoided',
      header: 'Avoided exp.',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.avoidedMin !== null ? `${formatInteger(r.avoidedMin)} min` : 'n/a'}
        </span>
      ),
    },
    {
      key: 'overhead',
      header: 'Duty overhead',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.dutyOverheadH !== null ? `${formatSigned(r.dutyOverheadH, 2)} h/d` : 'n/a'}
        </span>
      ),
    },
    {
      key: 'fa',
      header: 'False alerts/d',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.faPerDay, 2)}</span>
      ),
    },
  ];

  const cqrColumns: DataTableColumn<CqrCoverageRow>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => (
        <span className="font-medium text-[var(--ink-primary)]">{r.modelLabel}</span>
      ),
    },
    {
      key: 'target',
      header: 'Target',
      align: 'right',
      render: (r) => <Badge variant="default">{r.target}</Badge>,
    },
    {
      key: 'rawCov',
      header: 'Raw coverage',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.rawCov, 2)}</span>,
    },
    {
      key: 'cqrCov',
      header: 'CQR coverage',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums text-[var(--teal-text)]">
          {formatPercent(r.cqrCov, 2)}
        </span>
      ),
    },
    {
      key: 'rawWidth',
      header: 'Raw width (mg/L)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.rawWidth, 3)}</span>,
    },
    {
      key: 'cqrWidth',
      header: 'CQR width (mg/L)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.cqrWidth, 3)}</span>,
    },
    {
      key: 'delta',
      header: 'Width change',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums text-[var(--teal-text)]">
          {`${formatSigned(r.widthPctChange, 1)}%`}
        </span>
      ),
    },
  ];

  const embargo = data.embargo_audit;

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Sliders className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Split CQR and proactive trigger frontier.
            </h3>
            <Badge variant="new">Offline replay</Badge>
            <Badge variant="success">Zero test peeking</Badge>
          </div>
          <p className="text-[12.5px] text-[var(--ink-muted)] tabular-nums">
            {`Preore 20 min (${formatNumber(activeBlock.threshold_mg_l, 2)} mg/L, ${formatInteger(activeBlock.test_episodes_total)} test episodes, ${data.valve_ramp_min ?? 20} min valve ramp). Embargo verified: ${formatInteger(embargo?.embargo_dropped_rows)} val rows dropped, ${formatInteger(embargo?.origin_overlap_count ?? 0)} overlapping origins.`}
          </p>
        </div>

        <Tabs
          variant="pill"
          activeId={selectedThr}
          onChange={setSelectedThr}
          items={thresholdKeys.map((k) => ({
            id: k,
            label:
              k === 'dev_val_p10'
                ? 'dev val p10 (9.63 mg/L)'
                : 'operational 8.5 mg/L',
          }))}
        />
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            T1 28M CQR (val budget 1.0 FA/d)
          </p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {formatPercent(t128mBudget10?.test_preemption_rate, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(t128mBudget10?.test_false_alerts_per_day, 2)} FA/d, alpha ${formatNumber(t128mBudget10?.alpha, 3)}`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            T1 28M CQR (val budget 1.5 FA/d)
          </p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {formatPercent(t128mBudget15?.test_preemption_rate, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(t128mBudget15?.test_false_alerts_per_day, 2)} FA/d, alpha ${formatNumber(t128mBudget15?.alpha, 3)}`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            Raw T1 28M median anchor
          </p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatPercent(medianAnchor?.preemption_rate, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(medianAnchor?.false_alerts_per_day, 2)} FA/d uncalibrated`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">
            Raw T1 28M q10 anchor
          </p>
          <p className="mt-1 text-[24px] font-medium text-[var(--error-text)] tabular-nums">
            {formatPercent(q10Anchor?.preemption_rate, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(q10Anchor?.false_alerts_per_day, 2)} FA/d (${formatNumber(q10Anchor?.duty_overhead_hours_per_day, 2)} h/d)`}
          </p>
        </div>
      </div>

      <Alert variant="info" title="Honest blend finding: pure zero shot T1 28M beats AquaPatch blend on test.">
        {`Mean test MAE across all five horizons (20 to 180 min): standalone T1 28M ${formatNumber(ref28Mae, 4)} mg/L versus val weighted Blend T1 28M plus AquaPatch ${formatNumber(blend28Mae, 4)} mg/L and standalone AquaPatch ${formatNumber(refAquaMae, 4)} mg/L. Because AquaPatch used val for early stopping, fitting convex weights on calm val overweighted AquaPatch relative to the tougher test period. Keep standalone zero shot T1 28M CQR as the primary forecaster and trigger model.`}
      </Alert>

      <div className="space-y-2.5">
        <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
          Pareto frontier on untouched test.
        </h4>
        <DataTable
          columns={paretoColumns}
          rows={paretoRows}
          emptyMessage="No conformal Pareto rows available."
        />
        <p className="text-[12px] text-[var(--ink-muted)]">
          Offline historical replay only (is_offline_replay: true). Not closed loop physical validation. Every offset and false alert budget threshold was fitted strictly on embargoed val.
        </p>
      </div>

      <div className="space-y-2.5">
        <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
          Two sided split CQR coverage and interval width (5 horizon mean).
        </h4>
        <DataTable
          columns={cqrColumns}
          rows={cqrRows}
          emptyMessage="No split CQR coverage rows available."
        />
      </div>

      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
        <FigureFrame
          src={figureUrl('conformal_pareto.png')}
          alt="Offline proactive trigger Pareto frontier comparing preemption rate against false alerts per day"
          caption="Preore 20 min offline proactive trigger Pareto frontier showing T1 28M CQR operating points relative to raw median and raw q10 anchors."
        />
        <FigureFrame
          src={figureUrl('conformal_coverage.png')}
          alt="Split CQR empirical coverage and mean interval width across five Preore horizons"
          caption="Two sided 80% and 90% empirical coverage and mean interval width before and after split CQR calibration fitted strictly on embargoed val."
        />
      </div>
    </Card>
  );
}

interface YoloGenRow {
  id: string;
  generation: string;
  isV2: boolean;
  precision50: number;
  recall50: number;
  f150: number;
  recall25: number | null;
  mae: number;
  bias: number;
  largeRecall: number | null;
  occludedRecall: number | null;
  latencyMs: number | null;
}

export interface YoloV2ProgressionCardProps {
  data: YoloV2Data | null;
  figureUrl: (name: string) => string;
}

export function YoloV2ProgressionCard({ data, figureUrl }: YoloV2ProgressionCardProps) {
  const genRows = useMemo<YoloGenRow[]>(() => {
    const comp = data?.held_out_ts_train_comparison ?? {};
    const specs: Array<{ key: string; label: string; isV2: boolean }> = [
      { key: 'v0_classical_opencv_kalman', label: 'v0 OpenCV plus Kalman', isV2: false },
      { key: 'v1_yolov8n_cs_train_bytetrack', label: 'v1 YOLOv8n (CS train)', isV2: false },
      { key: 'v2_yolov8n_multisource_bytetrack', label: 'v2 YOLOv8n (Multi source)', isV2: true },
    ];
    const rows: YoloGenRow[] = [];
    for (const s of specs) {
      const m: YoloV2GenMetrics | undefined = comp[s.key];
      if (!m) continue;
      rows.push({
        id: s.key,
        generation: s.label,
        isV2: s.isV2,
        precision50: m.precision_50,
        recall50: m.recall_50,
        f150: m.f1_50,
        recall25: m.recall_25 ?? null,
        mae: m.visible_count_mae,
        bias: m.visible_count_bias,
        largeRecall: m.large_salmon_recall_50 ?? null,
        occludedRecall: m.occluded_salmon_recall_50 ?? null,
        latencyMs: m.latency_ms_per_frame ?? null,
      });
    }
    return rows;
  }, [data?.held_out_ts_train_comparison]);

  const sourceRows = useMemo<Array<YoloV2SourceAudit & { id: string }>>(() => {
    return (data?.dataset_audit?.sources ?? []).map((src) => ({ ...src, id: src.source_id }));
  }, [data?.dataset_audit?.sources]);

  if (!data) {
    return (
      <EmptyState
        title="YOLOv8n v2 benchmark not exported yet."
        description="Run src.vision.train_eval_yolo_v2 and export_web_data to load the three generation comparison on untouched TS train."
        icon={<Sparkles className="h-5 w-5" />}
      />
    );
  }

  const split = data.dataset_audit?.dataset_split;
  const totalFrames = (split?.train_images ?? 0) + (split?.val_images ?? 0);
  const totalBoxes = (split?.train_boxes ?? 0) + (split?.val_boxes ?? 0);
  const v2 = data.held_out_ts_train_comparison?.v2_yolov8n_multisource_bytetrack;
  const v1 = data.held_out_ts_train_comparison?.v1_yolov8n_cs_train_bytetrack;
  const maeCutPct =
    v1 && v2 && v1.visible_count_mae > 0
      ? ((v1.visible_count_mae - v2.visible_count_mae) / v1.visible_count_mae) * 100
      : null;
  const precDeltaPp =
    v1 && v2 ? (v2.precision_50 - v1.precision_50) * 100 : null;
  const leakageViolations = data.dataset_audit?.ts_train_leakage_violations_in_built_dataset ?? 0;

  const genColumns: DataTableColumn<YoloGenRow>[] = [
    {
      key: 'gen',
      header: 'Generation (TS train, 8 frames)',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span
            className={
              r.isV2 ? 'font-medium text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'
            }
          >
            {r.generation}
          </span>
          {r.isV2 ? <Badge variant="brand">Multi source</Badge> : null}
        </div>
      ),
    },
    {
      key: 'p50',
      header: 'P@0.50',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.precision50, 1)}</span>,
    },
    {
      key: 'r50',
      header: 'R@0.50',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.isV2 ? 'text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatPercent(r.recall50, 1)}
        </span>
      ),
    },
    {
      key: 'f1',
      header: 'F1@0.50',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.isV2 ? 'text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatNumber(r.f150, 4)}
        </span>
      ),
    },
    {
      key: 'r25',
      header: 'R@0.25',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.recall25, 1)}</span>,
    },
    {
      key: 'mae',
      header: 'Count MAE',
      align: 'right',
      render: (r) => <span className="font-mono font-medium tabular-nums">{formatNumber(r.mae, 2)}</span>,
    },
    {
      key: 'bias',
      header: 'Count bias',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatSigned(r.bias, 2)}</span>,
    },
    {
      key: 'occl',
      header: 'Occl. recall',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.occludedRecall, 1)}</span>,
    },
    {
      key: 'lat',
      header: 'ms/frame',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.latencyMs, 1)}</span>,
    },
  ];

  const sourceColumns: DataTableColumn<YoloV2SourceAudit & { id: string }>[] = [
    {
      key: 'source',
      header: 'Training source',
      render: (r) => (
        <span className="font-medium text-[var(--ink-primary)]">
          {SOURCE_LABELS[r.source_id] ?? r.source_id}
        </span>
      ),
    },
    {
      key: 'frames',
      header: 'Kept frames',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatInteger(r.kept_images)}</span>,
    },
    {
      key: 'boxes',
      header: 'Kept boxes',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatInteger(r.kept_boxes)}</span>,
    },
    {
      key: 'leak',
      header: 'TS train hits',
      align: 'right',
      render: (r) => (
        <Badge variant={r.excluded_ts_train_leakage_count === 0 ? 'success' : 'error'}>
          {formatInteger(r.excluded_ts_train_leakage_count)}
        </Badge>
      ),
    },
  ];

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[var(--teal-text)]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Multi source YOLOv8n v2 progression.
            </h3>
            <Badge variant={leakageViolations === 0 ? 'success' : 'error'}>
              {`Zero TS train leakage (${leakageViolations}/${formatInteger(data.zero_leakage_verified_images_checked)})`}
            </Badge>
          </div>
          <p className="text-[12.5px] text-[var(--ink-muted)] tabular-nums">
            {`${formatInteger(totalFrames)} annotated frames (${formatInteger(totalBoxes)} boxes, ${formatInteger(split?.extra_kept_boxes_beyond_cs_train)} beyond CS train). Split: ${formatInteger(split?.train_images)} train / ${formatInteger(split?.val_images)} internal val; confidence ${formatNumber(data.yolo_v2_detector_config?.conf_threshold, 2)} tuned strictly on internal val.`}
          </p>
        </div>
        <Badge variant="brand">{`${data.training?.epochs_completed ?? 45} epochs (${data.training?.device ?? 'mps'})`}</Badge>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">v2 cross camera recall</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {formatPercent(v2?.recall_50, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`vs ${formatPercent(v1?.recall_50, 1)} in v1 (IoU 0.50)`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Count MAE cut vs v1</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {maeCutPct !== null ? `${formatSigned(-maeCutPct, 1)}%` : 'n/a'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(v1?.visible_count_mae, 2)} to ${formatNumber(v2?.visible_count_mae, 2)} fish/frame`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Dataset expansion</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatInteger(totalBoxes)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`boxes across ${formatInteger(totalFrames)} frames (6 sources)`}
          </p>
        </div>

        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Precision trade off</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--error-text)] tabular-nums">
            {precDeltaPp !== null ? `${formatSigned(precDeltaPp, 1)} pp` : 'n/a'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`Bias ${formatSigned(v2?.visible_count_bias, 2)} (${formatInteger(v2?.total_pred_boxes)} vs ${formatInteger(v2?.total_gt_boxes)} GT)`}
          </p>
        </div>
      </div>

      <Alert variant="warning" title="Honest trade off: recall surged, precision fell, and v2 now overcounts.">
        {`On untouched TS train (8 frames, 679 GT boxes, single session without CIs), v2 drops precision by ${precDeltaPp !== null ? formatNumber(Math.abs(precDeltaPp), 1) : '9.9'} percentage points (0.6448 to 0.5455) and flips count bias from ${formatSigned(v1?.visible_count_bias, 2)} to ${formatSigned(v2?.visible_count_bias, 2)} fish per frame (770 predicted boxes vs 679 GT). Small distant fish recall stayed unchanged at 0.1729, and IDF1 remains null because ground truth lacks persistent cross frame track IDs.`}
      </Alert>

      <div className="space-y-2.5">
        <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
          Three generation comparison on untouched TS train.
        </h4>
        <DataTable
          columns={genColumns}
          rows={genRows}
          emptyMessage="No three generation detector comparison rows available."
        />
      </div>

      <div className="space-y-2.5">
        <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
          Expanded multi source dataset breakdown (zero TS train overlap).
        </h4>
        <DataTable
          columns={sourceColumns}
          rows={sourceRows}
          emptyMessage="No source audit rows available."
        />
      </div>

      <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-2">
        <FigureFrame
          src={figureUrl('yolo_v2_progression.png')}
          alt="Three generation bar chart comparing v0 OpenCV, v1 CS train, and v2 multi source YOLOv8n on untouched TS train"
          caption="Precision, recall, F1, size stratified recall, and count MAE across v0, v1, and v2 on untouched cross camera TS train."
        />
        <FigureFrame
          src={figureUrl('yolo_v2_ts_annotated.png')}
          alt="Untouched TS train frame 1030 comparing ground truth boxes against v1 and v2 YOLOv8n detections"
          caption="Single frame inspection on untouched TS train frame 1030 illustrating aggregate gains alongside honest per frame variance."
        />
      </div>
    </Card>
  );
}
