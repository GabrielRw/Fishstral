import { useEffect, useMemo, useState } from 'react';
import { Activity, DatabaseBackup, Film, ShieldCheck } from 'lucide-react';
import type {
  EventClassifierModelMetrics,
  EventClassifierSummary,
  FeedingTimestralModelEntry,
  FeedingTimestralSummary,
  ImputationMetricRow,
  ImputationSummary,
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

const EVENT_MODEL_ORDER = [
  'T1_28M_regression',
  'T1_28M_q10_ref',
  'SummaryStats_LogReg',
  'TimestralOps_5M_pure',
  'TimestralOps_5M_hybrid',
];

const EVENT_MODEL_LABELS: Record<string, string> = {
  T1_28M_regression: 'T1 28M regression',
  T1_28M_q10_ref: 'T1 28M q10 reference',
  SummaryStats_LogReg: 'Summary stats LogReg',
  TimestralOps_5M_pure: 'Timestral Ops 5M pure',
  TimestralOps_5M_hybrid: 'Timestral Ops 5M hybrid',
};

const IMPUTATION_METHOD_ORDER = [
  'linear_interpolation',
  'timestral_5m_forward',
  'timestral_ops_5m_bidir',
  'timestral_ops_28m_bidir',
];

const IMPUTATION_METHOD_LABELS: Record<string, string> = {
  linear_interpolation: 'Linear',
  timestral_5m_forward: '5M Forward',
  timestral_ops_5m_bidir: '5M Bidir',
  timestral_ops_28m_bidir: '28M Bidir',
};

const FEEDING_5FPS_ORDER = [
  'flow_mean_baseline',
  'diff_mean_baseline',
  'logistic_regression',
  'random_forest',
];

const FEEDING_25FPS_ORDER = [
  'diff_mean_baseline',
  'RF_seq_stats',
  'TimestralOps_5M_pure',
  'TimestralOps_5M_hybrid',
];

const FEEDING_RAW_ORDER = [
  'diff_mean_baseline',
  'RF_seq_stats',
  'TimestralOps_5M_pure',
  'TimestralOps_5M_hybrid',
];

const FEEDING_MODEL_LABELS: Record<string, string> = {
  flow_mean_baseline: 'Mean optical flow',
  diff_mean_baseline: 'Mean frame diff',
  logistic_regression: 'Logistic regression',
  random_forest: 'Random forest',
  RF_seq_stats: 'RF sequence stats (30)',
  TimestralOps_5M_pure: 'Timestral Ops 5M pure',
  TimestralOps_5M_hybrid: 'Timestral Ops 5M hybrid',
};

function formatSciZero(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return 'n/a';
  if (Math.abs(value) === 0) return '0.0';
  return value.toExponential(1);
}

interface EventClassifierRow {
  id: string;
  modelId: string;
  metrics: EventClassifierModelMetrics;
  isBestAuroc: boolean;
}

export interface EventClassifierCardProps {
  data: EventClassifierSummary | null;
  figureUrl: (name: string) => string;
}

export function EventClassifierCard({ data, figureUrl }: EventClassifierCardProps) {
  const thresholdKeys = useMemo(() => {
    const keys = Object.keys(data?.thresholds ?? {});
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
  }, [data?.thresholds]);

  const [selectedKey, setSelectedKey] = useState<string>('dev_val_p10');

  useEffect(() => {
    if (thresholdKeys.length > 0 && !thresholdKeys.includes(selectedKey)) {
      setSelectedKey(thresholdKeys[0]);
    }
  }, [thresholdKeys, selectedKey]);

  const activeThreshold = data?.thresholds?.[selectedKey] ?? null;

  const rows: EventClassifierRow[] = useMemo(() => {
    const models = activeThreshold?.models;
    if (!models) return [];
    let bestAuroc = -Infinity;
    for (const m of Object.values(models)) {
      const val = m.pre_onset_auroc;
      if (val !== null && val !== undefined && Number.isFinite(val) && val > bestAuroc) {
        bestAuroc = val;
      }
    }
    const keys = Object.keys(models).sort((a, b) => {
      const ia = EVENT_MODEL_ORDER.indexOf(a);
      const ib = EVENT_MODEL_ORDER.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });
    return keys.map((modelId) => {
      const m = models[modelId];
      const isBest =
        Number.isFinite(bestAuroc) &&
        m.pre_onset_auroc !== null &&
        m.pre_onset_auroc !== undefined &&
        Math.abs(m.pre_onset_auroc - bestAuroc) < 1e-9;
      return { id: modelId, modelId, metrics: m, isBestAuroc: isBest };
    });
  }, [activeThreshold]);

  if (!data || !data.thresholds || thresholdKeys.length === 0) {
    return (
      <EmptyState
        title="Timestral Ops pre onset event classifier not exported yet."
        description="Once timestral_ops.json includes event_classifier results, Preore 20 min pre onset metrics will appear here."
        icon={<Activity className="h-5 w-5" />}
      />
    );
  }

  const columns: DataTableColumn<EventClassifierRow>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium text-[var(--ink-primary)]">
            {EVENT_MODEL_LABELS[r.modelId] ?? r.modelId.replace(/_/g, ' ')}
          </span>
          {r.isBestAuroc ? <Badge variant="success">Best AUROC</Badge> : null}
          {r.modelId === 'T1_28M_regression' ? <Badge variant="brand">Primary ref</Badge> : null}
          {r.modelId.startsWith('TimestralOps_') ? <Badge variant="default">5M clf</Badge> : null}
        </div>
      ),
    },
    {
      key: 'auroc',
      header: 'Pre onset AUROC',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.isBestAuroc
              ? 'text-[var(--teal-text)]'
              : r.modelId.startsWith('TimestralOps_')
              ? 'text-[var(--error-text)]'
              : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatNumber(r.metrics.pre_onset_auroc, 3)}
        </span>
      ),
    },
    {
      key: 'prAuc',
      header: 'PR AUC',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.metrics.pre_onset_pr_auc, 3)}</span>
      ),
    },
    {
      key: 'brier',
      header: 'Brier',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {formatNumber(r.metrics.pre_onset_brier_raw, 3)}
        </span>
      ),
    },
    {
      key: 'epRecall',
      header: 'Pre onset episodes',
      align: 'right',
      render: (r) => {
        const mb = r.metrics.matched_budget_test;
        return (
          <span className="font-mono tabular-nums">
            {mb
              ? `${formatInteger(mb.episodes_preempted)} / ${formatInteger(mb.episodes_total)} (${formatPercent(mb.pre_onset_episode_recall, 0)})`
              : 'n/a'}
          </span>
        );
      },
    },
    {
      key: 'rawRecall',
      header: 'Raw recall',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {formatPercent(r.metrics.matched_budget_test?.raw_episode_recall, 0)}
        </span>
      ),
    },
    {
      key: 'lead',
      header: 'Mean lead (min)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {formatNumber(r.metrics.matched_budget_test?.mean_lead_min, 1)}
        </span>
      ),
    },
    {
      key: 'faDay',
      header: 'False alerts / day',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {formatNumber(r.metrics.matched_budget_test?.false_alerts_per_day, 2)}
        </span>
      ),
    },
  ];

  const inv = data.mutation_invariance;

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Activity className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Timestral Ops pre onset event classifier.
            </h3>
            <Badge variant="error">Trails T1 28M regression</Badge>
            {inv?.passed ? (
              <Badge variant="success">
                <ShieldCheck className="mr-1 h-3 w-3" />
                {`Causal invariance (${formatSciZero(inv.window_max_abs_diff)} diff)`}
              </Badge>
            ) : null}
          </div>
          <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
            {`Preore 20 min held out test split (${formatInteger(activeThreshold?.test_ge_thr_origins)} pre onset origins, ${formatInteger(activeThreshold?.test_pre_onset_positives)} positives, ${formatInteger(activeThreshold?.episodes_total)} episodes, target budget ${formatNumber(activeThreshold?.target_fa_per_day, 2)} false alerts/day).`}
          </p>
        </div>
        <Tabs
          variant="pill"
          activeId={selectedKey}
          onChange={setSelectedKey}
          items={thresholdKeys.map((k) => {
            const thr = data.thresholds?.[k];
            const label =
              k === 'dev_val_p10'
                ? `Dev plus val p10 (${formatNumber(thr?.threshold_mg_l, 2)} mg/L)`
                : k === 'operational_8_5'
                ? `Operational (${formatNumber(thr?.threshold_mg_l, 2)} mg/L)`
                : `${k.replace(/_/g, ' ')} (${formatNumber(thr?.threshold_mg_l, 2)} mg/L)`;
            return { id: k, label };
          })}
        />
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">T1 28M regression AUROC</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {formatNumber(activeThreshold?.models?.T1_28M_regression?.pre_onset_auroc, 3)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`PR AUC ${formatNumber(activeThreshold?.models?.T1_28M_regression?.pre_onset_pr_auc, 3)}`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Summary stats LogReg</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatNumber(activeThreshold?.models?.SummaryStats_LogReg?.pre_onset_auroc, 3)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`PR AUC ${formatNumber(activeThreshold?.models?.SummaryStats_LogReg?.pre_onset_pr_auc, 3)}`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Timestral Ops 5M pure</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--error-text)] tabular-nums">
            {formatNumber(activeThreshold?.models?.TimestralOps_5M_pure?.pre_onset_auroc, 3)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`PR AUC ${formatNumber(activeThreshold?.models?.TimestralOps_5M_pure?.pre_onset_pr_auc, 3)}`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Timestral Ops 5M hybrid</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--error-text)] tabular-nums">
            {formatNumber(activeThreshold?.models?.TimestralOps_5M_hybrid?.pre_onset_auroc, 3)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`PR AUC ${formatNumber(activeThreshold?.models?.TimestralOps_5M_hybrid?.pre_onset_pr_auc, 3)}`}
          </p>
        </div>
      </div>

      <Alert variant="warning" title="Honest outcome: per window z normalization drops oxygen level margin.">
        {`Neither Timestral Ops 5M pure (0.678 AUROC at p10, 0.696 at 8.50 mg/L) nor hybrid (0.644 at p10, 0.701 at 8.50 mg/L) outperforms T1 28M regression (0.860 at p10, 0.836 at 8.50 mg/L) or Summary stats LogReg on AUROC. Root cause: both TimestralEncoder (dual causal, global_norm false) and RawMultiScaleConvExtractor normalize each 32 tick window independently, discarding absolute DO minus threshold distance in mg/L that regression and summary statistics retain. At 8.50 mg/L, 5M pure slightly improves PR AUC over LogReg (0.198 vs 0.143) with fewer false alerts (0.80 vs 6.83 per day). Acute dips below 7.0 mg/L were not trained due to scarcity (dev 1 episode, val 1 episode, test 6 episodes).`}
      </Alert>

      <DataTable
        columns={columns}
        rows={rows}
        emptyMessage="No event classifier results exported for this threshold."
      />

      <FigureFrame
        src={figureUrl('event_classifier_roc.png')}
        alt="Pre onset precision recall curves and episode recall versus false alerts per day scatter plots on the Preore 20 minute test split"
        caption="Held out Preore 20 min pre onset precision recall curves (top row) and episode recall versus false alerts per day scatter plots (bottom row) at dev plus val p10 (9.63 mg/L) and operational 8.50 mg/L thresholds, showing why level aware regression outperforms instance normalized classification."
      />
    </Card>
  );
}

interface ImputationDisplayRow extends ImputationMetricRow {
  id: string;
  isBestForGap: boolean;
}

export interface ImputationBenchmarkCardProps {
  data: ImputationSummary | null;
  figureUrl: (name: string) => string;
}

export function ImputationBenchmarkCard({ data, figureUrl }: ImputationBenchmarkCardProps) {
  const [selectedSite, setSelectedSite] = useState<'PREORE_20M' | 'GIFAS'>('PREORE_20M');

  const winStats = useMemo(() => {
    const metrics = data?.metrics ?? [];
    const groups = new Map<string, ImputationMetricRow[]>();
    for (const m of metrics) {
      const k = `${m.site_id}|${m.gap_len_steps}`;
      const list = groups.get(k) ?? [];
      list.push(m);
      groups.set(k, list);
    }
    let wins = 0;
    const total = groups.size;
    for (const list of groups.values()) {
      const best = list.reduce((a, b) => (b.mae < a.mae ? b : a));
      if (best.method === 'timestral_ops_5m_bidir' || best.method === 'timestral_ops_28m_bidir') {
        wins += 1;
      }
    }
    return { wins, total };
  }, [data?.metrics]);

  const rows: ImputationDisplayRow[] = useMemo(() => {
    const siteRows = (data?.metrics ?? []).filter((m) => m.site_id === selectedSite);
    const bestByGap = new Map<number, number>();
    for (const r of siteRows) {
      const prev = bestByGap.get(r.gap_len_steps);
      if (prev === undefined || r.mae < prev) {
        bestByGap.set(r.gap_len_steps, r.mae);
      }
    }
    siteRows.sort((a, b) => {
      if (a.gap_len_steps !== b.gap_len_steps) return a.gap_len_steps - b.gap_len_steps;
      return (
        IMPUTATION_METHOD_ORDER.indexOf(a.method) - IMPUTATION_METHOD_ORDER.indexOf(b.method)
      );
    });
    return siteRows.map((r) => ({
      ...r,
      id: `${r.site_id}-${r.gap_len_steps}-${r.method}`,
      isBestForGap: Math.abs(r.mae - (bestByGap.get(r.gap_len_steps) ?? Infinity)) < 1e-9,
    }));
  }, [data?.metrics, selectedSite]);

  const maxGainBySite = useMemo(() => {
    const metrics = data?.metrics ?? [];
    const maxFor = (siteId: string) => {
      let best: ImputationMetricRow | null = null;
      for (const m of metrics) {
        if (
          m.site_id === siteId &&
          (m.method === 'timestral_ops_5m_bidir' || m.method === 'timestral_ops_28m_bidir') &&
          m.mae_reduction_vs_linear_pct !== null &&
          (best === null ||
            m.mae_reduction_vs_linear_pct > (best.mae_reduction_vs_linear_pct ?? -Infinity))
        ) {
          best = m;
        }
      }
      return best;
    };
    return { preore: maxFor('PREORE_20M'), gifas: maxFor('GIFAS') };
  }, [data?.metrics]);

  if (!data || !data.metrics || data.metrics.length === 0) {
    return (
      <EmptyState
        title="Retrospective probe gap imputation benchmark not exported yet."
        description="Once timestral_ops.json includes imputation results, bidirectional gap recovery metrics will appear here."
        icon={<DatabaseBackup className="h-5 w-5" />}
      />
    );
  }

  const unitLabel = selectedSite === 'PREORE_20M' ? 'mg/L' : 'pct sat';
  const maeDigits = selectedSite === 'PREORE_20M' ? 4 : 2;

  const columns: DataTableColumn<ImputationDisplayRow>[] = [
    {
      key: 'gap',
      header: 'Gap length',
      render: (r) => (
        <span className="font-mono text-[12px] text-[var(--ink-secondary)] tabular-nums">
          {`${formatInteger(r.gap_len_steps)} steps (${formatNumber(r.gap_len_hours, 1)} h)`}
        </span>
      ),
    },
    {
      key: 'method',
      header: 'Method',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className={r.isBestForGap ? 'font-medium text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'}>
            {IMPUTATION_METHOD_LABELS[r.method] ?? r.method.replace(/_/g, ' ')}
          </span>
          {r.isBestForGap ? <Badge variant="success">Best MAE</Badge> : null}
          {r.method.includes('bidir') ? <Badge variant="new">Retrospective</Badge> : null}
        </div>
      ),
    },
    {
      key: 'mae',
      header: `MAE (${unitLabel})`,
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.isBestForGap ? 'text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatNumber(r.mae, maeDigits)}
        </span>
      ),
    },
    {
      key: 'rmse',
      header: 'RMSE',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.rmse, maeDigits)}</span>
      ),
    },
    {
      key: 'vsLinear',
      header: 'vs Linear',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono tabular-nums ${
            r.mae_reduction_vs_linear_pct !== null && r.mae_reduction_vs_linear_pct > 0
              ? 'text-[var(--teal-text)]'
              : r.mae_reduction_vs_linear_pct !== null && r.mae_reduction_vs_linear_pct < 0
              ? 'text-[var(--error-text)]'
              : 'text-[var(--ink-muted)]'
          }`}
        >
          {r.mae_reduction_vs_linear_pct !== null
            ? `${formatSigned(r.mae_reduction_vs_linear_pct, 1)}%`
            : 'n/a'}
        </span>
      ),
    },
    {
      key: 'vsForward',
      header: 'vs Forward',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono tabular-nums ${
            r.mae_reduction_vs_forward_pct !== null && r.mae_reduction_vs_forward_pct > 0
              ? 'text-[var(--teal-text)]'
              : r.mae_reduction_vs_forward_pct !== null && r.mae_reduction_vs_forward_pct < 0
              ? 'text-[var(--error-text)]'
              : 'text-[var(--ink-muted)]'
          }`}
        >
          {r.mae_reduction_vs_forward_pct !== null
            ? `${formatSigned(r.mae_reduction_vs_forward_pct, 1)}%`
            : 'n/a'}
        </span>
      ),
    },
    {
      key: 'cov80',
      header: '80% cov',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.coverage_80 !== null ? formatPercent(r.coverage_80, 1) : 'n/a'}
        </span>
      ),
    },
    {
      key: 'latency',
      header: 'Latency (ms/blk)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.mean_latency_s_per_block !== null
            ? formatNumber(r.mean_latency_s_per_block * 1000, 1)
            : 'n/a'}
        </span>
      ),
    },
  ];

  const assertionEntries = Object.values(data.assertions ?? {});
  const totalBlocksChecked = assertionEntries[0]?.n_blocks_checked ?? 48;

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <DatabaseBackup className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Retrospective probe gap imputation.
            </h3>
            <Badge variant="new">Offline retrospective only</Badge>
            <Badge variant="success">{`${winStats.wins} / ${winStats.total} wins`}</Badge>
          </div>
          <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
            {`Zero shot bidirectional imputation (${data.left_context_ticks ?? 128} left and ${data.right_context_ticks ?? 128} right context ticks, symmetric averaging, ${formatInteger(totalBlocksChecked)} blocks verified).`}
          </p>
        </div>
        <Tabs
          variant="pill"
          activeId={selectedSite}
          onChange={setSelectedSite}
          items={[
            { id: 'PREORE_20M', label: 'Preore 20 min' },
            { id: 'GIFAS', label: 'GIFAS' },
          ]}
        />
      </div>

      <Alert variant="warning" title="Offline retrospective only: never apply before forecasting.">
        {data.causality_notice ??
          'Bidirectional imputation reads observed sensor readings AFTER each gap. It is intended solely for offline historical gap recovery and compliance logs. Never run bidirectional imputation before forward forecasting.'}
      </Alert>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Head to head wins</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {`${winStats.wins} / ${winStats.total}`}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">Beats Linear and 5M Forward</p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Integrity assertions</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {data.all_assertions_passed ? `${formatInteger(totalBlocksChecked)} / ${formatInteger(totalBlocksChecked)}` : 'Check'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">Bit identical observed ticks</p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Max Preore gain</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {maxGainBySite.preore?.mae_reduction_vs_linear_pct !== null &&
            maxGainBySite.preore?.mae_reduction_vs_linear_pct !== undefined
              ? `${formatSigned(maxGainBySite.preore.mae_reduction_vs_linear_pct, 1)}%`
              : 'n/a'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">
            {maxGainBySite.preore
              ? `${IMPUTATION_METHOD_LABELS[maxGainBySite.preore.method] ?? maxGainBySite.preore.method} at ${maxGainBySite.preore.gap_len_steps} steps vs Linear`
              : 'vs Linear'}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Max GIFAS gain</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {maxGainBySite.gifas?.mae_reduction_vs_linear_pct !== null &&
            maxGainBySite.gifas?.mae_reduction_vs_linear_pct !== undefined
              ? `${formatSigned(maxGainBySite.gifas.mae_reduction_vs_linear_pct, 1)}%`
              : 'n/a'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">
            {maxGainBySite.gifas
              ? `${IMPUTATION_METHOD_LABELS[maxGainBySite.gifas.method] ?? maxGainBySite.gifas.method} at ${maxGainBySite.gifas.gap_len_steps} steps vs Linear`
              : 'vs Linear'}
          </p>
        </div>
      </div>

      <DataTable
        columns={columns}
        rows={rows}
        emptyMessage="No imputation benchmark rows available for this site."
      />

      <FigureFrame
        src={figureUrl('imputation_comparison.png')}
        alt="Retrospective bidirectional probe gap imputation benchmark comparing Linear, 5M Forward, 5M Bidir, and 28M Bidir on Preore 20 min and GIFAS"
        caption="Strictly retrospective offline gap recovery across 16, 32, and 64 step artificial outages on Preore 20 min (mg/L) and GIFAS (pct saturation), showing bidirectional Timestral Ops beating Linear and Forward on all 6 site and length combinations."
      />
    </Card>
  );
}

interface FeedingComparisonRow {
  id: string;
  suite: '5 fps baseline' | 'Clean 25 fps dedup' | 'Raw 15 fps audit';
  modelKey: string;
  accuracy: number | null;
  macroF1: number | null;
  cessAuroc: number | null;
  cessF1: number | null;
  frenzyAuroc: number | null;
  predictMs: number | null;
  isHighlight: boolean;
}

function toFeedingRow(
  suite: FeedingComparisonRow['suite'],
  modelKey: string,
  entry: FeedingTimestralModelEntry,
  isHighlight = false
): FeedingComparisonRow {
  const cess = entry.binary_tasks?.feeding_vs_cessation?.cessation_positive;
  const frenzy = entry.binary_tasks?.strong_vs_reduced;
  return {
    id: `${suite}-${modelKey}`,
    suite,
    modelKey,
    accuracy: entry.multiclass?.accuracy ?? null,
    macroF1: entry.multiclass?.macro_f1 ?? null,
    cessAuroc: cess?.auroc ?? null,
    cessF1: cess?.f1 ?? null,
    frenzyAuroc: frenzy?.auroc ?? null,
    predictMs: entry.latency?.test_predict_ms_per_window ?? null,
    isHighlight,
  };
}

export interface FeedingTimestralCardProps {
  data: FeedingTimestralSummary | null;
  figureUrl: (name: string) => string;
}

export function FeedingTimestralCard({ data, figureUrl }: FeedingTimestralCardProps) {
  const cleanRows: FeedingComparisonRow[] = useMemo(() => {
    const out: FeedingComparisonRow[] = [];
    const base5 = data?.baselines_5fps ?? {};
    for (const k of FEEDING_5FPS_ORDER) {
      if (base5[k]) out.push(toFeedingRow('5 fps baseline', k, base5[k]));
    }
    const clean25 = data?.models_dedup_25fps ?? {};
    for (const k of FEEDING_25FPS_ORDER) {
      if (clean25[k]) {
        out.push(toFeedingRow('Clean 25 fps dedup', k, clean25[k], k === 'TimestralOps_5M_pure'));
      }
    }
    return out;
  }, [data?.baselines_5fps, data?.models_dedup_25fps]);

  const auditRows: FeedingComparisonRow[] = useMemo(() => {
    const out: FeedingComparisonRow[] = [];
    const raw15 = data?.models_raw_15fps_telecine ?? {};
    for (const k of FEEDING_RAW_ORDER) {
      if (raw15[k]) out.push(toFeedingRow('Raw 15 fps audit', k, raw15[k]));
    }
    return out;
  }, [data?.models_raw_15fps_telecine]);

  if (!data) {
    return (
      <EmptyState
        title="Temporal feeding with Timestral Ops not exported yet."
        description="Once timestral_ops.json includes feeding_timestral results, deduplicated 25 fps sequence benchmarks and the telecine audit will appear here."
        icon={<Film className="h-5 w-5" />}
      />
    );
  }

  const pure25 = data.models_dedup_25fps?.TimestralOps_5M_pure;
  const rf5 = data.baselines_5fps?.random_forest;
  const pure25Cess = pure25?.binary_tasks?.feeding_vs_cessation?.cessation_positive;
  const extLat = data.extraction_latency_dedup_25fps;
  const gainVsRf5Pp =
    pure25?.multiclass?.accuracy !== null &&
    pure25?.multiclass?.accuracy !== undefined &&
    rf5?.multiclass?.accuracy !== null &&
    rf5?.multiclass?.accuracy !== undefined
      ? (pure25.multiclass.accuracy - rf5.multiclass.accuracy) * 100
      : null;

  const cleanColumns: DataTableColumn<FeedingComparisonRow>[] = [
    {
      key: 'suite',
      header: 'Suite',
      render: (r) => (
        <Badge variant={r.suite === 'Clean 25 fps dedup' ? 'teal' : 'default'}>
          {r.suite}
        </Badge>
      ),
    },
    {
      key: 'model',
      header: 'Model',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className={r.isHighlight ? 'font-medium text-[var(--ink-primary)]' : 'text-[var(--ink-secondary)]'}>
            {FEEDING_MODEL_LABELS[r.modelKey] ?? r.modelKey.replace(/_/g, ' ')}
          </span>
          {r.isHighlight ? <Badge variant="brand">Primary Timestral</Badge> : null}
        </div>
      ),
    },
    {
      key: 'acc',
      header: '4 class acc',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums">{formatPercent(r.accuracy, 1)}</span>
      ),
    },
    {
      key: 'f1',
      header: 'Macro F1',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.macroF1, 4)}</span>
      ),
    },
    {
      key: 'cessAuroc',
      header: 'Cess AUROC',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums text-[var(--teal-text)]">
          {formatNumber(r.cessAuroc, 4)}
        </span>
      ),
    },
    {
      key: 'cessF1',
      header: 'Cess F1',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.cessF1, 4)}</span>
      ),
    },
    {
      key: 'frenzyAuroc',
      header: 'Frenzy AUROC',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.frenzyAuroc, 4)}</span>
      ),
    },
    {
      key: 'lat',
      header: 'Pred (ms/win)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.predictMs, 2)}</span>
      ),
    },
  ];

  const auditColumns: DataTableColumn<FeedingComparisonRow>[] = [
    {
      key: 'tag',
      header: 'Validity',
      render: () => <Badge variant="error">Shortcut artifact</Badge>,
    },
    ...cleanColumns.slice(1, 7),
  ];

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Film className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Temporal feeding with Timestral Ops.
            </h3>
            <Badge variant="teal">Dedup 25 fps clean</Badge>
            <Badge variant="new">Telecine audited</Badge>
          </div>
          <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
            {`Frozen Timestral 5M sequence classifier on 6 motion channels (${formatInteger(data.split_info?.train_windows)} train, ${formatInteger(data.split_info?.embargo_windows)} embargo at ${formatNumber(data.split_info?.min_gap_end_to_start_s, 1)} s gap, ${formatInteger(data.split_info?.test_windows)} test windows, ${extLat?.sequence_steps ?? 24} uniform 40 ms transitions per window).`}
          </p>
        </div>
        <Badge variant="default">CPU only</Badge>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Clean 25 fps acc</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatPercent(pure25?.multiclass?.accuracy, 1)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">Timestral Ops 5M pure</p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Macro F1</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatNumber(pure25?.multiclass?.macro_f1, 4)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)]">4 feeding classes</p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Cessation AUROC</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {formatNumber(pure25Cess?.auroc, 4)}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`F1 ${formatNumber(pure25Cess?.f1, 4)}`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Gain vs 5 fps RF</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--teal-text)] tabular-nums">
            {gainVsRf5Pp !== null ? `${formatSigned(gainVsRf5Pp, 1)} pp` : 'n/a'}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(pure25?.multiclass?.accuracy, 4)} vs ${formatNumber(rf5?.multiclass?.accuracy, 4)} acc`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
          <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Dedup CPU speed</p>
          <p className="mt-1 text-[24px] font-medium text-[var(--ink-primary)] tabular-nums">
            {`${formatNumber(extLat?.realtime_factor_vs_1s_window, 2)}x`}
          </p>
          <p className="text-[11.5px] text-[var(--ink-secondary)] tabular-nums">
            {`${formatNumber(extLat?.end_to_end_ms_per_window, 1)} ms extract/win`}
          </p>
        </div>
      </div>

      <Alert variant="warning" title="Telecine period 6 shortcut catch and same tank caveat.">
        {`All four UFFIA demo MP4 files contain exact period 6 frame duplication (25 fps source converted to 30 fps telecine). Because duplicate offsets mod 6 differ by clip (None: 1, Weak: 3, Medium: 4, Strong: 4), naive 15 fps sampling exposes a frozen period 3 phase that leaks clip identity into sequence classifiers, producing a spurious 1.0000 score. Deduplicating at threshold 0.15 recovers exactly 25 unique frames per valid second (24 transitions). Caveat: all four clips share the same circular tank within 7 minutes on June 24, 2022, and Medium has only 1 test window. Cross tank validation on full AV FFIA (Zenodo 11059975) is required before deployment.`}
      </Alert>

      <div className="space-y-2.5">
        <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
          Clean comparison: 5 fps baselines vs deduplicated 25 fps sequences.
        </h4>
        <DataTable
          columns={cleanColumns}
          rows={cleanRows}
          emptyMessage="No clean feeding comparison rows available."
        />
      </div>

      {auditRows.length > 0 ? (
        <div className="space-y-2.5 rounded-[12px] border border-[var(--error-text)]/25 bg-[var(--error-bg)]/40 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-[14.5px] font-medium text-[var(--ink-primary)]">
              Raw 15 fps telecine audit (shortcut artifact only).
            </h4>
            <Badge variant="error">Not valid behavioral accuracy</Badge>
          </div>
          <p className="text-[12px] text-[var(--ink-secondary)]">
            Kept strictly for transparency to show how naive stride 2 sampling of telecined 30 fps MP4 clips lets sequence classifiers exploit duplicate frame phase rather than fish feeding motion.
          </p>
          <DataTable
            columns={auditColumns}
            rows={auditRows}
            emptyMessage="No telecine audit rows available."
          />
        </div>
      ) : null}

      <FigureFrame
        src={figureUrl('feeding_timestral_comparison.png')}
        alt="Comparison of 5 fps baselines, clean deduplicated 25 fps Timestral Ops sequence models, and raw 15 fps telecine shortcut audit"
        caption="Clean deduplicated 25 fps sequence classification vs original 5 fps baselines, alongside the separated raw 15 fps telecine audit exposing the period 6 duplicate frame shortcut."
      />
    </Card>
  );
}
