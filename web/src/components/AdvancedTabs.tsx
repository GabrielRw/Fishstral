import { useEffect, useMemo, useState, type ReactNode } from 'react';
import {
  Activity,
  BellRing,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Database,
  FileText,
  GitCompareArrows,
  Layers,
  Terminal,
} from 'lucide-react';
import type {
  AuditData,
  ComparisonRow,
  DatasetEntry,
  DatasetId,
  DatasetsIndex,
  EarlyWarningBlock,
  ForecastData,
  ManifestEntry,
  MetricRow,
  MetricsData,
  PilotProtocolData,
  ProvenanceData,
  SummaryData,
  VisionData,
} from '../lib/types';
import {
  formatBytes,
  formatComparisonLabel,
  formatDecimalsForUnit,
  formatInteger,
  formatModelName,
  formatModelShort,
  formatNumber,
  formatPValue,
  formatPercent,
  formatQualityFlag,
  formatSigned,
  formatSubsetName,
  formatThresholdKey,
  formatUnitLabel,
  formatUtcShort,
  formatVerdictLabel,
  formatVerdictReason,
} from '../lib/format';
import {
  Alert,
  Badge,
  Card,
  DataTable,
  ProgressRing,
  SearchInput,
  Select,
  Tabs,
  type DataTableColumn,
  type TabItem,
} from './ui';
import { ForecastChart } from './ForecastChart';
import { WeeklyDeltaChart } from './WeeklyDeltaChart';
import { FigureFrame } from './FigureFrame';
import { VisionLabPanel } from './VisionLabPanel';
import { PilotProtocolPanel } from './PilotProtocolPanel';

export interface AdvancedControlsState {
  showQuantiles: boolean;
  showDepthOverlay: boolean;
  showBaselines: boolean;
  showDelayed: boolean;
  showEarlyWarning: boolean;
}

export interface AdvancedTabsProps {
  activeDatasetId: DatasetId;
  activeDatasetMeta: DatasetEntry | null;
  datasetsIndex: DatasetsIndex | null;
  pilotProtocol: PilotProtocolData | null;
  summary: SummaryData | null;
  metrics: MetricsData | null;
  forecast: ForecastData | null;
  audit: AuditData | null;
  vision: VisionData | null;
  provenance: ProvenanceData | null;
  controls: AdvancedControlsState;
  selectedHorizon: number;
  onSelectHorizon: (h: number) => void;
  figureUrl: (name: string) => string;
}

type AdvancedTabId = 'forecast' | 'audit' | 'vision' | 'decision';
type ManifestGroupFilter = 'all' | 'GIFAS' | 'Trout' | 'Vision';

function verdictBadgeVariant(verdict: string | null | undefined) {
  const lower = (verdict ?? '').toLowerCase();
  if (lower === 'positive') return 'success' as const;
  if (lower === 'negative') return 'error' as const;
  if (lower === 'inconclusive') return 'new' as const;
  return 'default' as const;
}

function renderInlineMarkdown(text: string): ReactNode[] {
  const cleaned = text.replace(/[\u2014\u2013]/g, ', ');
  const tokens = cleaned.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return tokens.map((tok, i) => {
    if (tok.startsWith('**') && tok.endsWith('**') && tok.length > 4) {
      return (
        <strong key={i} className="font-medium text-[var(--ink-primary)]">
          {tok.slice(2, -2)}
        </strong>
      );
    }
    if (tok.startsWith('`') && tok.endsWith('`') && tok.length > 2) {
      return (
        <code
          key={i}
          className="rounded-[4px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-1 py-0.5 font-mono text-[12px] text-[var(--ink-primary)]"
        >
          {tok.slice(1, -1)}
        </code>
      );
    }
    return tok;
  });
}

function SimpleMarkdown({ markdown }: { markdown: string }) {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const blocks: ReactNode[] = [];
  let listItems: string[] = [];
  let listOrdered = false;

  const flushList = (keySuffix: number) => {
    if (listItems.length === 0) return;
    if (listOrdered) {
      blocks.push(
        <ol
          key={`ol-${keySuffix}`}
          className="list-decimal space-y-1 pl-5 text-[13px] leading-relaxed text-[var(--ink-secondary)]"
        >
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInlineMarkdown(item)}</li>
          ))}
        </ol>
      );
    } else {
      blocks.push(
        <ul
          key={`ul-${keySuffix}`}
          className="list-disc space-y-1 pl-5 text-[13px] leading-relaxed text-[var(--ink-secondary)]"
        >
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInlineMarkdown(item)}</li>
          ))}
        </ul>
      );
    }
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushList(idx);
      return;
    }
    if (line.startsWith('### ')) {
      flushList(idx);
      blocks.push(
        <h5 key={idx} className="pt-2 text-[14px] font-medium text-[var(--ink-primary)]">
          {renderInlineMarkdown(line.slice(4))}
        </h5>
      );
      return;
    }
    if (line.startsWith('## ')) {
      flushList(idx);
      blocks.push(
        <h4
          key={idx}
          className="pt-2.5 text-[15px] font-medium tracking-[-0.01em] text-[var(--ink-primary)]"
        >
          {renderInlineMarkdown(line.slice(3))}
        </h4>
      );
      return;
    }
    if (line.startsWith('# ')) {
      flushList(idx);
      blocks.push(
        <h3
          key={idx}
          className="text-[16px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]"
        >
          {renderInlineMarkdown(line.slice(2))}
        </h3>
      );
      return;
    }
    const orderedMatch = line.match(/^\d+\.\s+(.*)$/);
    if (orderedMatch) {
      if (!listOrdered) flushList(idx);
      listOrdered = true;
      listItems.push(orderedMatch[1]);
      return;
    }
    const bulletMatch = line.match(/^[-*]\s+(.*)$/);
    if (bulletMatch) {
      if (listOrdered) flushList(idx);
      listOrdered = false;
      listItems.push(bulletMatch[1]);
      return;
    }
    flushList(idx);
    blocks.push(
      <p key={idx} className="text-[13px] leading-relaxed text-[var(--ink-secondary)]">
        {renderInlineMarkdown(line)}
      </p>
    );
  });
  flushList(lines.length);

  return <div className="space-y-2">{blocks}</div>;
}

interface EarlyWarningRow {
  id: string;
  modelId: string;
  rawRecall: number | null;
  preOnsetRecall: number | null;
  falseAlertsPerDay: number | null;
  leadTimeH: number | null;
  matchedBudgetRecall: number | null;
}

export function AdvancedTabs({
  activeDatasetId,
  activeDatasetMeta,
  datasetsIndex,
  pilotProtocol,
  summary,
  metrics,
  forecast,
  audit,
  vision,
  provenance,
  controls,
  selectedHorizon,
  onSelectHorizon,
  figureUrl,
}: AdvancedTabsProps) {
  const [activeTab, setActiveTab] = useState<AdvancedTabId>('forecast');
  const [subsetFilter, setSubsetFilter] = useState<string>('paired_sonar');
  const [manifestQuery, setManifestQuery] = useState('');
  const [manifestGroup, setManifestGroup] = useState<ManifestGroupFilter>('all');
  const [ewThresholdKey, setEwThresholdKey] = useState<string>('p05_dev_val');

  const hasSonarBehavior = Boolean(
    activeDatasetMeta?.has_sonar_behavior ?? activeDatasetId === 'gifas'
  );
  const oxygenUnit =
    summary?.oxygen_unit ??
    metrics?.oxygen_unit ??
    forecast?.oxygen_unit ??
    audit?.oxygen_unit ??
    (activeDatasetId === 'gifas' ? 'pct_sat' : 'mg/L');
  const unitLabel = formatUnitLabel(oxygenUnit);
  const dec = formatDecimalsForUnit(oxygenUnit);

  const availableSubsets = useMemo(() => {
    const raw = new Set<string>();
    for (const r of metrics?.metrics ?? []) {
      raw.add(r.subset_name);
    }
    const ordered: string[] = [];
    if (raw.has('paired_sonar')) ordered.push('paired_sonar');
    if (raw.has('sensor_all_hours')) ordered.push('sensor_all_hours');
    for (const s of raw) {
      if (!ordered.includes(s)) ordered.push(s);
    }
    return ordered.length > 0 ? ordered : [hasSonarBehavior ? 'paired_sonar' : 'sensor_all_hours'];
  }, [metrics, hasSonarBehavior]);

  useEffect(() => {
    if (!availableSubsets.includes(subsetFilter)) {
      setSubsetFilter(availableSubsets[0]);
    }
  }, [availableSubsets, subsetFilter]);

  const ewThresholdKeys = useMemo(() => {
    const map = metrics?.early_warning_all_thresholds;
    if (!map) return [];
    const order = ['p10_dev_val', 'p05_dev_val', 'ref_7mg_l'];
    const keys = Object.keys(map);
    keys.sort((a, b) => {
      const ia = order.indexOf(a);
      const ib = order.indexOf(b);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.localeCompare(b);
    });
    return keys;
  }, [metrics?.early_warning_all_thresholds]);

  useEffect(() => {
    if (ewThresholdKeys.length > 0 && !ewThresholdKeys.includes(ewThresholdKey)) {
      setEwThresholdKey(ewThresholdKeys[0]);
    }
  }, [ewThresholdKeys, ewThresholdKey]);

  const horizonOptions = useMemo(() => {
    const raw = forecast?.horizons ?? metrics?.horizons ?? summary?.horizons ?? [1, 3, 6, 12, 24];
    const unique = Array.from(new Set(raw)).sort((a, b) => a - b);
    return unique.map((h) => ({ value: String(h), label: `${h} hour horizon` }));
  }, [forecast, metrics, summary]);

  const activeSeries = useMemo(() => {
    if (!forecast) return [];
    return forecast.series_by_horizon[String(selectedHorizon)] ?? [];
  }, [forecast, selectedHorizon]);

  const bestModelId =
    summary?.best_model_primary_horizon ??
    activeDatasetMeta?.best_model_1h ??
    (hasSonarBehavior ? 'T2_28M' : 'T1_28M');
  const referenceModelId = hasSonarBehavior ? 'T1' : 'P';

  const filteredMetricRows = useMemo(() => {
    if (!metrics) return [];
    return metrics.metrics
      .filter((r) => {
        if (r.horizon_h !== selectedHorizon) return false;
        if (r.subset_name !== subsetFilter) return false;
        if (!controls.showDelayed && r.model_id.includes('lag1')) return false;
        return true;
      })
      .map((r) => ({ ...r, id: `${r.subset_name}-${r.horizon_h}-${r.model_id}` }));
  }, [metrics, selectedHorizon, subsetFilter, controls.showDelayed]);

  const bestMaeForView = useMemo(() => {
    let best = Infinity;
    for (const r of filteredMetricRows) {
      if (r.mae !== null && Number.isFinite(r.mae) && r.mae < best) {
        best = r.mae;
      }
    }
    return Number.isFinite(best) ? best : null;
  }, [filteredMetricRows]);

  const bestRmseForView = useMemo(() => {
    let best = Infinity;
    for (const r of filteredMetricRows) {
      if (r.rmse !== null && Number.isFinite(r.rmse) && r.rmse < best) {
        best = r.rmse;
      }
    }
    return Number.isFinite(best) ? best : null;
  }, [filteredMetricRows]);

  const weeklyForHorizon = useMemo(() => {
    if (!metrics) return [];
    return metrics.weekly.filter((w) => w.horizon_h === selectedHorizon);
  }, [metrics, selectedHorizon]);

  const comparisonRows = useMemo<Array<ComparisonRow & { id: string }>>(() => {
    const all = metrics?.comparisons ?? [];
    const matched = all.filter((c) => c.horizon_h === selectedHorizon);
    const list = matched.length > 0 ? matched : all.filter((c) => c.horizon_h === 1);
    return list.map((c, idx) => ({
      ...c,
      id: `${c.comparison ?? 'cmp'}-${c.horizon_h ?? idx}-${idx}`,
    }));
  }, [metrics?.comparisons, selectedHorizon]);

  const activeEwBlock = useMemo<EarlyWarningBlock | null>(() => {
    const map = metrics?.early_warning_all_thresholds;
    if (map && ewThresholdKey && map[ewThresholdKey]) {
      const group = map[ewThresholdKey];
      const horizons = group.horizons ?? {};
      const exactKey = `h${selectedHorizon}`;
      if (horizons[exactKey]) return horizons[exactKey];
      if (horizons.h1) return horizons.h1;
      const firstKey = Object.keys(horizons)[0];
      if (firstKey) return horizons[firstKey];
    }
    return metrics?.early_warning ?? null;
  }, [metrics?.early_warning, metrics?.early_warning_all_thresholds, ewThresholdKey, selectedHorizon]);

  const ewRows = useMemo<EarlyWarningRow[]>(() => {
    const models = activeEwBlock?.models;
    if (!models) return [];
    return Object.entries(models)
      .filter(([id]) => controls.showDelayed || !id.includes('lag1'))
      .map(([modelId, entry]) => ({
        id: modelId,
        modelId,
        rawRecall: entry.raw_threshold?.event_recall ?? null,
        preOnsetRecall: entry.raw_threshold?.pre_onset_event_recall ?? null,
        falseAlertsPerDay: entry.raw_threshold?.false_alerts_per_day ?? null,
        leadTimeH: entry.raw_threshold?.mean_lead_time_h ?? null,
        matchedBudgetRecall: entry.matched_false_alert_budget?.event_recall ?? null,
      }));
  }, [activeEwBlock, controls.showDelayed]);

  const combinedManifest = useMemo(() => {
    const all: Array<ManifestEntry & { id: string; group: ManifestGroupFilter }> = [];
    for (const item of provenance?.data_manifest ?? []) {
      all.push({
        ...item,
        group: 'GIFAS',
        id: `gifas-${item.local_path ?? item.file_name ?? all.length}`,
      });
    }
    for (const item of provenance?.trout_manifest ?? []) {
      all.push({
        ...item,
        group: 'Trout',
        id: `trout-${item.local_path ?? item.file_name ?? all.length}`,
      });
    }
    for (const item of provenance?.vision_manifest ?? []) {
      all.push({
        ...item,
        group: 'Vision',
        id: `vision-${item.local_path ?? item.file_name ?? all.length}`,
      });
    }
    return all;
  }, [provenance]);

  const filteredManifest = useMemo(() => {
    const q = manifestQuery.trim().toLowerCase();
    return combinedManifest.filter((row) => {
      if (manifestGroup !== 'all' && row.group !== manifestGroup) return false;
      if (!q) return true;
      return `${row.file_name ?? ''} ${row.local_path ?? ''} ${row.kind ?? ''} ${row.group} ${row.source_name ?? ''} ${row.doi ?? ''}`
        .toLowerCase()
        .includes(q);
    });
  }, [combinedManifest, manifestGroup, manifestQuery]);

  const metricColumns: DataTableColumn<MetricRow & { id: string }>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => {
        const isBest = bestMaeForView !== null && r.mae !== null && Math.abs(r.mae - bestMaeForView) < 1e-9;
        return (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-[var(--ink-primary)]">{formatModelName(r.model_id)}</span>
            {isBest ? <Badge variant="success">Best MAE</Badge> : null}
            {r.model_id.includes('28M') ? <Badge variant="brand">28M</Badge> : null}
            {r.model_id.includes('lag1') ? <Badge variant="new">Delayed</Badge> : null}
          </div>
        );
      },
    },
    {
      key: 'mae',
      header: 'MAE',
      align: 'right',
      render: (r) => {
        const isBest = bestMaeForView !== null && r.mae !== null && Math.abs(r.mae - bestMaeForView) < 1e-9;
        return (
          <span
            className={`font-mono tabular-nums font-medium ${
              isBest ? 'text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
            }`}
          >
            {formatNumber(r.mae, dec)}
          </span>
        );
      },
    },
    {
      key: 'rmse',
      header: 'RMSE',
      align: 'right',
      render: (r) => {
        const isBest = bestRmseForView !== null && r.rmse !== null && Math.abs(r.rmse - bestRmseForView) < 1e-9;
        return (
          <span
            className={`font-mono tabular-nums ${
              isBest ? 'font-medium text-[var(--teal-text)]' : 'text-[var(--ink-primary)]'
            }`}
          >
            {formatNumber(r.rmse, dec)}
          </span>
        );
      },
    },
    {
      key: 'bias',
      header: 'Bias',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatSigned(r.bias, dec)}</span>,
    },
    {
      key: 'cov80',
      header: 'Cov 80',
      align: 'right',
      render: (r) => <span className="tabular-nums">{formatPercent(r.coverage_80, 1)}</span>,
    },
    {
      key: 'cov90',
      header: 'Cov 90',
      align: 'right',
      render: (r) => <span className="tabular-nums">{formatPercent(r.coverage_90, 1)}</span>,
    },
    {
      key: 'n',
      header: 'Origins',
      align: 'right',
      render: (r) => <span className="tabular-nums">{formatInteger(r.n_origins)}</span>,
    },
  ];

  const comparisonColumns: DataTableColumn<ComparisonRow & { id: string }>[] = [
    {
      key: 'comparison',
      header: 'Paired comparison',
      render: (c) => (
        <span className="font-medium text-[var(--ink-primary)]">{formatComparisonLabel(c)}</span>
      ),
    },
    {
      key: 'delta',
      header: 'Delta MAE',
      align: 'right',
      render: (c) => (
        <span
          className={`font-mono tabular-nums font-medium ${
            c.delta_mae !== null && c.delta_mae !== undefined
              ? c.delta_mae > 0
                ? 'text-[var(--teal-text)]'
                : c.delta_mae < 0
                ? 'text-[var(--error-text)]'
                : 'text-[var(--ink-primary)]'
              : 'text-[var(--ink-muted)]'
          }`}
        >
          {formatSigned(c.delta_mae, dec)}
        </span>
      ),
    },
    {
      key: 'ci',
      header: '95% block bootstrap CI',
      align: 'right',
      render: (c) => (
        <span className="font-mono text-[12px] tabular-nums text-[var(--ink-secondary)]">
          {`${formatSigned(c.ci_low, dec)} to ${formatSigned(c.ci_high, dec)}`}
        </span>
      ),
    },
    {
      key: 'rel',
      header: 'Gain',
      align: 'right',
      render: (c) => (
        <span className="font-mono tabular-nums text-[var(--ink-secondary)]">
          {c.relative_improvement_pct !== null && c.relative_improvement_pct !== undefined
            ? `${formatSigned(c.relative_improvement_pct, 1)}%`
            : 'n/a'}
        </span>
      ),
    },
    {
      key: 'verdict',
      header: 'Verdict',
      align: 'right',
      render: (c) => (
        <Badge variant={verdictBadgeVariant(c.verdict)}>{formatVerdictLabel(c.verdict)}</Badge>
      ),
    },
  ];

  const ewColumns: DataTableColumn<EarlyWarningRow>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{formatModelShort(r.modelId)}</span>,
    },
    {
      key: 'rawRecall',
      header: 'Raw recall',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.rawRecall, 1)}</span>,
    },
    {
      key: 'preOnset',
      header: 'Pre onset recall',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatPercent(r.preOnsetRecall, 1)}</span>,
    },
    {
      key: 'falseAlerts',
      header: 'False alerts / day',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.falseAlertsPerDay, 2)}</span>,
    },
    {
      key: 'lead',
      header: 'Lead time (h)',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.leadTimeH, 2)}</span>,
    },
    {
      key: 'budgetRecall',
      header: 'Matched budget recall',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums font-medium">{formatPercent(r.matchedBudgetRecall, 1)}</span>
      ),
    },
  ];

  const manifestColumns: DataTableColumn<ManifestEntry & { id: string; group: ManifestGroupFilter }>[] = [
    {
      key: 'group',
      header: 'Dataset',
      render: (r) => (
        <Badge
          variant={
            r.group === 'GIFAS' ? 'teal' : r.group === 'Trout' ? 'brand' : 'lavender'
          }
        >
          {r.group}
        </Badge>
      ),
    },
    {
      key: 'file',
      header: 'File name',
      render: (r) => (
        <div
          className="max-w-[260px] truncate font-mono text-[12px]"
          title={r.local_path ?? r.file_name}
        >
          {r.file_name ?? r.local_path ?? 'n/a'}
        </div>
      ),
    },
    {
      key: 'kind',
      header: 'Kind',
      render: (r) => <span className="text-[var(--ink-secondary)]">{r.kind ?? 'file'}</span>,
    },
    {
      key: 'size',
      header: 'Size',
      align: 'right',
      render: (r) => (
        <span className="font-mono text-[12px] tabular-nums">{formatBytes(r.size_bytes)}</span>
      ),
    },
    {
      key: 'sha',
      header: 'SHA256 prefix',
      align: 'right',
      render: (r) => (
        <span className="font-mono text-[11.5px] text-[var(--ink-muted)] tabular-nums">
          {r.sha256 ? String(r.sha256).slice(0, 12) : 'n/a'}
        </span>
      ),
    },
  ];

  const tabs: TabItem<AdvancedTabId>[] = [
    { id: 'forecast', label: 'Forecast lab', icon: <Activity className="h-3.5 w-3.5" /> },
    { id: 'audit', label: 'Data audit', icon: <Database className="h-3.5 w-3.5" /> },
    { id: 'vision', label: 'Vision lab', icon: <Camera className="h-3.5 w-3.5" /> },
    { id: 'decision', label: 'Decision and checks', icon: <ClipboardCheck className="h-3.5 w-3.5" /> },
  ];

  const pd = summary?.primary_decision;
  const missingDiag = audit?.missing_sonar_diagnostic ?? metrics?.missing_sonar_diagnostic;
  const splitBounds = summary?.split_boundaries ?? forecast?.split_boundaries ?? audit?.split_boundaries;

  const forecastFigureFile =
    activeDatasetId === 'preore'
      ? 'preore_forecast.png'
      : activeDatasetId === 'royer'
      ? 'royer_forecast.png'
      : 'test_week_forecast.png';

  const forecastFigureCaption =
    activeDatasetId === 'preore'
      ? 'Preore held out trout raceway forecast comparing observed exit oxygen against Persistence, baselines, and Timestral 28M with inlet covariates.'
      : activeDatasetId === 'royer'
      ? 'Royer subset (Preore Campaign 1, 696 hours) held out forecast comparing observed outlet oxygen against Persistence and Timestral 28M.'
      : 'GIFAS held out test slice forecast showing observed oxygen at 12 m, sensor only T1, and behavior informed T2 with uncertainty envelope.';

  const reasoningSteps = useMemo(() => {
    if (!pd) {
      return ['Waiting for rolling origin test evaluation outputs to compute block bootstrap bounds.'];
    }
    return [
      `Primary comparison: ${formatComparisonLabel(pd)} at ${pd.horizon_h ?? 1} hour horizon.`,
      `Observed MAE difference: ${formatSigned(pd.delta_mae, dec)} ${unitLabel} with 95% confidence interval from ${formatSigned(pd.ci_low, dec)} to ${formatSigned(pd.ci_high, dec)}.`,
      `Lag 1 error autocorrelation: ${formatNumber(pd.lag1_autocorr, 3)}. Estimated block length: ${formatInteger(pd.block_length)} hours.`,
      `Independent temporal blocks available: ${formatInteger(pd.n_independent_blocks)} (decision threshold requires at least 8 blocks).`,
      `Decision rule outcome: ${formatVerdictReason(pd.verdict_reason)}`,
    ];
  }, [pd, unitLabel, dec]);

  const devPct =
    splitBounds?.dev_fraction !== null && splitBounds?.dev_fraction !== undefined
      ? Math.round(splitBounds.dev_fraction * 100)
      : 60;
  const valPct =
    splitBounds?.val_fraction !== null && splitBounds?.val_fraction !== undefined
      ? Math.round(splitBounds.val_fraction * 100)
      : 20;
  const testPct =
    splitBounds?.test_fraction !== null && splitBounds?.test_fraction !== undefined
      ? Math.round(splitBounds.test_fraction * 100)
      : 20;

  return (
    <div className="space-y-6">
      <Tabs items={tabs} activeId={activeTab} onChange={setActiveTab} variant="underline" />

      {activeTab === 'forecast' ? (
        <div className="space-y-6">
          <Card className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="space-y-1">
                <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                  Test split oxygen forecast.
                </h2>
                <p className="text-[13px] text-[var(--ink-secondary)]">
                  {`Chronological held out evaluation in ${unitLabel}. Toggle overlays in Advanced controls above.`}
                </p>
              </div>
              <div className="w-[180px]">
                <Select
                  id="forecast-horizon-select"
                  label="Forecast horizon"
                  aria-label="Forecast horizon"
                  value={String(selectedHorizon)}
                  onChange={(e) => onSelectHorizon(Number(e.target.value))}
                  options={horizonOptions}
                />
              </div>
            </div>

            <ForecastChart
              points={activeSeries}
              oxygenUnit={oxygenUnit}
              horizonH={selectedHorizon}
              referenceModelId={referenceModelId}
              bestModelId={bestModelId}
              hasSonarBehavior={hasSonarBehavior}
              showQuantiles={controls.showQuantiles}
              showDepthOverlay={controls.showDepthOverlay}
              showBaselines={controls.showBaselines}
              showDelayed={controls.showDelayed}
              showEarlyWarning={controls.showEarlyWarning}
              earlyWarningThreshold={
                forecast?.early_warning_threshold ?? summary?.low_oxygen_threshold?.threshold ?? null
              }
            />
          </Card>

          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  {`Model evaluation table (${filteredMetricRows.length} models).`}
                </h3>
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  {`${formatSubsetName(subsetFilter)} at ${selectedHorizon} hour horizon (${unitLabel}). Lowest MAE is highlighted.`}
                </p>
              </div>
              {availableSubsets.length > 1 ? (
                <Tabs
                  variant="pill"
                  activeId={subsetFilter}
                  onChange={setSubsetFilter}
                  items={availableSubsets.map((s) => ({
                    id: s,
                    label: s === 'paired_sonar' ? 'Paired sonar' : 'All hours',
                  }))}
                />
              ) : (
                <Badge variant="default">{formatSubsetName(subsetFilter)}</Badge>
              )}
            </div>

            <DataTable
              columns={metricColumns}
              rows={filteredMetricRows}
              emptyMessage="No model evaluation rows exported for this horizon and subset yet."
            />
          </Card>

          {/* Paired Bootstrap Comparisons Table */}
          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <GitCompareArrows className="h-4 w-4 text-[#FA500F]" />
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Paired bootstrap comparisons.
                </h3>
              </div>
              <Badge variant="default">{`2,000 resamples, seed 42`}</Badge>
            </div>
            <p className="text-[12.5px] text-[var(--ink-muted)]">
              Positive Delta MAE means the second model lowers error relative to the first. Covers residual XGBoost, Timestral scale, inlet covariates, and strongest baseline checks.
            </p>
            <DataTable
              columns={comparisonColumns}
              rows={comparisonRows}
              emptyMessage="No paired bootstrap comparisons exported for this horizon."
            />
          </Card>

          {/* Weekly Delta + Bootstrap Summary */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {weeklyForHorizon.length > 0 ? (
              <Card className="space-y-3">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Weekly behavior difference.
                </h3>
                <WeeklyDeltaChart
                  points={weeklyForHorizon}
                  oxygenUnit={oxygenUnit}
                  horizonH={selectedHorizon}
                />
              </Card>
            ) : (
              <Card className="space-y-3">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Dataset context notes.
                </h3>
                <ul className="space-y-2 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
                  {(summary?.caveats ?? activeDatasetMeta?.caveats ?? []).map((note, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-[#FA500F]" />
                      <span>{note}</span>
                    </li>
                  ))}
                </ul>
              </Card>
            )}

            <div className="space-y-4">
              <Card className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Layers className="h-4 w-4 text-[#FA500F]" />
                    <h3 className="text-[16px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                      {`Block bootstrap check: ${formatVerdictLabel(pd?.verdict)}.`}
                    </h3>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {pd?.block_length ? (
                      <Badge variant="default">
                        <span className="tabular-nums">{`${pd.block_length} h block`}</span>
                      </Badge>
                    ) : null}
                    <Badge variant="teal">
                      <span className="tabular-nums">
                        {`${formatInteger(pd?.n_independent_blocks ?? 0)} independent blocks`}
                      </span>
                    </Badge>
                  </div>
                </div>
                <div className="space-y-2">
                  {reasoningSteps.map((step, index) => (
                    <div
                      key={index}
                      className="flex items-start gap-2.5 text-[12.5px] leading-relaxed text-[var(--ink-secondary)]"
                    >
                      <span className="mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded border border-[var(--border-light)] bg-[var(--bg-soft)] text-[10px] font-medium text-[var(--ink-muted)] tabular-nums">
                        {index + 1}
                      </span>
                      <span>{step}</span>
                    </div>
                  ))}
                </div>
              </Card>
              {activeEwBlock?.episode_scarcity ? (
                <Alert variant="warning" title="Low oxygen episode scarcity in evaluation slice.">
                  {activeEwBlock.scarcity_note ??
                    'Few or zero low oxygen events occur in the held out test slice, so early warning recall scores carry high uncertainty.'}
                </Alert>
              ) : null}
            </div>
          </div>

          {/* Early Warning Benchmark */}
          {activeEwBlock ? (
            <Card className="space-y-4">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <BellRing className="h-4 w-4 text-[#E51300]" />
                    <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                      Early warning benchmark.
                    </h3>
                  </div>
                  <p className="text-[12.5px] text-[var(--ink-muted)] tabular-nums">
                    {`Threshold ${formatNumber(activeEwBlock.threshold, oxygenUnit === 'mg/L' ? 3 : 2)} ${unitLabel}, ${formatInteger(activeEwBlock.episode_count)} episodes over ${formatNumber(activeEwBlock.total_evaluated_days, 1)} evaluated days (${activeEwBlock.horizon_h ?? 1} hour horizon).`}
                  </p>
                </div>
                {ewThresholdKeys.length > 0 ? (
                  <Tabs
                    variant="pill"
                    activeId={ewThresholdKey}
                    onChange={setEwThresholdKey}
                    items={ewThresholdKeys.map((k) => ({
                      id: k,
                      label: formatThresholdKey(k),
                    }))}
                  />
                ) : (
                  <Badge variant={activeEwBlock.episode_scarcity ? 'new' : 'teal'}>
                    {`${formatInteger(activeEwBlock.episode_count)} episodes`}
                  </Badge>
                )}
              </div>

              <DataTable
                columns={ewColumns}
                rows={ewRows}
                emptyMessage="No early warning benchmark rows exported."
              />
              <p className="text-[12px] text-[var(--ink-muted)]">
                Dev and val percentile thresholds prevent test leakage. Matched budget recall tunes each model threshold to a target budget of 1.0 false alert per day purely for diagnostic comparison.
              </p>
            </Card>
          ) : null}

          {/* Dataset specific Forecast Figure + Cross Dataset MAE Comparison */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <FigureFrame
              src={figureUrl(forecastFigureFile)}
              alt={forecastFigureCaption}
              caption={forecastFigureCaption}
            />
            <FigureFrame
              src={figureUrl('cross_dataset_mae.png')}
              alt="Cross dataset MAE comparison chart across GIFAS, Preore, and Royer"
              caption="Cross site MAE comparison showing Persistence, Ridge linear (OLS), Residual XGBoost, AquaPatch, Timestral 5M, and Timestral 28M across all three datasets."
            />
          </div>
        </div>
      ) : null}

      {activeTab === 'audit' ? (
        <div className="space-y-6">
          {activeDatasetMeta?.independent_site === false ? (
            <Alert variant="warning" title="Non independent dataset subset notice.">
              {datasetsIndex?.overlap_audit?.overlap_note ??
                activeDatasetMeta.overlap_note ??
                'Royer and Pastres (696 hours) is a strict subset of Preore Campaign 1, not an independent farm.'}
            </Alert>
          ) : null}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Card className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">Observed oxygen hours</p>
              <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {formatInteger(audit?.observed_oxygen_hours ?? summary?.observed_oxygen_hours)}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                {`Out of ${formatInteger(audit?.total_rows ?? summary?.total_hours)} total hourly timestamps`}
              </p>
            </Card>

            <Card className="flex items-center justify-between gap-4">
              <div className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                  {hasSonarBehavior ? 'Paired oxygen and sonar' : 'Observed coverage rate'}
                </p>
                <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                  {hasSonarBehavior
                    ? formatInteger(
                        audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours
                      )
                    : audit?.total_rows && audit?.observed_oxygen_hours
                    ? `${formatNumber((audit.observed_oxygen_hours / audit.total_rows) * 100, 1)}%`
                    : 'n/a'}
                </p>
                <p className="text-[12px] text-[var(--ink-secondary)]">
                  {hasSonarBehavior
                    ? `Target probe depth ${audit?.probe_depths_m?.[0] ?? 12} m (${unitLabel})`
                    : `Unit: ${unitLabel} (no sonar stream)`}
                </p>
              </div>
              <ProgressRing
                value={
                  hasSonarBehavior
                    ? audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours ?? 0
                    : audit?.observed_oxygen_hours ?? 0
                }
                max={
                  hasSonarBehavior
                    ? Math.max(1, audit?.observed_oxygen_hours ?? summary?.observed_oxygen_hours ?? 1)
                    : Math.max(1, audit?.total_rows ?? 1)
                }
                size={46}
                strokeWidth={4}
              />
            </Card>

            <Card className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">Longest oxygen gap</p>
              <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {audit?.longest_oxygen_gap_hours !== undefined && audit?.longest_oxygen_gap_hours !== null
                  ? `${formatNumber(audit.longest_oxygen_gap_hours, 0)} h`
                  : 'n/a'}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                {activeDatasetId === 'preore'
                  ? 'Seasonal hiatus separating three campaigns'
                  : activeDatasetId === 'royer'
                  ? 'Continuous 29 day Campaign 1 record'
                  : 'September 12 to September 30, 2019 outage'}
              </p>
            </Card>
          </div>

          {activeDatasetId === 'gifas' ? (
            <Alert variant="warning" title="Sensor outage and air exposure caveats.">
              Between August 25 and August 27, 2019, salinity plunged below 25 PSU and air temperature spiked while oxygen jumped upon resubmersion. Those readings remain flagged transparently rather than silently imputed. No real telemetry delay log is included in the Zenodo archive.
            </Alert>
          ) : activeDatasetId === 'preore' ? (
            <Alert variant="warning" title="Campaign gaps and nitrate drift caveats.">
              Exit nitrate drifted up to 1,441.19 mg/L in Campaign 3 and was excluded from covariates. Seasonal gaps of 2,471 hours and 4,707 hours separate the three sampling campaigns. No sonar or video behavioral streams exist in this archive.
            </Alert>
          ) : (
            <Alert variant="info" title="Subset overlap and shock dips.">
              All 696 hourly timestamps match Preore Campaign 1 with zero outlet or inlet oxygen discrepancy, augmented with daily VAKI weight and LEO biomass columns. Five test dips below 7.0 mg/L are single hour shocks missed by every 1 hour model.
            </Alert>
          )}

          {/* Dataset specific audit figures */}
          {activeDatasetId === 'gifas' ? (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <FigureFrame
                src={figureUrl('audit_coverage.png')}
                alt="Daily sensor and sonar availability across the GIFAS campaign"
                caption="Daily sensor and hydroacoustic sonar coverage over May to October 2019."
              />
              <FigureFrame
                src={figureUrl('audit_one_week.png')}
                alt="One paired week of dissolved oxygen and fish school depth"
                caption="One paired week comparing dissolved oxygen at 12 m with weighted school depth."
              />
            </div>
          ) : activeDatasetId === 'preore' ? (
            <FigureFrame
              src={figureUrl('preore_coverage.png')}
              alt="Preore three campaign sensor coverage and oxygen timeline"
              caption="Preore trout farm oxygen, temperature, and seasonal campaign coverage across June 2019 to September 2020."
            />
          ) : (
            <FigureFrame
              src={figureUrl('royer_series.png')}
              alt="Royer subset oxygen time series overlapping Preore Campaign 1"
              caption="Royer subset outlet and inlet dissolved oxygen series across July 2019 (strict 696 hour subset of Preore Campaign 1)."
            />
          )}

          {hasSonarBehavior && missingDiag ? (
            <Card className="space-y-4">
              <div className="space-y-1">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Missing sonar diagnostics.
                </h3>
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  Checking whether missing sonar returns correlate with time of day or oxygen level.
                </p>
              </div>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Daylight proxy missing</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {formatPercent(missingDiag.day_missing_rate, 1)}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Night proxy missing</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {formatPercent(missingDiag.night_missing_rate, 1)}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Mean oxygen (sonar present)</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(missingDiag.oxygen_mean_present, 1)} %`}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Mean oxygen (sonar missing)</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(missingDiag.oxygen_mean_missing, 1)} %`}
                  </p>
                </div>
              </div>
              {missingDiag.fisher_exact_low_oxygen ? (
                <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
                  {`Low oxygen missing sonar rate: ${formatPercent(
                    missingDiag.fisher_exact_low_oxygen.low_oxygen_missing_rate,
                    1
                  )} versus ${formatPercent(
                    missingDiag.fisher_exact_low_oxygen.normal_oxygen_missing_rate,
                    1
                  )} during normal oxygen hours (Fisher exact p value ${formatPValue(
                    missingDiag.fisher_exact_low_oxygen.p_value
                  )}).`}
                </p>
              ) : null}
            </Card>
          ) : (
            <Card className="space-y-3">
              <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                Oxygen distribution summary.
              </h3>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] text-[var(--ink-muted)]">Minimum</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(audit?.oxygen_min, 2)} ${unitLabel}`}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] text-[var(--ink-muted)]">Median</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(audit?.oxygen_median, 2)} ${unitLabel}`}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] text-[var(--ink-muted)]">Mean</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(audit?.oxygen_mean, 2)} ${unitLabel}`}
                  </p>
                </div>
                <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
                  <p className="text-[11.5px] text-[var(--ink-muted)]">Maximum</p>
                  <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                    {`${formatNumber(audit?.oxygen_max, 2)} ${unitLabel}`}
                  </p>
                </div>
              </div>
            </Card>
          )}

          {audit?.quality_flags_counts ? (
            <Card className="space-y-3">
              <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                Quality flag breakdown.
              </h3>
              <div className="flex flex-wrap gap-2">
                {Object.entries(audit.quality_flags_counts).map(([flag, count]) => (
                  <Badge key={flag || 'clean'} variant={flag === 'ok' || flag === '' ? 'success' : 'default'}>
                    <span>{formatQualityFlag(flag)}</span>
                    <span className="font-mono tabular-nums">{formatInteger(count)}</span>
                  </Badge>
                ))}
              </div>
            </Card>
          ) : null}

          <Card className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div className="space-y-0.5">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  {`Combined provenance manifest (${formatInteger(combinedManifest.length)} files).`}
                </h3>
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  {`Showing ${formatInteger(filteredManifest.length)} verified entries across GIFAS, trout archives, and BoostCompTrack vision with SHA256 hashes.`}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <Tabs
                  variant="pill"
                  activeId={manifestGroup}
                  onChange={setManifestGroup}
                  items={[
                    { id: 'all', label: 'All', count: combinedManifest.length },
                    { id: 'GIFAS', label: 'GIFAS', count: provenance?.data_manifest_count ?? 0 },
                    { id: 'Trout', label: 'Trout', count: provenance?.trout_manifest_count ?? 0 },
                    { id: 'Vision', label: 'Vision', count: provenance?.vision_manifest_count ?? 0 },
                  ]}
                />
                <div className="w-[240px]">
                  <SearchInput
                    value={manifestQuery}
                    onChange={(e) => setManifestQuery(e.target.value)}
                    placeholder="Filter manifest files"
                    shortcut=""
                  />
                </div>
              </div>
            </div>
            <div className="max-h-[480px] overflow-y-auto rounded-[12px]">
              <DataTable
                columns={manifestColumns}
                rows={filteredManifest}
                emptyMessage="No provenance manifest records match the current filter."
              />
            </div>
          </Card>
        </div>
      ) : null}

      {activeTab === 'vision' ? (
        <VisionLabPanel vision={vision} figureUrl={figureUrl} />
      ) : null}

      {activeTab === 'decision' ? (
        <div className="space-y-6">
          <PilotProtocolPanel protocol={pilotProtocol} />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[var(--success-text)]" />
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Chronological split boundaries.
                </h3>
              </div>
              <div className="overflow-x-auto rounded-[10px] border border-[var(--border-subtle)]">
                <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-soft)] text-[11px] uppercase tracking-[0.04em] text-[var(--ink-muted)]">
                      <th className="px-3 py-2 font-medium">Split</th>
                      <th className="px-3 py-2 font-medium">Start UTC</th>
                      <th className="px-3 py-2 font-medium">End UTC</th>
                      <th className="px-3 py-2 text-right font-medium">Hours</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {[
                      {
                        label: `Development (${devPct}%)`,
                        start: splitBounds?.dev_start_utc,
                        end: splitBounds?.dev_end_utc,
                        n: splitBounds?.n_dev_timestamps ?? audit?.split_row_counts?.dev,
                      },
                      {
                        label: `Validation (${valPct}%)`,
                        start: splitBounds?.val_start_utc,
                        end: splitBounds?.val_end_utc,
                        n: splitBounds?.n_val_timestamps ?? audit?.split_row_counts?.val,
                      },
                      {
                        label: `Test held out (${testPct}%)`,
                        start: splitBounds?.test_start_utc,
                        end: splitBounds?.test_end_utc,
                        n: splitBounds?.n_test_timestamps ?? audit?.split_row_counts?.test,
                      },
                    ].map((row) => (
                      <tr key={row.label}>
                        <td className="px-3 py-2.5 font-medium text-[var(--ink-primary)]">{row.label}</td>
                        <td className="px-3 py-2.5 font-mono text-[11.5px] text-[var(--ink-secondary)]">
                          {formatUtcShort(row.start)}
                        </td>
                        <td className="px-3 py-2.5 font-mono text-[11.5px] text-[var(--ink-secondary)]">
                          {formatUtcShort(row.end)}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono">{formatInteger(row.n)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[12px] text-[var(--ink-muted)]">
                {`Embargo check passed: ${summary?.embargo_check?.passed ? 'Yes' : 'Pending'} (${formatInteger(summary?.embargo_check?.n_total_violations as number | undefined)} crossing targets across ${formatInteger(summary?.embargo_check?.n_rows_checked as number | undefined)} rows).`}
              </p>
            </Card>

            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <FileText className="h-4 w-4 text-[#FA500F]" />
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Pinned model SHAs and runtime.
                </h3>
              </div>
              <div className="space-y-2 text-[12.5px]">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
                  <span className="text-[var(--ink-muted)]">Timestral 5M</span>
                  <div className="flex items-center gap-2">
                    <code className="font-mono text-[11.5px] text-[var(--ink-primary)]">
                      {provenance?.benchmark_config?.model_repo ?? 'mistralai/Timestral-5M'}
                    </code>
                    <Badge variant="default">
                      <span className="font-mono text-[10.5px]">
                        {provenance?.benchmark_config?.model_revision_sha
                          ? provenance.benchmark_config.model_revision_sha.slice(0, 12)
                          : 'n/a'}
                      </span>
                    </Badge>
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
                  <span className="text-[var(--ink-muted)]">Timestral 28M</span>
                  <div className="flex items-center gap-2">
                    <code className="font-mono text-[11.5px] text-[var(--ink-primary)]">
                      {provenance?.benchmark_config?.model_28m_repo ?? 'mistralai/Timestral-28M'}
                    </code>
                    <Badge variant="brand">
                      <span className="font-mono text-[10.5px]">
                        {provenance?.benchmark_config?.model_28m_revision_sha
                          ? provenance.benchmark_config.model_28m_revision_sha.slice(0, 12)
                          : 'n/a'}
                      </span>
                    </Badge>
                  </div>
                </div>
                <div className="flex items-center justify-between gap-2 pb-1">
                  <span className="text-[var(--ink-muted)]">Context window</span>
                  <span className="font-mono tabular-nums text-[var(--ink-primary)]">
                    {`${provenance?.benchmark_config?.context_window ?? 512} hours`}
                  </span>
                </div>
              </div>
              <div className="flex flex-wrap gap-1.5 pt-1">
                {Object.entries(provenance?.package_versions ?? {}).map(([pkg, ver]) => (
                  <Badge key={pkg} variant="default">
                    <span className="font-mono text-[11px]">{`${pkg} ${ver}`}</span>
                  </Badge>
                ))}
              </div>
            </Card>
          </div>

          <Card className="space-y-3">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-[var(--ink-secondary)]" />
              <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                Reproducibility commands.
              </h3>
            </div>
            <pre className="whitespace-pre-wrap break-words rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4 font-mono text-[12px] leading-relaxed text-[var(--ink-primary)]">
{`python -m src.forecast.run_benchmark \\
  --config configs/benchmark.yaml \\
  --data data/paired.parquet \\
  --out results/predictions.parquet \\
  --split test --only-evaluable-origins

python -m src.forecast.run_benchmark \\
  --config configs/preore.yaml \\
  --data data/preore.parquet \\
  --out results/preore_predictions.parquet \\
  --split test --only-evaluable-origins

python -m src.vision.benchmark_vision

python -m src.eval.export_web_data \\
  --out-data web/public/data \\
  --out-figures web/public/figures

uvicorn src.api.server:app --reload --port 8000`}
            </pre>
          </Card>

          <Card className="space-y-3">
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Decision memo.
            </h3>
            {summary?.decision_memo_markdown ? (
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-5">
                <SimpleMarkdown markdown={summary.decision_memo_markdown} />
              </div>
            ) : (
              <div className="space-y-2.5 text-[13.5px] leading-relaxed text-[var(--ink-secondary)]">
                <p>
                  <strong className="font-medium text-[var(--ink-primary)]">Dataset: </strong>
                  {activeDatasetMeta?.label ?? activeDatasetId} ({unitLabel}).
                </p>
                <p>
                  <strong className="font-medium text-[var(--ink-primary)]">Headline: </strong>
                  {summary?.headline ?? activeDatasetMeta?.headline ?? 'Awaiting evaluation summary.'}
                </p>
                <p>
                  <strong className="font-medium text-[var(--ink-primary)]">Primary verdict: </strong>
                  {formatVerdictLabel(pd?.verdict)}. {formatVerdictReason(pd?.verdict_reason)}
                </p>
                <p>
                  Recommendation for a French trout farm pilot: retain calibrated optical dissolved oxygen probes as the authoritative alerting anchor, execute the passive shadow protocol above, and gate any operational behavior covariate on positive out of sample block bootstrap evidence with sufficient natural low oxygen excursions.
                </p>
              </div>
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}
