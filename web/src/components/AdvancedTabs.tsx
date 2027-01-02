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
  AerationReplayData,
  AuditData,
  ComparisonRow,
  DatasetEntry,
  DatasetId,
  DatasetsIndex,
  EarlyWarningBlock,
  ForecastData,
  ManifestEntry,
  ManifestGroupKey,
  MetricRow,
  MetricsData,
  PilotProtocolData,
  ProvenanceData,
  SummaryData,
  TimestralOpsData,
  Track2CameraData,
  VisionData,
  ConformalTriggerData,
  YoloV2Data,
  SafetySupervisorData,
  VirtualProbeData,
  MpcBenchmarkData,
  ExternalValidationData,
} from '../lib/types';
import {
  formatBytes,
  formatComparisonLabel,
  formatDecimalsForUnit,
  formatHorizonLabel,
  formatInteger,
  formatManifestGroupLabel,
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
  lookupHorizonSeries,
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
import { AerationReplayCard } from './AerationReplayCard';
import { Track2CameraPanel } from './Track2CameraPanel';
import { CameraVideoDemoSection } from './BacktestReplayView';
import { PilotProtocolPanel } from './PilotProtocolPanel';
import { EventClassifierCard, ImputationBenchmarkCard } from './TimestralOpsPanels';
import { ConformalTriggerCard } from './RoiUpgradesPanels';
import { ProductionReadinessChecklist, SafetySupervisorPanel } from './SafetySupervisorPanel';
import { IndustrialParityPanels } from './IndustrialParityPanels';
import { RoiCalculatorCard } from './RoiCalculatorCard';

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
  aerationReplay: AerationReplayData | null;
  track2Camera: Track2CameraData | null;
  timestralOps: TimestralOpsData | null;
  conformalTrigger: ConformalTriggerData | null;
  yoloV2: YoloV2Data | null;
  safetySupervisor: SafetySupervisorData | null;
  virtualProbe: VirtualProbeData | null;
  mpcBenchmark: MpcBenchmarkData | null;
  externalValidation: ExternalValidationData | null;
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
  videoUrl: (filename: string) => string;
}

type AdvancedTabId = 'track1' | 'track2' | 'audit' | 'pilot';
type Track1SubTabId = 'forecasts' | 'safety' | 'probe-mpc' | 'external-ops';
type ManifestGroupFilter = 'all' | ManifestGroupKey;

const MANIFEST_GROUPS: ManifestGroupKey[] = [
  'gifas',
  'trout',
  'vision',
  'vision_expanded',
  'highfreq',
  'feeding',
  'continuous_video',
  'iot_raw_ops',
  'external_validation',
];

function verdictBadgeVariant(verdict: string | null | undefined) {
  const lower = (verdict ?? '').toLowerCase();
  if (lower === 'positive') return 'success' as const;
  if (lower === 'negative') return 'error' as const;
  if (lower === 'inconclusive') return 'new' as const;
  return 'default' as const;
}

function manifestBadgeVariant(group: ManifestGroupKey | string) {
  if (group === 'gifas') return 'teal' as const;
  if (group === 'trout') return 'brand' as const;
  if (group === 'vision') return 'lavender' as const;
  if (group === 'vision_expanded') return 'brand' as const;
  if (group === 'highfreq') return 'blue' as const;
  if (group === 'feeding') return 'olive' as const;
  if (group === 'continuous_video') return 'dark' as const;
  if (group === 'iot_raw_ops') return 'teal' as const;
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
  let tableLines: string[] = [];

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

  const flushTable = (keySuffix: number) => {
    if (tableLines.length < 2) {
      tableLines = [];
      return;
    }
    const parseRow = (line: string) =>
      line
        .trim()
        .replace(/^\|/, '')
        .replace(/\|$/, '')
        .split('|')
        .map((c) => c.trim());
    const headers = parseRow(tableLines[0]);
    const bodyRows = tableLines.slice(2).map(parseRow);
    blocks.push(
      <div
        key={`tbl-${keySuffix}`}
        className="overflow-x-auto rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)]"
      >
        <table className="w-full border-collapse text-left text-[12.5px] tabular-nums">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] bg-[var(--bg-soft)] text-[11px] uppercase tracking-[0.04em] text-[var(--ink-muted)]">
              {headers.map((h, i) => (
                <th key={i} className="px-3 py-2 font-medium">
                  {renderInlineMarkdown(h)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]">
            {bodyRows.map((row, ri) => (
              <tr key={ri}>
                {row.map((cell, ci) => (
                  <td key={ci} className="px-3 py-2 text-[var(--ink-secondary)]">
                    {renderInlineMarkdown(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
    tableLines = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (line.startsWith('|') && line.endsWith('|')) {
      flushList(idx);
      tableLines.push(line);
      return;
    }
    if (tableLines.length > 0) {
      flushTable(idx);
    }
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
          className="pt-3 text-[15px] font-medium tracking-[-0.01em] text-[var(--ink-primary)]"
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
  flushTable(lines.length);

  return <div className="space-y-2.5">{blocks}</div>;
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
  aerationReplay,
  track2Camera,
  timestralOps,
  conformalTrigger,
  yoloV2,
  safetySupervisor,
  virtualProbe,
  mpcBenchmark,
  externalValidation,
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
  videoUrl,
}: AdvancedTabsProps) {
  const [activeTab, setActiveTab] = useState<AdvancedTabId>('track1');
  const [track1SubTab, setTrack1SubTab] = useState<Track1SubTabId>('forecasts');
  const [subsetFilter, setSubsetFilter] = useState<string>('sensor_all_hours');
  const [manifestQuery, setManifestQuery] = useState('');
  const [manifestGroup, setManifestGroup] = useState<ManifestGroupFilter>('all');
  const [ewThresholdKey, setEwThresholdKey] = useState<string>('dev_val_p10');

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
  const horizonLabels = forecast?.horizon_labels ?? metrics?.horizon_labels ?? summary?.horizon_labels;
  const selectedHorizonLabel = formatHorizonLabel(selectedHorizon, horizonLabels);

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
    const order = ['dev_val_p10', 'operational_8_5', 'welfare_7_0', 'p10_dev_val', 'p05_dev_val', 'ref_7mg_l'];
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
    return unique.map((h) => ({
      value: String(h),
      label: `${formatHorizonLabel(h, horizonLabels)} horizon`,
    }));
  }, [forecast, metrics, summary, horizonLabels]);

  const activeSeries = useMemo(
    () => lookupHorizonSeries(forecast?.series_by_horizon, selectedHorizon),
    [forecast, selectedHorizon]
  );

  const bestModelId =
    summary?.best_model_primary_horizon ??
    activeDatasetMeta?.best_model_primary ??
    activeDatasetMeta?.best_model_1h ??
    (hasSonarBehavior ? 'T2_28M' : activeDatasetId === 'iot_5min' ? 'AquaPatch' : 'T1_28M');
  const referenceModelId = hasSonarBehavior ? 'T1' : 'P';

  const filteredMetricRows = useMemo(() => {
    if (!metrics) return [];
    return metrics.metrics
      .filter((r) => {
        if (Math.abs(r.horizon_h - selectedHorizon) >= 0.005) return false;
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
    return metrics.weekly.filter((w) => Math.abs(w.horizon_h - selectedHorizon) < 0.005);
  }, [metrics, selectedHorizon]);

  const comparisonRows = useMemo<Array<ComparisonRow & { id: string }>>(() => {
    const all = metrics?.comparisons ?? [];
    const matched = all.filter(
      (c) => c.horizon_h !== null && c.horizon_h !== undefined && Math.abs(c.horizon_h - selectedHorizon) < 0.005
    );
    const list =
      matched.length > 0
        ? matched
        : all.filter((c) => c.horizon_h === 1 || c.horizon_h === summary?.primary_horizon_h);
    return list.map((c, idx) => ({
      ...c,
      id: `${c.comparison ?? 'cmp'}-${c.horizon_h ?? idx}-${idx}`,
    }));
  }, [metrics?.comparisons, selectedHorizon, summary?.primary_horizon_h]);

  const activeEwBlock = useMemo<EarlyWarningBlock | null>(() => {
    const map = metrics?.early_warning_all_thresholds;
    if (map && ewThresholdKey && map[ewThresholdKey]) {
      const group = map[ewThresholdKey];
      const horizons = group.horizons ?? {};
      const minKey = `m${Math.round(selectedHorizon * 60)}`;
      const hourKey = `h${selectedHorizon}`;
      if (horizons[minKey]) return horizons[minKey];
      if (horizons[hourKey]) return horizons[hourKey];
      for (const block of Object.values(horizons)) {
        if (
          block?.horizon_h !== null &&
          block?.horizon_h !== undefined &&
          Math.abs(block.horizon_h - selectedHorizon) < 0.01
        ) {
          return block;
        }
      }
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
    const all: Array<ManifestEntry & { id: string; group: ManifestGroupKey }> = [];
    if (provenance?.all_manifest_entries && provenance.all_manifest_entries.length > 0) {
      provenance.all_manifest_entries.forEach((item, idx) => {
        const g = (item.manifest_group ?? 'gifas') as ManifestGroupKey;
        all.push({
          ...item,
          group: g,
          id: `${g}-${item.local_path ?? item.file_name ?? idx}-${idx}`,
        });
      });
      return all;
    }
    const sources: Array<{ group: ManifestGroupKey; rows: ManifestEntry[] }> = [
      { group: 'gifas', rows: provenance?.data_manifest ?? [] },
      { group: 'trout', rows: provenance?.trout_manifest ?? [] },
      { group: 'vision', rows: provenance?.vision_manifest ?? [] },
      { group: 'vision_expanded', rows: provenance?.vision_expanded_manifest ?? [] },
      { group: 'highfreq', rows: provenance?.highfreq_manifest ?? [] },
      { group: 'feeding', rows: provenance?.feeding_manifest ?? [] },
      { group: 'continuous_video', rows: provenance?.continuous_video_manifest ?? [] },
      { group: 'iot_raw_ops', rows: provenance?.iot_raw_ops_manifest ?? [] },
      { group: 'external_validation', rows: provenance?.external_validation_manifest ?? [] },
    ];
    for (const src of sources) {
      src.rows.forEach((item, idx) => {
        all.push({
          ...item,
          group: src.group,
          id: `${src.group}-${item.local_path ?? item.file_name ?? idx}-${idx}`,
        });
      });
    }
    return all;
  }, [provenance]);

  const manifestCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const g of MANIFEST_GROUPS) {
      counts[g] = 0;
    }
    for (const row of combinedManifest) {
      counts[row.group] = (counts[row.group] ?? 0) + 1;
    }
    return counts;
  }, [combinedManifest]);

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
            className={`font-mono font-medium tabular-nums ${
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
          className={`font-mono font-medium tabular-nums ${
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
        <span className="font-mono font-medium tabular-nums">{formatPercent(r.matchedBudgetRecall, 1)}</span>
      ),
    },
  ];

  const manifestColumns: DataTableColumn<ManifestEntry & { id: string; group: ManifestGroupKey }>[] = [
    {
      key: 'group',
      header: 'Group',
      render: (r) => (
        <Badge variant={manifestBadgeVariant(r.group)}>
          {formatManifestGroupLabel(r.group)}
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
    { id: 'track1', label: 'Track 1: Oxygen lab', icon: <Activity className="h-3.5 w-3.5" /> },
    { id: 'track2', label: 'Track 2: Camera R&D', icon: <Camera className="h-3.5 w-3.5" /> },
    { id: 'audit', label: 'Data audit', icon: <Database className="h-3.5 w-3.5" /> },
    { id: 'pilot', label: 'Dual track pilot', icon: <ClipboardCheck className="h-3.5 w-3.5" /> },
  ];

  const pd = summary?.primary_decision;
  const missingDiag = audit?.missing_sonar_diagnostic ?? metrics?.missing_sonar_diagnostic;
  const splitBounds = summary?.split_boundaries ?? forecast?.split_boundaries ?? audit?.split_boundaries;
  const primaryHorizonLabel = formatHorizonLabel(
    pd?.horizon_h ?? summary?.primary_horizon_h ?? 1,
    horizonLabels,
    pd?.horizon_min ?? summary?.primary_horizon_min
  );

  const forecastFigureFile =
    activeDatasetId === 'preore_20min'
      ? 'preore_20min_forecast.png'
      : activeDatasetId === 'iot_5min'
      ? 'iot_5min_forecast.png'
      : activeDatasetId === 'preore'
      ? 'preore_forecast.png'
      : activeDatasetId === 'royer'
      ? 'royer_forecast.png'
      : 'test_week_forecast.png';

  const forecastFigureCaption =
    activeDatasetId === 'preore_20min'
      ? 'Preore 20 min native raceway forecast comparing observed exit oxygen against Persistence, baselines, and Timestral 28M with inlet covariates.'
      : activeDatasetId === 'iot_5min'
      ? 'Oman IoT 5 min tilapia stream forecast showing how analog probe noise dominates short horizon swings relative to smooth models.'
      : activeDatasetId === 'preore'
      ? 'Preore hourly trout raceway forecast comparing observed exit oxygen against Persistence, baselines, and Timestral 28M.'
      : activeDatasetId === 'royer'
      ? 'Royer subset (Preore Campaign 1, 696 hours) held out forecast comparing observed outlet oxygen against Persistence and Timestral 28M.'
      : 'GIFAS held out test slice forecast showing observed oxygen at 12 m, sensor only T1, and behavior informed T2 with uncertainty envelope.';

  const reasoningSteps = useMemo(() => {
    if (!pd) {
      return ['Waiting for rolling origin test evaluation outputs to compute block bootstrap bounds.'];
    }
    return [
      `Primary comparison: ${formatComparisonLabel(pd)} at ${primaryHorizonLabel} horizon.`,
      `Observed MAE difference: ${formatSigned(pd.delta_mae, dec)} ${unitLabel} with 95% confidence interval from ${formatSigned(pd.ci_low, dec)} to ${formatSigned(pd.ci_high, dec)}.`,
      `Lag 1 error autocorrelation: ${formatNumber(pd.lag1_autocorr, 3)}. Estimated block length: ${formatInteger(pd.block_length)} ticks.`,
      `Independent temporal blocks available: ${formatInteger(pd.n_independent_blocks)} (decision threshold requires at least 8 blocks).`,
      `Decision rule outcome: ${formatVerdictReason(pd.verdict_reason)}`,
    ];
  }, [pd, unitLabel, dec, primaryHorizonLabel]);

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

  const isMinuteDataset = (audit?.cadence_minutes ?? activeDatasetMeta?.cadence_minutes ?? 60) < 60;
  const observedLabel = isMinuteDataset ? 'Observed oxygen ticks' : 'Observed oxygen hours';
  const totalCount =
    isMinuteDataset
      ? audit?.observed_oxygen_rows ?? summary?.observed_oxygen_rows ?? audit?.total_rows
      : audit?.observed_oxygen_hours ?? summary?.observed_oxygen_hours;

  return (
    <div className="space-y-6">
      <Tabs items={tabs} activeId={activeTab} onChange={setActiveTab} variant="underline" />

      {activeTab === 'track1' ? (
        <div className="space-y-6">
          <div className="rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)]/80 p-2">
            <Tabs<Track1SubTabId>
              variant="pill"
              className="max-w-full"
              activeId={track1SubTab}
              onChange={setTrack1SubTab}
              items={[
                { id: 'forecasts', label: 'Forecasts' },
                { id: 'safety', label: 'Safety & PLC' },
                { id: 'probe-mpc', label: 'Virtual Probe & MPC' },
                { id: 'external-ops', label: 'External Data & Ops' },
              ]}
            />
          </div>

          {track1SubTab === 'forecasts' ? (
            <div className="space-y-6">
              <Card id="t1-forecasts" className="scroll-mt-24 space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div className="space-y-1">
                <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
                  Test split oxygen forecast.
                </h2>
                <p className="text-[13px] text-[var(--ink-secondary)]">
                  {`Chronological held out evaluation in ${unitLabel}. Toggle overlays in Advanced controls above.`}
                </p>
              </div>
              <div className="w-[196px]">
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
              horizonLabel={selectedHorizonLabel}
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
                  {`${formatSubsetName(subsetFilter)} at ${selectedHorizonLabel} horizon (${unitLabel}). Lowest MAE is highlighted.`}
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
                        <span className="tabular-nums">{`${pd.block_length} tick block`}</span>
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
                    {`Threshold ${formatNumber(activeEwBlock.threshold, oxygenUnit === 'mg/L' ? 3 : 2)} ${unitLabel}, ${formatInteger(activeEwBlock.episode_count)} episodes over ${formatNumber(activeEwBlock.total_evaluated_days, 1)} evaluated days (${formatHorizonLabel(activeEwBlock.horizon_h ?? selectedHorizon, horizonLabels)} horizon).`}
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

          <AerationReplayCard replay={aerationReplay} figureUrl={figureUrl} />

          <ConformalTriggerCard data={conformalTrigger} figureUrl={figureUrl} />

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <FigureFrame
                  src={figureUrl(forecastFigureFile)}
                  alt={forecastFigureCaption}
                  caption={forecastFigureCaption}
                />
                <FigureFrame
                  src={figureUrl('cross_dataset_mae.png')}
                  alt="Cross dataset MAE comparison chart across all five benchmark datasets"
                  caption="Cross site MAE comparison showing Persistence, Ridge linear (OLS), Residual XGBoost, AquaPatch, Timestral 5M, and Timestral 28M across all datasets."
                />
              </div>
            </div>
          ) : null}

          {track1SubTab === 'safety' ? (
            <div id="t1-safety" className="scroll-mt-24">
              <SafetySupervisorPanel data={safetySupervisor} figureUrl={figureUrl} />
            </div>
          ) : null}

          {track1SubTab === 'probe-mpc' ? (
            <IndustrialParityPanels
              virtualProbe={virtualProbe}
              mpcBenchmark={mpcBenchmark}
              externalValidation={externalValidation}
              figureUrl={figureUrl}
              section="probe-mpc"
            />
          ) : null}

          {track1SubTab === 'external-ops' ? (
            <div id="t1-ops" className="scroll-mt-24 space-y-6">
              <IndustrialParityPanels
                virtualProbe={virtualProbe}
                mpcBenchmark={mpcBenchmark}
                externalValidation={externalValidation}
                figureUrl={figureUrl}
                section="external"
              />

              <EventClassifierCard
                data={timestralOps?.event_classifier ?? null}
                figureUrl={figureUrl}
              />

              <ImputationBenchmarkCard
                data={timestralOps?.imputation ?? null}
                figureUrl={figureUrl}
              />
            </div>
          ) : null}
        </div>
      ) : null}

      {activeTab === 'track2' ? (
        <div className="space-y-6">
          <div className="flex flex-wrap items-start gap-3 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-4">
            <Badge variant="new" className="shrink-0">
              R&amp;D preview
            </Badge>
            <p className="min-w-0 flex-1 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
              Live Demo stays focused on oxygen forecasting and probe safety because all existing camera recordings are standalone public clips (underwater salmon and indoor overhead tanks). Camera workflows remain under Track 2 R&amp;D until outdoor French rainbow trout pilot footage is collected alongside calibrated oxygen probes.
            </p>
          </div>
          <CameraVideoDemoSection track2Camera={track2Camera} videoUrl={videoUrl} />
          <Track2CameraPanel
            track2={track2Camera}
            vision={vision}
            yoloV2={yoloV2}
            timestralOps={timestralOps}
            figureUrl={figureUrl}
          />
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
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">{observedLabel}</p>
              <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {formatInteger(totalCount)}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                {`Out of ${formatInteger(audit?.total_rows ?? summary?.total_hours)} total timeline rows (${activeDatasetMeta?.cadence_label ?? '1 h'} cadence)`}
              </p>
            </Card>

            <Card className="flex items-center justify-between gap-4">
              <div className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--ink-muted)]">
                  {hasSonarBehavior
                    ? 'Paired oxygen and sonar'
                    : audit?.step_diff_mad_sigma !== undefined && audit?.step_diff_mad_sigma !== null
                    ? 'Probe step MAD sigma'
                    : 'Observed coverage rate'}
                </p>
                <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                  {hasSonarBehavior
                    ? formatInteger(
                        audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours
                      )
                    : audit?.step_diff_mad_sigma !== undefined && audit?.step_diff_mad_sigma !== null
                    ? `${formatNumber(audit.step_diff_mad_sigma, 3)} ${unitLabel}`
                    : audit?.total_rows && audit?.observed_oxygen_hours
                    ? `${formatNumber((audit.observed_oxygen_hours / audit.total_rows) * 100, 1)}%`
                    : 'n/a'}
                </p>
                <p className="text-[12px] text-[var(--ink-secondary)]">
                  {hasSonarBehavior
                    ? `Target probe depth ${audit?.probe_depths_m?.[0] ?? 12} m (${unitLabel})`
                    : audit?.step_diff_mad_sigma !== undefined && audit?.step_diff_mad_sigma !== null
                    ? activeDatasetId === 'iot_5min'
                      ? 'Analog galvanic probe (4.9x noisier than optical)'
                      : 'Optical DO probe step noise floor'
                    : `Unit: ${unitLabel} (no sonar stream)`}
                </p>
              </div>
              <ProgressRing
                value={
                  hasSonarBehavior
                    ? audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours ?? 0
                    : totalCount ?? 0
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
                  ? audit.longest_oxygen_gap_hours < 1
                    ? `${Math.round(audit.longest_oxygen_gap_hours * 60)} min`
                    : `${formatNumber(audit.longest_oxygen_gap_hours, 0)} h`
                  : 'n/a'}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                {activeDatasetId === 'preore_20min'
                  ? 'Contiguous 4,954 ticks with zero gaps'
                  : activeDatasetId === 'iot_5min'
                  ? 'Contiguous 515 windows over 42.92 h'
                  : activeDatasetId === 'preore'
                  ? 'Seasonal hiatus separating three campaigns'
                  : activeDatasetId === 'royer'
                  ? 'Continuous 29 day Campaign 1 record'
                  : 'September 12 to September 30, 2019 outage'}
              </p>
            </Card>
          </div>

          {activeDatasetId === 'preore_20min' ? (
            <Alert variant="warning" title="Masked acute dips and nitrate drift caveats.">
              Native 20 min sampling exposes nearly 1.0 mg/L of acute hypoxia masked by hourly averaging (5.84 mg/L raw min vs 6.81 mg/L hourly mean). Exit nitrate drifted up to 3,994.88 mg/L and was excluded from covariates.
            </Alert>
          ) : activeDatasetId === 'iot_5min' ? (
            <Alert variant="warning" title="Analog galvanic probe noise floor.">
              Low cost analog probe step difference MAD sigma is 0.583 mg/L (4.9x higher than Preore optical probe noise). Operational flags in aggregated_data.csv are identically zero and were excluded. Zero test rows drop below 7.0 mg/L.
            </Alert>
          ) : activeDatasetId === 'gifas' ? (
            <Alert variant="warning" title="Sensor outage and air exposure caveats.">
              Between August 25 and August 27, 2019, salinity plunged below 25 PSU and air temperature spiked while oxygen jumped upon resubmersion. Those readings remain flagged transparently rather than silently imputed.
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
          ) : activeDatasetId === 'preore_20min' ? (
            <FigureFrame
              src={figureUrl('preore_20min_series.png')}
              alt="Preore 20 minute native outlet and inlet dissolved oxygen series"
              caption="Preore Campaign 3 native 20 min dissolved oxygen time series showing masked acute daytime drops relative to hourly averaging."
            />
          ) : activeDatasetId === 'iot_5min' ? (
            <FigureFrame
              src={figureUrl('iot_5min_series.png')}
              alt="Oman IoT 5 minute Nile tilapia dissolved oxygen series"
              caption="Oman IoT 5 min pond Segment S3 stream illustrating high analog probe step variance (MAD sigma 0.583 mg/L) over 42.92 hours."
            />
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
                  {`Showing ${formatInteger(filteredManifest.length)} verified entries across all nine groups with SHA256 hashes.`}
                </p>
              </div>
              <div className="w-[240px]">
                <SearchInput
                  value={manifestQuery}
                  onChange={(e) => setManifestQuery(e.target.value)}
                  placeholder="Filter manifest files"
                  shortcut=""
                />
              </div>
            </div>
            <div className="overflow-x-auto pb-1">
              <Tabs
                variant="pill"
                activeId={manifestGroup}
                onChange={setManifestGroup}
                items={[
                  { id: 'all', label: 'All', count: combinedManifest.length },
                  ...MANIFEST_GROUPS.map((g) => ({
                    id: g,
                    label: formatManifestGroupLabel(g),
                    count: manifestCounts[g] ?? 0,
                  })),
                ]}
              />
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

      {activeTab === 'pilot' ? (
        <div className="space-y-6">
          <RoiCalculatorCard />

          <PilotProtocolPanel protocol={pilotProtocol} />

          <ProductionReadinessChecklist
            gaps={
              safetySupervisor?.production_readiness_gaps ??
              safetySupervisor?.summary?.production_readiness_gaps ??
              []
            }
          />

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
                      <th className="px-3 py-2 text-right font-medium">{isMinuteDataset ? 'Ticks' : 'Hours'}</th>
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
                {`Embargo check passed: ${summary?.embargo_check?.passed ? 'Yes' : 'Pending'} (${formatInteger(
                  (summary?.embargo_check?.n_total_violations ??
                    ((Number(summary?.embargo_check?.dev_into_val ?? 0) +
                      Number(summary?.embargo_check?.val_into_test ?? 0)))) as number
                )} crossing targets).`}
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
                    {`${provenance?.benchmark_config?.context_window ?? 512} steps`}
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
  --config configs/preore_20min.yaml \\
  --data data/preore_20min.parquet \\
  --out results/preore_20min_predictions.parquet \\
  --split test --only-evaluable-origins

python -m src.forecast.run_benchmark \\
  --config configs/iot_5min.yaml \\
  --data data/iot_5min.parquet \\
  --out results/iot_5min_predictions.parquet \\
  --split test --only-evaluable-origins

python -m src.forecast.aeration_replay
python -m src.vision.feeding_benchmark
python -m src.vision.continuous_anomaly
python -m src.vision.benchmark_vision

python -m src.eval.export_web_data \\
  --out-data web/public/data \\
  --out-figures web/public/figures

uvicorn src.api.server:app --reload --port 8000`}
            </pre>
          </Card>

          <Card className="space-y-3">
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Dual Track decision memo.
            </h3>
            {summary?.decision_memo_markdown ? (
              <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-5">
                <SimpleMarkdown markdown={summary.decision_memo_markdown} />
              </div>
            ) : (
              <div className="space-y-2.5 text-[13.5px] leading-relaxed text-[var(--ink-secondary)]">
                <p>
                  <strong className="font-medium text-[var(--ink-primary)]">Architecture: </strong>
                  Fishstral separates Track 1 (sensor first short horizon oxygen control at 1 to 20 min cadence with industrial optical probes and proactive quantile triggers) from Track 2 (standalone camera intelligence for feeding cessation, continuous occlusion tracking, and school anomalies).
                </p>
                <p>
                  <strong className="font-medium text-[var(--ink-primary)]">Active dataset: </strong>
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
                  <strong className="font-medium text-[var(--ink-primary)]">Recommendation: </strong>
                  Execute the Dual Track French rainbow trout raceway passive pilot using industrial optical DO probes, NTP synced UTC flow and feeder logs, calibrated overhead and angled cameras, multi day baseline anomaly models, and strict cross tank feeding evaluation.
                </p>
              </div>
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}
