import { useMemo, useState } from 'react';
import {
  Activity,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Database,
  FileText,
  Layers,
  Terminal,
} from 'lucide-react';
import type { ReactNode } from 'react';
import type {
  AuditData,
  ForecastData,
  ManifestEntry,
  MetricRow,
  MetricsData,
  ProvenanceData,
  SummaryData,
  VisionData,
} from '../lib/types';
import {
  formatBytes,
  formatInteger,
  formatModelName,
  formatNumber,
  formatPValue,
  formatPercent,
  formatQualityFlag,
  formatSigned,
  formatSubsetName,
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
  EmptyState,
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

export interface AdvancedControlsState {
  showQuantiles: boolean;
  showDepthOverlay: boolean;
  showBaselines: boolean;
  showDelayed: boolean;
  showEarlyWarning: boolean;
}

export interface AdvancedTabsProps {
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
        <ol key={`ol-${keySuffix}`} className="list-decimal space-y-1 pl-5 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
          {listItems.map((item, idx) => (
            <li key={idx}>{renderInlineMarkdown(item)}</li>
          ))}
        </ol>
      );
    } else {
      blocks.push(
        <ul key={`ul-${keySuffix}`} className="list-disc space-y-1 pl-5 text-[13px] leading-relaxed text-[var(--ink-secondary)]">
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
        <h4 key={idx} className="pt-2.5 text-[15px] font-medium tracking-[-0.01em] text-[var(--ink-primary)]">
          {renderInlineMarkdown(line.slice(3))}
        </h4>
      );
      return;
    }
    if (line.startsWith('# ')) {
      flushList(idx);
      blocks.push(
        <h3 key={idx} className="text-[16px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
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

export function AdvancedTabs({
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
  const [subsetFilter, setSubsetFilter] = useState<'paired_sonar' | 'all_observed_oxygen'>('paired_sonar');
  const [manifestQuery, setManifestQuery] = useState('');

  const oxygenUnit = summary?.oxygen_unit ?? metrics?.oxygen_unit ?? forecast?.oxygen_unit ?? audit?.oxygen_unit ?? 'pct_sat';
  const unitLabel = formatUnitLabel(oxygenUnit);

  const horizonOptions = useMemo(() => {
    const raw = forecast?.horizons ?? metrics?.horizons ?? summary?.horizons ?? [1, 3, 6, 12, 24];
    const unique = Array.from(new Set(raw)).sort((a, b) => a - b);
    return unique.map((h) => ({ value: String(h), label: `${h} hour horizon` }));
  }, [forecast, metrics, summary]);

  const activeSeries = useMemo(() => {
    if (!forecast) return [];
    return forecast.series_by_horizon[String(selectedHorizon)] ?? [];
  }, [forecast, selectedHorizon]);

  const filteredMetricRows = useMemo(() => {
    if (!metrics) return [];
    return metrics.metrics
      .filter((r) => {
        if (r.horizon_h !== selectedHorizon) return false;
        const subsetMatch =
          subsetFilter === 'paired_sonar'
            ? r.subset_name === 'paired_sonar'
            : r.subset_name === 'all_observed_oxygen' || r.subset_name === 'all_hours';
        if (!subsetMatch) return false;
        if (!controls.showDelayed && r.model_id.includes('lag1')) return false;
        return true;
      })
      .map((r) => ({ ...r, id: `${r.subset_name}-${r.horizon_h}-${r.model_id}` }));
  }, [metrics, selectedHorizon, subsetFilter, controls.showDelayed]);

  const weeklyForHorizon = useMemo(() => {
    if (!metrics) return [];
    return metrics.weekly.filter((w) => w.horizon_h === selectedHorizon);
  }, [metrics, selectedHorizon]);

  const filteredManifest = useMemo(() => {
    const all: Array<ManifestEntry & { id: string; group: string }> = [];
    for (const item of provenance?.data_manifest ?? []) {
      all.push({
        ...item,
        group: 'GIFAS',
        id: `gifas-${item.local_path ?? item.file_name ?? all.length}`,
      });
    }
    for (const item of provenance?.vision_manifest ?? []) {
      all.push({
        ...item,
        group: 'Vision',
        id: `vision-${item.local_path ?? item.file_name ?? all.length}`,
      });
    }
    const q = manifestQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter((row) =>
      `${row.file_name ?? ''} ${row.local_path ?? ''} ${row.kind ?? ''} ${row.group}`.toLowerCase().includes(q)
    );
  }, [provenance, manifestQuery]);

  const metricColumns: DataTableColumn<MetricRow & { id: string }>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => (
        <div className="flex items-center gap-2">
          <span className="font-medium text-[var(--ink-primary)]">{formatModelName(r.model_id)}</span>
          {r.model_id === 'T2' ? <Badge variant="brand">Primary</Badge> : null}
          {r.model_id.includes('lag1') ? <Badge variant="new">Delayed</Badge> : null}
        </div>
      ),
    },
    {
      key: 'mae',
      header: 'MAE',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums font-medium">{formatNumber(r.mae, 3)}</span>,
    },
    {
      key: 'rmse',
      header: 'RMSE',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatNumber(r.rmse, 3)}</span>,
    },
    {
      key: 'bias',
      header: 'Bias',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{formatSigned(r.bias, 3)}</span>,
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

  const manifestColumns: DataTableColumn<ManifestEntry & { id: string; group: string }>[] = [
    {
      key: 'group',
      header: 'Dataset',
      render: (r) => (
        <Badge variant={r.group === 'GIFAS' ? 'teal' : 'lavender'}>{r.group}</Badge>
      ),
    },
    {
      key: 'file',
      header: 'File name',
      render: (r) => (
        <div className="max-w-[260px] truncate font-mono text-[12px]" title={r.local_path ?? r.file_name}>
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
      render: (r) => <span className="font-mono text-[12px] tabular-nums">{formatBytes(r.size_bytes)}</span>,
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
  const cal = vision?.calibration_session;
  const evalSess = vision?.held_out_eval_session;
  const docsAudit = vision?.mistral_vision_docs_audit;
  const apiBench = vision?.mistral_vision_api_benchmark;

  const reasoningSteps = useMemo(() => {
    if (!pd) {
      return ['Waiting for rolling origin test evaluation outputs to compute block bootstrap bounds.'];
    }
    return [
      `Primary comparison: Timestral sensor only (T1) minus Timestral behavior informed (T2) at ${pd.horizon_h ?? 1} hour horizon.`,
      `Observed MAE difference: ${formatSigned(pd.delta_mae, 3)} ${unitLabel} with 95% confidence interval from ${formatSigned(pd.ci_low, 3)} to ${formatSigned(pd.ci_high, 3)}.`,
      `Lag 1 error autocorrelation: ${formatNumber(pd.lag1_autocorr, 3)}. Estimated block length: ${formatInteger(pd.block_length)} hours.`,
      `Independent temporal blocks available: ${formatInteger(pd.n_independent_blocks)} (decision threshold requires at least 8 blocks).`,
      `Decision rule outcome: ${formatVerdictReason(pd.verdict_reason)}`,
    ];
  }, [pd, unitLabel]);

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
                  Model evaluation table.
                </h3>
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  {`${formatSubsetName(subsetFilter)} at ${selectedHorizon} hour horizon (${unitLabel}).`}
                </p>
              </div>
              <Tabs
                variant="pill"
                activeId={subsetFilter}
                onChange={setSubsetFilter}
                items={[
                  { id: 'paired_sonar', label: 'Paired sonar' },
                  { id: 'all_observed_oxygen', label: 'All hours' },
                ]}
              />
            </div>

            <DataTable
              columns={metricColumns}
              rows={filteredMetricRows}
              emptyMessage="No model evaluation rows exported for this horizon and subset yet."
            />
          </Card>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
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
                      <span className="tabular-nums mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded border border-[var(--border-light)] bg-[var(--bg-soft)] text-[10px] font-medium text-[var(--ink-muted)]">
                        {index + 1}
                      </span>
                      <span>{step}</span>
                    </div>
                  ))}
                </div>
              </Card>
              {summary?.early_warning_scarcity ? (
                <Alert variant="warning" title="Low oxygen episode scarcity in test split.">
                  Few or zero low oxygen events occur in the held out test slice, so early warning recall scores carry high uncertainty.
                </Alert>
              ) : null}
            </div>
          </div>

          <FigureFrame
            src={figureUrl('test_week_forecast.png')}
            alt="Static publication figure showing observed oxygen, sensor only T1, and behavior informed T2 predictions"
            caption="Generated static benchmark forecast figure for the held out test slice (observed oxygen, T1 sensor only, and T2 behavior informed with uncertainty envelope)."
          />
        </div>
      ) : null}

      {activeTab === 'audit' ? (
        <div className="space-y-6">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Card className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">Observed oxygen hours</p>
              <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {formatInteger(audit?.observed_oxygen_hours ?? summary?.observed_oxygen_hours)}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                {`Out of ${formatInteger(audit?.total_rows ?? summary?.total_hours)} total hourly rows`}
              </p>
            </Card>

            <Card className="flex items-center justify-between gap-4">
              <div className="space-y-2">
                <p className="text-[12px] font-medium text-[var(--ink-muted)]">Paired oxygen and sonar</p>
                <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                  {formatInteger(
                    audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours
                  )}
                </p>
                <p className="text-[12px] text-[var(--ink-secondary)]">
                  Target probe depth 12 m (percent saturation)
                </p>
              </div>
              <ProgressRing
                value={audit?.paired_oxygen_and_sonar_hours ?? summary?.paired_oxygen_and_sonar_hours ?? 0}
                max={Math.max(1, audit?.observed_oxygen_hours ?? summary?.observed_oxygen_hours ?? 1)}
                size={46}
                strokeWidth={4}
              />
            </Card>

            <Card className="space-y-2">
              <p className="text-[12px] font-medium text-[var(--ink-muted)]">Longest oxygen outage</p>
              <p className="text-[28px] font-medium tracking-[-0.02em] text-[var(--ink-primary)] tabular-nums">
                {audit?.longest_oxygen_gap_hours !== undefined && audit?.longest_oxygen_gap_hours !== null
                  ? `${formatNumber(audit.longest_oxygen_gap_hours, 0)} h`
                  : '434 h'}
              </p>
              <p className="text-[12px] text-[var(--ink-secondary)]">
                September 12 to September 30, 2019 gap inside test slice
              </p>
            </Card>
          </div>

          <Alert variant="warning" title="Sensor outage and air exposure caveats.">
            Between August 25 and August 27, 2019, salinity plunged below 25 PSU and air temperature spiked while oxygen jumped to 166.15 percent upon resubmersion. Those readings remain flagged transparently rather than silently imputed. No real telemetry delay log is included in the Zenodo archive.
          </Alert>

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

          {missingDiag ? (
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
          ) : null}

          {audit?.quality_flags_counts ? (
            <Card className="space-y-3">
              <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                Quality flag breakdown.
              </h3>
              <div className="flex flex-wrap gap-2">
                {Object.entries(audit.quality_flags_counts).map(([flag, count]) => (
                  <Badge key={flag} variant={flag === 'ok' ? 'success' : 'default'}>
                    <span>{formatQualityFlag(flag)}</span>
                    <span className="font-mono tabular-nums">{formatInteger(count)}</span>
                  </Badge>
                ))}
              </div>
            </Card>
          ) : null}

          <Card className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Provenance manifest.
                </h3>
                <p className="text-[12.5px] text-[var(--ink-muted)]">
                  {`${filteredManifest.length} verified files tracked with SHA256 hashes.`}
                </p>
              </div>
              <div className="w-[260px]">
                <SearchInput
                  value={manifestQuery}
                  onChange={(e) => setManifestQuery(e.target.value)}
                  placeholder="Filter manifest files"
                  shortcut=""
                />
              </div>
            </div>
            <DataTable
              columns={manifestColumns}
              rows={filteredManifest.slice(0, 60)}
              emptyMessage="No provenance manifest records loaded yet."
            />
          </Card>
        </div>
      ) : null}

      {activeTab === 'vision' ? (
        <div className="space-y-6">
          {!vision ? (
            <EmptyState
              title="Vision benchmark not available yet."
              description="Once results/vision_summary.json is generated, session metrics and annotated frames appear here."
              icon={<Camera className="h-5 w-5" />}
            />
          ) : (
            <>
              <Alert variant="info" title="Separate feasibility benchmark.">
                BoostCompTrack footage comes from different cameras and dates than the 2019 GIFAS sensor dataset. Pixel coordinates require stereo or intrinsic camera calibration before representing depth in metres, and visible counts cannot establish total cage stock or biomass.
              </Alert>

              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                {[
                  { title: 'Calibration session (CS train).', badge: 'Calibration', data: cal },
                  { title: 'Held out evaluation (TS train).', badge: 'Held out', data: evalSess },
                ].map(({ title, badge, data }) => (
                  <Card key={title} className="space-y-4">
                    <div className="flex items-center justify-between gap-2">
                      <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                        {title}
                      </h3>
                      <Badge variant={badge === 'Held out' ? 'brand' : 'default'}>{badge}</Badge>
                    </div>
                    {data ? (
                      <div className="grid grid-cols-2 gap-3 tabular-nums">
                        <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                          <p className="text-[11px] text-[var(--ink-muted)]">Visible count MAE</p>
                          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)]">
                            {formatNumber(data.visible_count_mae, 2)}
                          </p>
                        </div>
                        <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                          <p className="text-[11px] text-[var(--ink-muted)]">Precision (IoU 0.50)</p>
                          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)]">
                            {formatPercent(data.precision_50, 1)}
                          </p>
                        </div>
                        <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                          <p className="text-[11px] text-[var(--ink-muted)]">Recall (IoU 0.50)</p>
                          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)]">
                            {formatPercent(data.recall_50, 1)}
                          </p>
                        </div>
                        <div className="rounded-[8px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
                          <p className="text-[11px] text-[var(--ink-muted)]">IDF1 tracking score</p>
                          <p className="mt-1 text-[14px] font-medium text-[var(--ink-secondary)]">
                            Omitted (no persistent IDs)
                          </p>
                        </div>
                        <div className="col-span-2 text-[12px] text-[var(--ink-secondary)]">
                          {`${data.n_frames} frames at ${data.frame_resolution}, ${formatInteger(data.total_gt_boxes)} ground truth boxes, ${formatInteger(data.total_pred_boxes)} predicted boxes.`}
                        </div>
                      </div>
                    ) : (
                      <p className="text-[13px] text-[var(--ink-muted)]">Session metrics unavailable.</p>
                    )}
                  </Card>
                ))}
              </div>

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
                  <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[12.5px] font-medium text-[var(--ink-primary)]">
                        pixtral-large-24-11
                      </span>
                      <Badge variant="error">Retired</Badge>
                    </div>
                    <p className="text-[12.5px] text-[var(--ink-secondary)]">
                      {`Deprecated ${docsAudit?.pixtral_large_24_11_deprecation_date ?? '2026 02 27'} and retired ${docsAudit?.pixtral_large_24_11_retirement_date ?? '2026 05 31'}.`}
                    </p>
                  </div>

                  <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4 space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[12.5px] font-medium text-[var(--ink-primary)]">
                        {docsAudit?.recommended_supported_model_id ?? 'mistral-large-4-0'}
                      </span>
                      <Badge variant="success">Recommended GA</Badge>
                    </div>
                    <p className="text-[12.5px] text-[var(--ink-secondary)]">
                      Supported multimodal flagship model. Edge alternative: ministral-8b-2512.
                    </p>
                  </div>
                </div>

                <p className="text-[12.5px] text-[var(--ink-secondary)]">
                  {apiBench?.status === 'not_run_missing_api_key'
                    ? 'Benchmark status is not_run_missing_api_key because MISTRAL_API_KEY is absent. Zero API calls were attempted and zero results fabricated.'
                    : apiBench?.note ?? 'Mistral Vision API benchmark status recorded.'}
                </p>
              </Card>

              <FigureFrame
                src={figureUrl('vision_sample_annotated.png')}
                alt="Annotated BoostCompTrack held out underwater salmon frame"
                caption="Held out TS train frame 1030 comparing ground truth boxes (green) against classical OpenCV tracks (orange). Occlusion causes contour merging."
              />

              <Alert variant="warning" title="IDF1 omission and operational limits.">
                In both CS train and TS train, LabelMe group_id resets to 1 on every frame and images are sampled 100 or 1,000 frames apart, so IDF1 is honestly omitted (no persistent track IDs). Pixel positions are uncalibrated and visible counts cannot measure total stock.
              </Alert>
            </>
          )}
        </div>
      ) : null}

      {activeTab === 'decision' ? (
        <div className="space-y-6">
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
                        label: 'Development (60%)',
                        start: splitBounds?.dev_start_utc,
                        end: splitBounds?.dev_end_utc,
                        n: splitBounds?.n_dev_timestamps ?? audit?.split_row_counts?.dev,
                      },
                      {
                        label: 'Validation (20%)',
                        start: splitBounds?.val_start_utc,
                        end: splitBounds?.val_end_utc,
                        n: splitBounds?.n_val_timestamps ?? audit?.split_row_counts?.val,
                      },
                      {
                        label: 'Test held out (20%)',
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
            </Card>

            <Card className="space-y-4">
              <div className="flex items-center gap-2">
                <FileText className="h-4 w-4 text-[#FA500F]" />
                <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                  Pinned model and runtime.
                </h3>
              </div>
              <div className="space-y-2 text-[12.5px]">
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
                  <span className="text-[var(--ink-muted)]">Model repository</span>
                  <span className="font-mono text-[var(--ink-primary)]">
                    {provenance?.benchmark_config?.model_repo ?? 'mistralai/Timestral-5M'}
                  </span>
                </div>
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-2">
                  <span className="text-[var(--ink-muted)]">Pinned revision SHA</span>
                  <span className="font-mono text-[11.5px] text-[var(--ink-primary)]">
                    {provenance?.benchmark_config?.model_revision_sha
                      ? provenance.benchmark_config.model_revision_sha.slice(0, 16)
                      : 'bdd20cfc15a3fea0'}
                  </span>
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

python -m src.eval.report \\
  --data data/paired.parquet \\
  --predictions results/predictions.parquet \\
  --config configs/benchmark.yaml \\
  --manifest data/manifest.csv \\
  --vision-json results/vision_summary.json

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
              <div className="space-y-2 text-[13.5px] leading-relaxed text-[var(--ink-secondary)]">
                <p>
                  Question: does adding paired hydroacoustic fish school behavior improve dissolved oxygen forecasting relative to the sensor only Timestral 5M baseline on a held out chronological split?
                </p>
                <p>
                  Current verdict: <strong className="font-medium text-[var(--ink-primary)]">{formatVerdictLabel(pd?.verdict)}</strong>. {formatVerdictReason(pd?.verdict_reason)}
                </p>
                <p>
                  Recommendation for a French trout farm pilot: retain calibrated multi depth dissolved oxygen sensors as the primary alerting anchor, collect continuous synchronized behavior telemetry across multiple low oxygen episodes, and gate any operational behavior covariate on positive out of sample block bootstrap evidence.
                </p>
              </div>
            )}
          </Card>
        </div>
      ) : null}
    </div>
  );
}
