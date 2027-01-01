import { useMemo } from 'react';
import { Cpu, Layers, ShieldAlert, ShieldCheck, Wrench } from 'lucide-react';
import type {
  IotOpsComparison,
  ProductionReadinessGap,
  SafetySupervisorData,
} from '../lib/types';
import { formatInteger, formatNumber, formatPercent, formatSigned } from '../lib/format';
import { Alert, Badge, Card, DataTable, EmptyState, type DataTableColumn } from './ui';
import { FigureFrame } from './FigureFrame';

interface ScorecardRow {
  id: string;
  scenario: string;
  metric: string;
  naive: string;
  supervisor: string;
  tone: 'win' | 'tradeoff' | 'neutral';
}

interface AblationRow {
  id: string;
  model: string;
  role: string;
  mae: Array<number | null>;
}

interface DeltaRow {
  id: string;
  label: string;
  cells: Array<IotOpsComparison | null>;
}

const ABLATION_MODEL_LABELS: Record<string, { label: string; role: string }> = {
  P: { label: 'Persistence', role: 'Baseline' },
  X_res_sensor_only: { label: 'X res sensor only', role: 'XGBoost residual' },
  X_res_with_ops: { label: 'X res with ops', role: 'XGBoost residual plus ops' },
  T0_5M: { label: 'Timestral 5M zero shot', role: 'Foundation model' },
  T1_5M_sensor: { label: 'Timestral 5M sensor', role: 'Past covariates, sensors' },
  T1_5M_with_ops: { label: 'Timestral 5M with ops', role: 'Past covariates, sensors plus ops' },
  X_res_ops_informative_only: { label: 'X res ops informative only', role: 'Sensitivity' },
  X_res_ops_recency_only: { label: 'X res ops recency only', role: 'Sensitivity' },
  X_res_ops_flags_only: { label: 'X res ops flags only', role: 'Sensitivity' },
};

const DELTA_LABELS: Record<string, string> = {
  X_res_sensor_only_minus_with_ops: 'X res: sensor only minus with ops',
  T1_5M_sensor_minus_with_ops: 'Timestral 5M: sensor minus with ops',
  X_res_sensor_only_minus_ops_flags_only: 'X res: sensor only minus flags only',
};

function verdictLabel(verdict: string | undefined): string {
  if (verdict === 'ops_harmful') return 'Ops harmful';
  if (verdict === 'inconclusive') return 'Inconclusive';
  if (verdict === 'ops_helpful') return 'Ops helpful';
  return verdict ? verdict.replace(/_/g, ' ') : 'n/a';
}

function toneCell(value: string, tone: ScorecardRow['tone']) {
  const cls =
    tone === 'win'
      ? 'text-[var(--success-text)]'
      : tone === 'tradeoff'
        ? 'text-[var(--error-text)]'
        : 'text-[var(--ink-primary)]';
  return <span className={`font-medium tabular-nums ${cls}`}>{value}</span>;
}

const ARCHITECTURE_LAYERS = [
  {
    id: 'layer1',
    badge: 'Layer 1',
    title: 'Fault isolation and dual probe voting.',
    body: 'A causal health monitor isolates outage, flatline, out of range, step, depth loss, and air exposure readings. Paired probes vote on drift before any reading is trusted.',
  },
  {
    id: 'layer2',
    badge: 'Layer 2',
    title: 'Automated ops covariates.',
    body: 'Pump, feeding, and maintenance state should arrive from PLC signals, not phone notes. The Oman 1 min ablation shows why manual logs were not enough.',
  },
  {
    id: 'layer3',
    badge: 'Layer 3',
    title: 'Silent pre boost and fail safe human alarm.',
    body: 'The calibrated forecast triggers a quiet pre emptive boost. Uncorroborated crashes below critical page immediately at 0 tick delay unless an independent physical signal confirms fault.',
  },
] as const;

export interface ProductionReadinessChecklistProps {
  gaps: ProductionReadinessGap[];
}

export function ProductionReadinessChecklist({ gaps }: ProductionReadinessChecklistProps) {
  const rows = useMemo(() => gaps.map((g, idx) => ({ ...g, id: `gap-${idx}` })), [gaps]);

  const columns: DataTableColumn<(typeof rows)[number]>[] = [
    {
      key: 'item',
      header: 'Capability',
      render: (r) => <span className="text-[12.5px] font-medium">{r.item}</span>,
    },
    {
      key: 'verified',
      header: 'Offline status',
      render: (r) =>
        r.verified_offline ? (
          <Badge variant="success">Verified offline</Badge>
        ) : (
          <Badge variant="error">Not verified</Badge>
        ),
    },
    {
      key: 'blocks',
      header: 'Blocks 99.9% / 0 FA',
      render: (r) =>
        r.blocks_99_9_percent_zero_false_alarm_autonomy ? (
          <Badge variant="brand">Blocks</Badge>
        ) : (
          <Badge variant="default">Does not block</Badge>
        ),
    },
    {
      key: 'evidence',
      header: 'Evidence',
      render: (r) => <span className="text-[12px] text-[var(--ink-secondary)]">{r.evidence}</span>,
    },
    {
      key: 'required',
      header: 'Still required',
      render: (r) => (
        <span className="text-[12px] text-[var(--ink-secondary)]">{r.still_required}</span>
      ),
    },
  ];

  return (
    <Card className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <ShieldAlert className="h-4 w-4 text-[#FA500F]" />
        <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
          Production readiness gap checklist.
        </h3>
      </div>
      <Alert variant="error" title="99.9% recall with 0 false alarms is not supported offline.">
        Offline replay on real archives cannot certify that claim. It needs hardwired 1 s PLC
        interlocks (flow switch, pump current, LOX tank pressure) and co located dual probes, plus
        closed loop validation across several farms and seasons.
      </Alert>
      {rows.length === 0 ? (
        <EmptyState
          title="No readiness gaps exported yet."
          description="Run the safety supervisor benchmark and the web export."
        />
      ) : (
        <DataTable columns={columns} rows={rows} />
      )}
    </Card>
  );
}

export interface SafetySupervisorPanelProps {
  data: SafetySupervisorData | null;
  figureUrl: (name: string) => string;
}

export function SafetySupervisorPanel({ data, figureUrl }: SafetySupervisorPanelProps) {
  const summary = data?.summary;
  const head = summary?.headline_before_after;
  const testWin = summary?.preore_oxygen?.test_window;
  const faults = summary?.preore_faults;
  const gifasHead = summary?.gifas?.raw_10min?.headline;
  const augEvent = summary?.gifas?.aug_event;
  const gifasOutage = summary?.gifas?.raw_10min?.outage_episodes;
  const tier1 = summary?.preore_oxygen?.tier1_silent_preboost?.dev_val_p10;
  const ablation = data?.iot_ops_ablation?.ablation;
  const plc = data?.plc_interlock_verification;

  const scorecardRows = useMemo<ScorecardRow[]>(() => {
    if (!summary) return [];
    const naive85 = testWin?.naive_alarms?.['8.5'];
    const naive70 = testWin?.naive_alarms?.['7.0'];
    const crit = testWin?.critical_episodes;
    const ci = crit?.supervisor_capture_ci95;
    const drift = faults?.exit_no3_drift;
    const death = faults?.exit_depth_death;
    const combined = faults?.combined_fault_isolation;
    return [
      {
        id: 'iso',
        scenario: 'All real fault episodes (Preore and GIFAS)',
        metric: 'Fault episodes isolated',
        naive: `0/${head?.fault_episodes_total ?? 16}`,
        supervisor: `${head?.fault_episodes_isolated ?? 0}/${head?.fault_episodes_total ?? 16}`,
        tone: 'win',
      },
      {
        id: 'pages',
        scenario: 'Preore test window (13.8 d)',
        metric: 'Human pages per day',
        naive: `${formatNumber(naive85?.alarm_onsets_per_day, 2)} (8.5 mg/L), ${formatNumber(naive70?.alarm_onsets_per_day, 2)} (7.0 mg/L)`,
        supervisor: formatNumber(testWin?.supervisor?.human_pages_per_day, 2),
        tone: 'win',
      },
      {
        id: 'critical',
        scenario: 'Preore test window (13.8 d)',
        metric: 'Critical capture below 7.0 mg/L (0 tick bypass)',
        naive: `${crit?.naive_7_0_captured ?? 0}/${crit?.n_episodes ?? 0}`,
        supervisor: `${crit?.supervisor_captured ?? 0}/${crit?.n_episodes ?? 0}${
          ci ? ` (95% CI ${formatPercent(ci[0], 0)} to ${formatPercent(ci[1], 0)})` : ''
        }`,
        tone: 'win',
      },
      {
        id: 'silent',
        scenario: 'Preore full window (68.8 d), Tier 1 forecast',
        metric: 'Silent preemption with zero human pages',
        naive: formatPercent(tier1?.naive_reactive_preemption_rate ?? head?.silent_preemption_rate_naive, 1),
        supervisor: `${formatPercent(tier1?.supervisor_gated_replay?.preemption_rate ?? head?.silent_preemption_rate_supervisor, 1)} (${tier1?.supervisor_gated_replay?.episodes_preempted ?? 0}/${tier1?.episodes_total ?? 0}), ${tier1?.human_pages_from_tier1 ?? 0} pages`,
        tone: 'win',
      },
      {
        id: 'gifas-air',
        scenario: 'GIFAS real air exposure (47.7 h, Aug 2019)',
        metric: 'Pages inside the exposure window',
        naive: formatInteger(augEvent?.naive_60_pct_page_onsets_in_window),
        supervisor: formatInteger(augEvent?.supervisor_human_pages_in_window),
        tone: 'win',
      },
      {
        id: 'gifas-outage',
        scenario: 'GIFAS real outages (longest 434 h)',
        metric: 'Outage episodes isolated',
        naive: '0 alerts, silently blind',
        supervisor: `${gifasOutage?.n_detected ?? 0}/${gifasOutage?.n_episodes ?? 0}, tick recall ${formatPercent(gifasOutage?.per_tick_recall, 1)}`,
        tone: 'win',
      },
      {
        id: 'gifas-pages',
        scenario: 'GIFAS 134 d raw replay (60% sat)',
        metric: 'Pages inside labelled faults',
        naive: `${gifasHead?.naive_pages_inside_labeled_faults ?? 0} of ${gifasHead?.naive_page_onsets ?? 0} pages`,
        supervisor: `${gifasHead?.supervisor_pages_inside_labeled_faults ?? 0} of ${gifasHead?.supervisor_page_onsets ?? 0} pages`,
        tone: 'win',
      },
      {
        id: 'no3',
        scenario: 'Preore EXIT-NO3 drift',
        metric: 'Isolation latency and tick recall',
        naive: `None, ${formatInteger(faults?.naive_exit_no3_above_20_mg_l?.alarm_onsets)} high nitrate alarms`,
        supervisor: `${formatInteger(drift?.latency_minutes_vs_label_onset)} min, ${formatPercent(drift?.per_tick_recall, 1)}`,
        tone: 'win',
      },
      {
        id: 'depth',
        scenario: 'Preore EXIT-Depth death',
        metric: 'Isolation latency and tick recall',
        naive: 'None',
        supervisor: `${formatInteger(death?.latency_ticks_from_first_missing_tick)} ticks, ${formatPercent(death?.per_tick_recall, 1)}`,
        tone: 'win',
      },
      {
        id: 'entrance',
        scenario: 'Healthy ENTRANCE probes',
        metric: 'False NO3 or ODO drift tickets',
        naive: 'n/a',
        supervisor: `${formatInteger(
          (faults?.entrance_probe_tickets?.false_drift_tickets_on_entrance_probes ?? 0) +
            (faults?.odo_pair_false_drift_tickets ?? 0)
        )} (combined ${formatPercent(combined?.episode_recall, 0)} episode recall)`,
        tone: 'win',
      },
    ];
  }, [summary, testWin, faults, head, tier1, augEvent, gifasHead, gifasOutage]);

  const horizons = useMemo(
    () => (ablation?.horizons_min && ablation.horizons_min.length > 0 ? ablation.horizons_min : [5, 15, 30, 60]),
    [ablation]
  );

  const ablationRows = useMemo<AblationRow[]>(() => {
    const mae = ablation?.mae_mgL;
    if (!mae) return [];
    const order = [...(ablation?.models ?? []), ...(ablation?.sensitivity_models ?? [])];
    return order
      .filter((m) => mae[m])
      .map((m) => ({
        id: m,
        model: ABLATION_MODEL_LABELS[m]?.label ?? m.replace(/_/g, ' '),
        role: ABLATION_MODEL_LABELS[m]?.role ?? 'Model',
        mae: horizons.map((h) => mae[m]?.[String(h)] ?? null),
      }));
  }, [ablation, horizons]);

  const deltaRows = useMemo<DeltaRow[]>(() => {
    const comps = ablation?.comparisons_sensor_minus_ops;
    if (!comps) return [];
    return Object.keys(DELTA_LABELS).map((key) => ({
      id: key,
      label: DELTA_LABELS[key],
      cells: horizons.map((h) => comps[String(h)]?.[key] ?? null),
    }));
  }, [ablation, horizons]);

  if (!data || !summary) {
    return (
      <EmptyState
        title="Safety supervisor bundle not exported yet."
        description="Run the safety benchmark and the web export to render this panel."
      />
    );
  }

  const scorecardColumns: DataTableColumn<ScorecardRow>[] = [
    {
      key: 'scenario',
      header: 'Scenario',
      render: (r) => <span className="text-[12.5px] font-medium">{r.scenario}</span>,
    },
    {
      key: 'metric',
      header: 'Metric',
      render: (r) => <span className="text-[12.5px] text-[var(--ink-secondary)]">{r.metric}</span>,
    },
    {
      key: 'naive',
      header: 'Naive single probe',
      render: (r) => <span className="text-[12.5px] tabular-nums">{r.naive}</span>,
    },
    {
      key: 'supervisor',
      header: '3 layer supervisor',
      render: (r) => toneCell(r.supervisor, r.tone),
    },
  ];

  const ablationColumns: DataTableColumn<AblationRow>[] = [
    {
      key: 'model',
      header: 'Model',
      render: (r) => <span className="text-[12.5px] font-medium">{r.model}</span>,
    },
    {
      key: 'role',
      header: 'Role',
      render: (r) => <span className="text-[12px] text-[var(--ink-secondary)]">{r.role}</span>,
    },
    ...horizons.map<DataTableColumn<AblationRow>>((h, i) => ({
      key: `mae-${h}`,
      header: `MAE ${h} min`,
      align: 'right',
      render: (r) => <span className="tabular-nums">{formatNumber(r.mae[i], 3)}</span>,
    })),
  ];

  const deltaColumns: DataTableColumn<DeltaRow>[] = [
    {
      key: 'label',
      header: 'Paired comparison (mg/L)',
      render: (r) => <span className="text-[12.5px] font-medium">{r.label}</span>,
    },
    ...horizons.map<DataTableColumn<DeltaRow>>((h, i) => ({
      key: `delta-${h}`,
      header: `${h} min`,
      align: 'right',
      render: (r) => {
        const c = r.cells[i];
        if (!c) return <span className="text-[var(--ink-muted)]">n/a</span>;
        return (
          <span className="tabular-nums">
            {formatSigned(c.mean, 3)} <span className="text-[11px] text-[var(--ink-muted)]">{verdictLabel(c.verdict)}</span>
          </span>
        );
      },
    })),
  ];

  const eventsTest = ablation?.split?.events_in_test ?? {};
  const pumpWindows =
    (ablation?.split?.events_in_train?.pump_closed_windows ?? 0) +
    (eventsTest.pump_closed_windows ?? 0);

  return (
    <div className="space-y-6">
      <Card className="space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Layers className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              3 layer safety supervisor architecture.
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="brand">EXP-014</Badge>
            <Badge variant="default">Offline replay</Badge>
            {summary.causal_invariance?.passed ? (
              <Badge variant="success">Causal invariance passed</Badge>
            ) : null}
          </div>
        </div>
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {ARCHITECTURE_LAYERS.map((layer) => (
            <div
              key={layer.id}
              className="space-y-1.5 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-4"
            >
              <Badge variant="default">{layer.badge}</Badge>
              <p className="text-[13.5px] font-medium text-[var(--ink-primary)]">{layer.title}</p>
              <p className="text-[12px] leading-relaxed text-[var(--ink-secondary)]">{layer.body}</p>
            </div>
          ))}
        </div>
        <div className="h-1 w-full rounded-full bg-gradient-to-r from-[#FFD800] via-[#FA500F] to-[#E51300]" />
        <p className="text-[12px] text-[var(--ink-muted)]">{summary.disclaimer}</p>
      </Card>

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-[var(--success-text)]" />
          <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
            Before and after scorecard.
          </h3>
        </div>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
            <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Fault episodes isolated</p>
            <p className="mt-1 text-[22px] font-medium text-[var(--success-text)] tabular-nums">
              {`${head?.fault_episodes_isolated ?? 0}/${head?.fault_episodes_total ?? 0}`}
            </p>
            <p className="text-[11px] text-[var(--ink-secondary)]">Naive single probe: 0/{head?.fault_episodes_total ?? 16}</p>
          </div>
          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
            <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Human pages per day</p>
            <p className="mt-1 text-[22px] font-medium text-[var(--success-text)] tabular-nums">
              {formatNumber(head?.human_pages_per_day_test_supervisor, 2)}
            </p>
            <p className="text-[11px] text-[var(--ink-secondary)] tabular-nums">
              Naive at 8.5 mg/L: {formatNumber(head?.human_pages_per_day_test_naive_8_5, 2)}
            </p>
          </div>
          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
            <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Silent preemption</p>
            <p className="mt-1 text-[22px] font-medium text-[var(--success-text)] tabular-nums">
              {formatPercent(head?.silent_preemption_rate_supervisor, 1)}
            </p>
            <p className="text-[11px] text-[var(--ink-secondary)]">0 human pages from Tier 1</p>
          </div>
          <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
            <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Critical capture below 7.0 mg/L</p>
            <p className="mt-1 text-[22px] font-medium text-[var(--success-text)] tabular-nums">
              {`${testWin?.critical_episodes?.supervisor_captured ?? 0}/${testWin?.critical_episodes?.n_episodes ?? 0}`}
            </p>
            <p className="text-[11px] text-[var(--ink-secondary)] tabular-nums">
              {`0 tick delay (naive: ${testWin?.critical_episodes?.naive_7_0_captured ?? 0}/${testWin?.critical_episodes?.n_episodes ?? 0})`}
            </p>
          </div>
        </div>
        <DataTable columns={scorecardColumns} rows={scorecardRows} emptyMessage="No scorecard rows exported." />
        <Alert variant="warning" title="Fail safe capture closes the miss gap, but hardware corroboration is still required.">
          With fail safe critical bypass enabled, the supervisor captured 6 of 6 critical episodes
          below 7.0 mg/L on the Preore test window (8 of 8 full archive) at 0 tick delay while
          keeping 16 of 16 fault isolation, 18 of 26 (69.2%) silent pre boost, and 0 spurious GIFAS
          air exposure pages. Preore test human pages rose from 0.29 (v0.3.0) to 0.51 per day (6
          critical drops plus 1 dual probe corroborated warning), still below naive at 8.5 mg/L
          (1.16 per day) and slightly above naive at 7.0 mg/L (0.44 per day). All 8 archive drops
          below 7.0 mg/L fall between 08:00 and 11:40 UTC alongside recurring ENTRANCE lifts, so
          distinguishing real crashes from unlogged probe lifts still requires dual co located
          probes or a hardwired switch.
        </Alert>
      </Card>

      {plc ? (
        <Card className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#FA500F]" />
              <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
                Layer 1 PLC interlock readiness.
              </h3>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="brand">{plc.experiment ?? 'EXP-015'}</Badge>
              <Badge variant="default">Offline hardware emulation</Badge>
              {plc.stdlib_only ? <Badge variant="teal">Stdlib only</Badge> : null}
              {plc.overall_passed ? (
                <Badge variant="success">Passed</Badge>
              ) : (
                <Badge variant="error">Check failed</Badge>
              )}
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Scenarios passed</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--success-text)] tabular-nums">
                {`${plc.scenarios_passed ?? 0}/${plc.scenarios_total ?? 0}`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">2oo2 / 1oo2 voting</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">Mean latency</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {`${formatNumber(plc.latency_benchmark?.mean_ms_per_tick, 4)} ms`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">Per scan tick</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">p99 latency</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--success-text)] tabular-nums">
                {`${formatNumber(plc.latency_benchmark?.p99_ms_per_tick, 4)} ms`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">Target under 1.0 ms</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11.5px] font-medium text-[var(--ink-muted)]">AI gating</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)]">None</p>
              <p className="text-[11px] text-[var(--ink-secondary)]">0 tick hardwired override</p>
            </div>
          </div>
          <p className="text-[12px] leading-relaxed text-[var(--ink-muted)]">
            {plc.disclaimer ??
              'Offline deterministic hardware emulation only. Not yet wired to physical 1 s PLC switches or co located dual probes on a live trout farm.'}
          </p>
        </Card>
      ) : null}

      <Card className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Wrench className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[17px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Oman 1 min operational covariate ablation.
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Badge variant="brand">EXP-013</Badge>
            <Badge variant="default">Real telemetry</Badge>
            <Badge variant="default">No reconstructed oxygen</Badge>
          </div>
        </div>
        <p className="text-[12.5px] text-[var(--ink-muted)]">
          {`Segment ${formatInteger(ablation?.segment_rows)} rows at 1 min cadence, test split ${formatInteger(ablation?.split?.test_rows)} rows. MAE in mg/L, lower is better.`}
        </p>
        <DataTable columns={ablationColumns} rows={ablationRows} emptyMessage="No ablation rows exported." />
        <DataTable columns={deltaColumns} rows={deltaRows} emptyMessage="No paired comparisons exported." />
        <Alert variant="error" title="Null verdict: no supported operational lift.">
          {`Manual phone notes missed every pump shutoff: ${formatInteger(pumpWindows)} pump closed windows overlap the live telemetry, and only ${formatInteger(eventsTest.feeding_windows)} feeding window and ${formatInteger(eventsTest.water_change_windows)} water change windows fall in the test split. The XGBoost with ops model is significantly worse at 5, 15, and 30 min, and Timestral differences are indistinguishable from zero. `}
          The likely cause is the three minutes since features, which drift out of the training
          range. This is a null result for this dataset, not proof that events never matter.
          Automated PLC signals (pump current, flow switch, valve position) are required to test the
          idea properly.
        </Alert>
      </Card>

      <ProductionReadinessChecklist gaps={data.production_readiness_gaps ?? summary.production_readiness_gaps ?? []} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <FigureFrame
          src={figureUrl('safety_layers_benchmark.png')}
          alt="Before and after benchmark of the three layer safety supervisor against a naive single probe alarm"
          caption="Safety layers benchmark: human pages, critical capture, and silent preemption for the naive alarm and the supervisor."
        />
        <FigureFrame
          src={figureUrl('fault_isolation_timeline.png')}
          alt="Timeline of real fault episodes isolated by the causal sensor health monitor"
          caption="Fault isolation timeline across Preore and GIFAS real archives (16 of 16 episodes isolated)."
        />
        <FigureFrame
          src={figureUrl('iot_ops_events.png')}
          alt="Oman 1 min telemetry with logged operator events overlaid"
          caption="Oman 1 min telemetry with operator logged events. No pump shutoff overlaps the live readings."
        />
      </div>
    </div>
  );
}
