import { useMemo } from 'react';
import { Activity, Cpu, Gauge, Globe2, ShieldAlert } from 'lucide-react';
import type {
  ExternalValidationData,
  MpcBenchmarkData,
  VirtualProbeData,
} from '../lib/types';
import { formatInteger, formatNumber, formatPercent, formatSigned } from '../lib/format';
import { Alert, Badge, Card, DataTable, EmptyState, type DataTableColumn } from './ui';
import { FigureFrame } from './FigureFrame';

export interface IndustrialParityPanelsProps {
  virtualProbe: VirtualProbeData | null;
  mpcBenchmark: MpcBenchmarkData | null;
  externalValidation: ExternalValidationData | null;
  figureUrl: (name: string) => string;
  section?: 'probe-mpc' | 'external' | 'all';
}

const SCENARIO_LABELS: Record<string, string> = {
  nominal_real_inlet: 'Nominal real inlet',
  probe_a_negative_biofouling: 'Probe A drift minus 1.2 mg/L',
  probe_a_positive_fouling_masked_drop: 'Probe A drift plus 1.2 mg/L',
  sudden_pump_flow_loss: 'Sudden 65% pump flow loss',
};

function VirtualProbeCard({
  data,
  figureUrl,
}: {
  data: VirtualProbeData | null;
  figureUrl: (name: string) => string;
}) {
  const plc = data?.plc_interlock_verification;
  const modbus = data?.modbus_map;
  const drift = data?.injected_drift_evaluation;
  const valM = data?.validation_metrics;
  const testM = data?.clean_preore_test_metrics;
  const selectedGain = useMemo(
    () => (data?.ekf_gain_ablation ?? []).find((r) => r.setting === 'anchored_ekf_q1e4'),
    [data?.ekf_gain_ablation]
  );
  const unanchoredGain = useMemo(
    () => (data?.ekf_gain_ablation ?? []).find((r) => r.setting === 'unanchored_kf_q2e1'),
    [data?.ekf_gain_ablation]
  );

  const driftColumns: DataTableColumn<{
    id: string;
    metric: string;
    value: string;
    note: string;
  }>[] = [
    {
      key: 'metric',
      header: 'Metric',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{r.metric}</span>,
    },
    {
      key: 'value',
      header: 'Measured',
      align: 'right',
      render: (r) => (
        <span className="font-mono font-medium tabular-nums text-[var(--teal-text)]">{r.value}</span>
      ),
    },
    {
      key: 'note',
      header: 'Interpretation',
      render: (r) => <span className="text-[12px] text-[var(--ink-secondary)]">{r.note}</span>,
    },
  ];

  const summaryRows = useMemo(() => {
    if (!data) return [];
    const lat = plc?.latency_benchmark;
    return [
      {
        id: 'val-mae',
        metric: 'Validation EKF MAE (mg/L)',
        value: formatNumber(valM?.ekf_mae_mg_l, 4),
        note: `${formatInteger(valM?.n_rows)} rows, ${valM?.false_drift_alarm_episodes ?? 0} false drift alarms`,
      },
      {
        id: 'test-mae',
        metric: 'Clean test EKF MAE (mg/L)',
        value: formatNumber(testM?.ekf_mae_mg_l, 4),
        note: `${testM?.clean_positive_drift_alarm_episodes ?? 0} positive, ${testM?.clean_negative_drift_alarm_episodes ?? 0} negative alarms from late summer shift`,
      },
      {
        id: 'drift-preserved',
        metric: 'Slow drift preserved in residual',
        value: `${formatNumber(selectedGain?.drift_preserved_pct, 1)}%`,
        note: `Anchored EKF vs ${formatNumber(unanchoredGain?.drift_preserved_pct, 1)}% for unanchored KF`,
      },
      {
        id: 'cusum-recall',
        metric: 'Directional CUSUM drift recall',
        value: `${drift?.directional_cusum_detected_count ?? 0}/${drift?.n_profiles ?? 0}`,
        note: `Vs ${drift?.fixed_high_14_0_positive_recall !== undefined ? `${Math.round(drift.fixed_high_14_0_positive_recall * 5)}/5` : 'n/a'} fixed above 14.0 mg/L positive alarm`,
      },
      {
        id: 'plc-scenarios',
        metric: 'PLC hybrid 2oo3 and 1oo2 scenarios',
        value: `${plc?.scenarios_passed ?? 0}/${plc?.scenarios_total ?? 0}`,
        note: `Mean ${formatNumber(lat?.mean_ms_per_tick, 4)} ms, p99 ${formatNumber(lat?.p99_ms_per_tick, 4)} ms per tick, zero AI gating`,
      },
    ];
  }, [data, valM, testM, selectedGain, unanchoredGain, drift, plc]);

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Cpu className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              EXP 016: Virtual third probe (EKF plus CUSUM), 2oo3 PLC, and Modbus map.
            </h3>
          </div>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            Physics mass balance virtual dissolved oxygen probe anchored tightly to Benson and Krause freshwater saturation so slow biofouling stays visible instead of being absorbed by the filter.
          </p>
        </div>
        <Badge variant="new">Real archive plus injected drift</Badge>
      </div>

      {!data ? (
        <EmptyState
          title="Virtual probe summary not exported yet."
          description="Run the export script to load EXP 016 metrics and figures."
        />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Clean val / test MAE</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {`${formatNumber(valM?.ekf_mae_mg_l, 2)} / ${formatNumber(testM?.ekf_mae_mg_l, 2)}`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">mg/L (causal diff 0.0)</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Drift recall vs fixed alarm</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                {`${drift?.directional_cusum_detected_count ?? 0}/${drift?.n_profiles ?? 0} vs 1/5`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">5/5 neg, 2/5 pos detected</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Hybrid PLC verification</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--success-text)] tabular-nums">
                {`${plc?.scenarios_passed ?? 0}/${plc?.scenarios_total ?? 0}`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">2oo3 hybrid and 1oo2 audit</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Modbus RTU map</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {`${modbus?.input_registers?.length ?? 0} IN / ${modbus?.holding_registers?.length ?? 0} OUT`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                {`${modbus?.coils?.length ?? 0} coils, int16 scale 0.01`}
              </p>
            </div>
          </div>

          <DataTable columns={driftColumns} rows={summaryRows} />

          {modbus ? (
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5 text-[12px] text-[var(--ink-secondary)]">
              <p className="font-medium text-[var(--ink-primary)]">
                {`${modbus.standard ?? 'IEC 61131-3 OpenPLC / Modbus RTU'} register contract (stdlib only).`}
              </p>
              <p className="mt-1">
                {`Profile: ${modbus.rs485_probe_profile?.reference_sensor ?? 'RS485 optical DO probe'} (${modbus.rs485_probe_profile?.default_serial ?? '9600 8N1'}). Scaled int16 inputs %IW0 to %IW5, outputs %QW0 to %QW4, coils %QX0.0 to %QX0.3 and %IX0.0 to %IX0.2, invalid sentinel ${modbus.rs485_probe_profile?.invalid_int16_sentinel ?? -32768}.`}
              </p>
            </div>
          ) : null}

          <Alert variant="warning" title="Honest morning probe lift caveat.">
            {data.preore_test_drops_audit?.honest_conclusion ??
              'Single probe physics residuals confirm an anomaly during all 6 test drops below 7.0 mg/L, yet cannot separate unlogged morning probe lifts from real pump stoppages without dual co located probes or a hardwired flow switch.'}
          </Alert>

          <FigureFrame
            src={figureUrl('virtual_probe_cusum.png')}
            alt="Preore physics virtual probe, injected biofouling CUSUM traces, and EKF drift preservation"
            caption="EXP 016: Anchored EKF virtual third probe preserves 99.5% of slow biofouling drift and catches 7 of 10 injected drift profiles, compared to 1 of 5 for a fixed high oxygen threshold."
          />
        </>
      )}
    </Card>
  );
}

function MpcBenchmarkCard({
  data,
  figureUrl,
}: {
  data: MpcBenchmarkData | null;
  figureUrl: (name: string) => string;
}) {
  const rows = useMemo(() => {
    if (!data?.metrics) return [];
    const list: Array<{
      id: string;
      scenario: string;
      controller: string;
      loxSavings: string;
      valveWear: string;
      warnMin: string;
      rmse: string;
      overrideOrDrift: string;
    }> = [];
    for (const sc of data.scenarios ?? []) {
      const m = data.metrics[sc.name];
      if (!m) continue;
      for (const ctrlId of ['industrial_pid_ff', 'fishstral_conformal_mpc', 'fishstral_mpc_2oo3']) {
        const c = m[ctrlId];
        if (!c) continue;
        const label =
          ctrlId === 'industrial_pid_ff'
            ? 'Industrial PID+FF'
            : ctrlId === 'fishstral_conformal_mpc'
            ? 'Conformal MPC (1 probe)'
            : 'Conformal MPC (2oo3)';
        const eventNote =
          c.plc_override_ticks > 0
            ? `PLC override ${c.plc_override_ticks} ticks (0 delay)`
            : c.drift_detected_tick !== null
            ? `Isolated ${c.faulted_probe ?? 'probe'} at tick ${formatInteger(c.drift_detected_tick)}`
            : 'None';
        list.push({
          id: `${sc.name}-${ctrlId}`,
          scenario: SCENARIO_LABELS[sc.name] ?? sc.name.replace(/_/g, ' '),
          controller: label,
          loxSavings: `${formatSigned(c.lox_savings_vs_pid_pct, 2)}%`,
          valveWear: `${formatSigned(c.valve_wear_reduction_vs_pid_pct, 2)}%`,
          warnMin: formatInteger(c.warning_min_below_8_5),
          rmse: formatNumber(c.tracking_rmse_mg_l, 3),
          overrideOrDrift: eventNote,
        });
      }
    }
    return list;
  }, [data]);

  const columns: DataTableColumn<(typeof rows)[number]>[] = [
    {
      key: 'scenario',
      header: 'Scenario',
      render: (r) => <span className="text-[12px] font-medium text-[var(--ink-primary)]">{r.scenario}</span>,
    },
    {
      key: 'controller',
      header: 'Controller',
      render: (r) => <span className="text-[12px] text-[var(--ink-secondary)]">{r.controller}</span>,
    },
    {
      key: 'lox',
      header: 'LOX savings vs PID',
      align: 'right',
      render: (r) => <span className="font-mono text-[12px] tabular-nums">{r.loxSavings}</span>,
    },
    {
      key: 'wear',
      header: 'Valve wear cut',
      align: 'right',
      render: (r) => <span className="font-mono text-[12px] tabular-nums">{r.valveWear}</span>,
    },
    {
      key: 'warn',
      header: 'Min below 8.5 mg/L',
      align: 'right',
      render: (r) => <span className="font-mono text-[12px] tabular-nums">{r.warnMin}</span>,
    },
    {
      key: 'rmse',
      header: 'RMSE',
      align: 'right',
      render: (r) => <span className="font-mono text-[12px] tabular-nums">{r.rmse}</span>,
    },
    {
      key: 'event',
      header: 'Fault or PLC event',
      render: (r) => <span className="text-[11.5px] text-[var(--ink-secondary)]">{r.overrideOrDrift}</span>,
    },
  ];

  const nom = data?.metrics?.nominal_real_inlet;
  const neg = data?.metrics?.probe_a_negative_biofouling;
  const pos = data?.metrics?.probe_a_positive_fouling_masked_drop;
  const flow = data?.metrics?.sudden_pump_flow_loss;

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Gauge className="h-4 w-4 text-[#0F766E]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              EXP 017: Industrial PID versus Fishstral Conformal MPC.
            </h3>
          </div>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            Deterministic physics raceway driven by untouched Preore test inlet forcing (13.75 days, 1 minute ticks) comparing reactive PID, feedforward PID+FF, single probe Conformal MPC, and 2oo3 drift resilient Conformal MPC.
          </p>
        </div>
        <Badge variant="new">Closed loop control simulation</Badge>
      </div>

      {!data ? (
        <EmptyState
          title="MPC benchmark summary not exported yet."
          description="Run the export script to load EXP 017 simulation results."
        />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Nominal LOX savings</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                {`${formatSigned(nom?.fishstral_mpc_2oo3?.lox_savings_vs_pid_pct, 2)}%`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                {`2oo3 vs PID (${formatSigned(nom?.fishstral_conformal_mpc?.lox_savings_vs_pid_pct, 2)}% 1 probe)`}
              </p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Neg fouling LOX cut</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--success-text)] tabular-nums">
                {`${formatSigned(neg?.fishstral_mpc_2oo3?.lox_savings_vs_pid_pct, 2)}%`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                {`Valve wear ${formatSigned(neg?.fishstral_mpc_2oo3?.valve_wear_reduction_vs_pid_pct, 2)}%`}
              </p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Pos fouling min below 8.5</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {`${formatInteger(pos?.fishstral_mpc_2oo3?.warning_min_below_8_5)} vs ${formatInteger(pos?.industrial_pid?.warning_min_below_8_5)}`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">2oo3 vs blinded PID minutes</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Flow loss PLC override</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {`0 tick / ${flow?.fishstral_mpc_2oo3?.plc_override_ticks ?? 0} ticks`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">Instant Layer 1 emergency open</p>
            </div>
          </div>

          <DataTable columns={columns} rows={rows} />

          <Alert variant="warning" title="Honest trade off: PID+FF nominal tracking and simulation scope.">
            {`On clean sensors, Industrial PID+FF achieved lower nominal RMSE against 9.0 mg/L (${formatNumber(nom?.industrial_pid_ff?.tracking_rmse_mg_l, 4)} mg/L, 0 min below 8.5 mg/L) than Conformal MPC (${formatNumber(nom?.fishstral_conformal_mpc?.tracking_rmse_mg_l, 4)} and ${formatNumber(nom?.fishstral_mpc_2oo3?.tracking_rmse_mg_l, 4)} mg/L, ${formatInteger(nom?.fishstral_conformal_mpc?.warning_min_below_8_5)} and ${formatInteger(nom?.fishstral_mpc_2oo3?.warning_min_below_8_5)} min in 8.13 to 8.50 mg/L). All runs are physics simulations rather than live fish validation.`}
          </Alert>

          <FigureFrame
            src={figureUrl('mpc_vs_pid_benchmark.png')}
            alt="Closed loop raceway benchmark comparing PID and Fishstral Conformal MPC"
            caption="EXP 017: Four scenario closed loop simulation showing oxygen consumption, valve travel, hypoxia protection, and instant Layer 1 PLC override under real Preore test inlet forcing."
          />
        </>
      )}
    </Card>
  );
}

function ExternalValidationCard({
  data,
  figureUrl,
}: {
  data: ExternalValidationData | null;
  figureUrl: (name: string) => string;
}) {
  const trialA = data?.causal_forecast_suites?.salmon_trial_a_hourly?.metrics_by_horizon;
  const trialB = data?.causal_forecast_suites?.salmon_trial_b_hourly?.metrics_by_horizon;
  const cure = data?.causal_forecast_suites?.cure4aqua_wp6_daily?.metrics_by_horizon;
  const feedA = data?.salmon_do_vs_feed_intake?.trial_contrasts?.Trial_A;
  const feedB = data?.salmon_do_vs_feed_intake?.trial_contrasts?.Trial_B;
  const pooled = data?.salmon_do_vs_feed_intake?.pooled_fixed_effect_ols;

  const forecastRows = useMemo(() => {
    if (!data) return [];
    return [
      {
        id: 'salmon-a-1h',
        suite: 'Salmon Trial A (1 h, n=1,737)',
        pMae: formatNumber(trialA?.h_1?.P?.mae, 3),
        tMae: formatNumber(trialA?.h_1?.T0_28M?.mae, 3),
        model: 'T0 28M',
        gain: trialA?.h_1?.P?.mae && trialA?.h_1?.T0_28M?.mae
          ? `${formatSigned(((trialA.h_1.T0_28M.mae - trialA.h_1.P.mae) / trialA.h_1.P.mae) * 100, 1)}%`
          : 'n/a',
      },
      {
        id: 'salmon-a-12h',
        suite: 'Salmon Trial A (12 h, n=1,737)',
        pMae: formatNumber(trialA?.h_12?.P?.mae, 3),
        tMae: formatNumber(trialA?.h_12?.T0_5M?.mae, 3),
        model: 'T0 5M',
        gain: trialA?.h_12?.P?.mae && trialA?.h_12?.T0_5M?.mae
          ? `${formatSigned(((trialA.h_12.T0_5M.mae - trialA.h_12.P.mae) / trialA.h_12.P.mae) * 100, 1)}%`
          : 'n/a',
      },
      {
        id: 'salmon-b-6h',
        suite: 'Salmon Trial B (6 h, n=1,476)',
        pMae: formatNumber(trialB?.h_6?.P?.mae, 3),
        tMae: formatNumber(trialB?.h_6?.T0_28M?.mae, 3),
        model: 'T0 28M',
        gain: trialB?.h_6?.P?.mae && trialB?.h_6?.T0_28M?.mae
          ? `${formatSigned(((trialB.h_6.T0_28M.mae - trialB.h_6.P.mae) / trialB.h_6.P.mae) * 100, 1)}%`
          : 'n/a',
      },
      {
        id: 'cure-1d',
        suite: 'Cure4Aqua WP6 (1 d, n=54)',
        pMae: formatNumber(cure?.h_1?.P?.mae, 3),
        tMae: formatNumber(cure?.h_1?.T1_5M?.mae, 3),
        model: 'T1 5M',
        gain: cure?.h_1?.P?.mae && cure?.h_1?.T1_5M?.mae
          ? `${formatSigned(((cure.h_1.T1_5M.mae - cure.h_1.P.mae) / cure.h_1.P.mae) * 100, 1)}%`
          : 'n/a',
      },
      {
        id: 'cure-3d',
        suite: 'Cure4Aqua WP6 (3 d, n=54)',
        pMae: formatNumber(cure?.h_3?.P?.mae, 3),
        tMae: formatNumber(cure?.h_3?.T0_5M?.mae, 3),
        model: 'T0 5M',
        gain: cure?.h_3?.P?.mae && cure?.h_3?.T0_5M?.mae
          ? `${formatSigned(((cure.h_3.T0_5M.mae - cure.h_3.P.mae) / cure.h_3.P.mae) * 100, 1)}%`
          : 'n/a',
      },
    ];
  }, [data, trialA, trialB, cure]);

  const rejectedRows = useMemo(() => {
    const audited = data?.datasets_audited ?? {};
    const ids = [
      'zenodo_19210095_fishpond',
      'mendeley_8s73jfvgr5_monteria_v3',
      'mendeley_3g2b4sh65m_monteria_v1',
    ];
    return ids
      .filter((id) => audited[id])
      .map((id) => {
        const d = audited[id];
        const reason =
          id === 'zenodo_19210095_fishpond'
            ? `Rule labeled synthetic (turbidity threshold reproduces ${formatPercent(d.circularity_proof?.turbidity_only_rule_accuracy, 0)} of labels; white noise DO)`
            : id === 'mendeley_8s73jfvgr5_monteria_v3'
            ? `No datetime column; only ${d.unique_4sensor_tuples ?? 6} unique 4 sensor tuples repeated across ${formatInteger(d.n_rows)} rows`
            : `Interpolated monthly constants; strictly alternating oxygenation flag and constant Safe alert across ${formatInteger(d.n_rows)} rows`;
        return {
          id,
          dataset:
            id === 'zenodo_19210095_fishpond'
              ? 'Zenodo 19210095 (Fishpond)'
              : id === 'mendeley_8s73jfvgr5_monteria_v3'
              ? 'Mendeley 8s73jfvgr5 (Monteria v3)'
              : 'Mendeley 3g2b4sh65m (Monteria v1)',
          doi: d.doi ?? 'n/a',
          rows: formatInteger(d.n_rows),
          reason,
        };
      });
  }, [data]);

  const forecastColumns: DataTableColumn<(typeof forecastRows)[number]>[] = [
    {
      key: 'suite',
      header: 'Real external suite',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{r.suite}</span>,
    },
    {
      key: 'pMae',
      header: 'Persistence MAE',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.pMae}</span>,
    },
    {
      key: 'tMae',
      header: 'Best Timestral MAE',
      align: 'right',
      render: (r) => <span className="font-mono font-medium tabular-nums text-[var(--teal-text)]">{`${r.tMae} (${r.model})`}</span>,
    },
    {
      key: 'gain',
      header: 'Error change vs P',
      align: 'right',
      render: (r) => <span className="font-mono font-medium tabular-nums text-[var(--success-text)]">{r.gain}</span>,
    },
  ];

  const rejectedColumns: DataTableColumn<(typeof rejectedRows)[number]>[] = [
    {
      key: 'dataset',
      header: 'Excluded dataset',
      render: (r) => <span className="font-medium text-[var(--ink-primary)]">{r.dataset}</span>,
    },
    {
      key: 'doi',
      header: 'DOI',
      render: (r) => <span className="font-mono text-[11.5px] text-[var(--ink-muted)]">{r.doi}</span>,
    },
    {
      key: 'rows',
      header: 'Rows audited',
      align: 'right',
      render: (r) => <span className="font-mono tabular-nums">{r.rows}</span>,
    },
    {
      key: 'reason',
      header: 'Forensic rejection reason',
      render: (r) => <span className="text-[12px] text-[var(--error-text)]">{r.reason}</span>,
    },
  ];

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Globe2 className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              EXP 018: Free public external validation and forensic audit.
            </h3>
          </div>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            Five open CC BY 4.0 aquaculture datasets were checksummed and forensically audited. Only verified real telemetry (13,295 rows, 0 synthetic rows) entered forecasting validation.
          </p>
        </div>
        <Badge variant="teal">Real external plus forensic audit</Badge>
      </div>

      {!data ? (
        <EmptyState
          title="External validation summary not exported yet."
          description="Run the export script to load EXP 018 validation results."
        />
      ) : (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Verified real rows</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--success-text)] tabular-nums">
                {formatInteger(data.parquet_real_rows)}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                {`${data.parquet_synthetic_rows ?? 0} synthetic rows saved`}
              </p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Salmon DO vs appetite</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--teal-text)] tabular-nums">
                {`${formatSigned(feedA?.rel_feed_95_vs_50_pct_change, 2)}% / ${formatSigned(feedB?.rel_feed_95_vs_50_pct_change, 2)}%`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">Trial A / B DO95 vs DO50 rel feed</p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Pooled OLS slope</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
                {formatSigned(pooled?.slope_pct_bw_day_per_mg_l_do, 4)}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">
                {`% bw/day per mg/L (p ${formatNumber(pooled?.p_value, 5)})`}
              </p>
            </div>
            <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3.5">
              <p className="text-[11px] font-medium text-[var(--ink-muted)]">Forensic rejections</p>
              <p className="mt-1 text-[20px] font-medium text-[var(--error-text)] tabular-nums">
                {`${rejectedRows.length} of 5`}
              </p>
              <p className="text-[11px] text-[var(--ink-secondary)]">Synthetic or repeated constants</p>
            </div>
          </div>

          <DataTable columns={forecastColumns} rows={forecastRows} />

          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[var(--error-text)]" />
              <h4 className="text-[14px] font-medium text-[var(--ink-primary)]">
                Honest rejection table (excluded from real parquet and benchmarks).
              </h4>
            </div>
            <DataTable columns={rejectedColumns} rows={rejectedRows} />
          </div>

          <Alert variant="warning" title="Controlled tank caveats and unannounced ramps.">
            Zero shot Timestral beats persistence at 1 to 12 h on Salmon Trials A and B and 1 to 3 d on Cure4Aqua WP6, while all models trail persistence at 24 h during the unannounced end of trial ramp in Trial B. Controlled tank MAE should not be compared directly to open sea cages.
          </Alert>

          <FigureFrame
            src={figureUrl('external_validation.png')}
            alt="EXP 018 external public aquaculture dataset validation and forensic audit"
            caption="EXP 018: Zero shot Timestral generalization on real Norwegian Atlantic salmon and Greek Cure4Aqua tanks, empirical DO to feed intake slope across 18 tank trials, and rejection proof for 3 synthetic or circular public datasets."
          />
        </>
      )}
    </Card>
  );
}

export function IndustrialParityPanels({
  virtualProbe,
  mpcBenchmark,
  externalValidation,
  figureUrl,
  section = 'all',
}: IndustrialParityPanelsProps) {
  const showProbeMpc = section === 'all' || section === 'probe-mpc';
  const showExternal = section === 'all' || section === 'external';

  return (
    <section className="space-y-6">
      {showProbeMpc ? (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <Activity className="h-4 w-4 text-[#FA500F]" />
            <h2 className="text-[20px] font-medium tracking-[-0.02em] text-[var(--ink-primary)]">
              Virtual probe and Conformal MPC.
            </h2>
          </div>
          <div id="t1-virtual-probe" className="scroll-mt-24">
            <VirtualProbeCard data={virtualProbe} figureUrl={figureUrl} />
          </div>
          <div id="t1-mpc" className="scroll-mt-24">
            <MpcBenchmarkCard data={mpcBenchmark} figureUrl={figureUrl} />
          </div>
        </>
      ) : null}
      {showExternal ? (
        <div id="t1-external" className="scroll-mt-24">
          <ExternalValidationCard data={externalValidation} figureUrl={figureUrl} />
        </div>
      ) : null}
    </section>
  );
}
