import { useEffect, useMemo, useState } from 'react';
import { Wind } from 'lucide-react';
import type { AerationReplayData, AerationReplayPolicy } from '../lib/types';
import {
  formatInteger,
  formatNumber,
  formatPercent,
  formatSigned,
  formatThresholdKey,
} from '../lib/format';
import { Alert, Badge, Card, DataTable, EmptyState, Tabs, type DataTableColumn } from './ui';
import { FigureFrame } from './FigureFrame';

export interface AerationReplayCardProps {
  replay: AerationReplayData | null;
  figureUrl: (name: string) => string;
}

interface PolicyRow extends AerationReplayPolicy {
  id: string;
  policyKey: string;
}

const POLICY_ORDER = [
  'reactive_probe',
  'T1_28M_median',
  'T1_28M_q10',
  'T1_median',
  'AquaPatch_point',
  'X_res_point',
];

export function AerationReplayCard({ replay, figureUrl }: AerationReplayCardProps) {
  const thresholdKeys = useMemo(() => {
    if (!replay?.thresholds) return [];
    const keys = Object.keys(replay.thresholds);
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
  }, [replay?.thresholds]);

  const [selectedKey, setSelectedKey] = useState<string>('dev_val_p10');

  useEffect(() => {
    if (thresholdKeys.length > 0 && !thresholdKeys.includes(selectedKey)) {
      setSelectedKey(thresholdKeys[0]);
    }
  }, [thresholdKeys, selectedKey]);

  const activeThreshold = replay?.thresholds?.[selectedKey];
  const policyRows: PolicyRow[] = useMemo(() => {
    if (!activeThreshold?.policies) return [];
    const entries = Object.entries(activeThreshold.policies).map(([key, val]) => ({
      ...val,
      id: key,
      policyKey: key,
    }));
    entries.sort((a, b) => {
      const ia = POLICY_ORDER.indexOf(a.policyKey);
      const ib = POLICY_ORDER.indexOf(b.policyKey);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.policyKey.localeCompare(b.policyKey);
    });
    return entries;
  }, [activeThreshold]);

  if (!replay) {
    return (
      <EmptyState
        title="Offline aeration replay not available yet."
        description="Once aeration_replay.json is exported, proactive valve lead time comparisons will appear here."
        icon={<Wind className="h-5 w-5" />}
      />
    );
  }

  const columns: DataTableColumn<PolicyRow>[] = [
    {
      key: 'policy',
      header: 'Policy',
      render: (r) => (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-medium text-[var(--ink-primary)]">
            {r.label.replace(/_/g, ' ').replace(/-/g, ' ')}
          </span>
          {r.kind === 'reactive' ? <Badge variant="default">Reactive</Badge> : null}
          {r.policyKey === 'T1_28M_q10' ? <Badge variant="brand">Lower q10</Badge> : null}
        </div>
      ),
    },
    {
      key: 'preempted',
      header: 'Preempted',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{`${formatInteger(r.episodes_preempted)} / ${formatInteger(r.episodes_total)}`}</span>
      ),
    },
    {
      key: 'rate',
      header: 'Preemption rate',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono font-medium tabular-nums ${
            r.preemption_rate >= 0.9
              ? 'text-[var(--teal-text)]'
              : 'text-[var(--ink-primary)]'
          }`}
        >
          {formatPercent(r.preemption_rate, 1)}
        </span>
      ),
    },
    {
      key: 'lead',
      header: 'Mean lead (min)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">
          {r.mean_lead_min !== null && r.mean_lead_min !== undefined
            ? formatNumber(r.mean_lead_min, 1)
            : 'n/a'}
        </span>
      ),
    },
    {
      key: 'avoided',
      header: 'Avoided exposure (min)',
      align: 'right',
      render: (r) => (
        <span
          className={`font-mono tabular-nums ${
            r.avoided_exposure_min > 0
              ? 'text-[var(--teal-text)]'
              : r.avoided_exposure_min < 0
              ? 'text-[var(--error-text)]'
              : 'text-[var(--ink-secondary)]'
          }`}
        >
          {formatInteger(r.avoided_exposure_min)}
        </span>
      ),
    },
    {
      key: 'overhead',
      header: 'Duty overhead (h/day)',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatSigned(r.duty_overhead_hours_per_day, 2)}</span>
      ),
    },
    {
      key: 'falseAlerts',
      header: 'False alerts / day',
      align: 'right',
      render: (r) => (
        <span className="font-mono tabular-nums">{formatNumber(r.false_alerts_per_day, 2)}</span>
      ),
    },
  ];

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Wind className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              Offline proactive aeration replay.
            </h3>
            <Badge variant="new">Offline replay</Badge>
          </div>
          <p className="text-[12.5px] text-[var(--ink-secondary)] tabular-nums">
            {`Preore 20 min untouched test split (${formatNumber(replay.total_test_days, 2)} days, ${formatInteger(replay.n_test_ticks)} ticks, fixed ${replay.valve_ramp_min ?? 20} min valve ramp assumption).`}
          </p>
        </div>
        {thresholdKeys.length > 0 ? (
          <Tabs
            variant="pill"
            activeId={selectedKey}
            onChange={setSelectedKey}
            items={thresholdKeys.map((k) => ({
              id: k,
              label: `${formatThresholdKey(k)} (${formatNumber(replay.thresholds[k].threshold_mg_l, 2)} mg/L)`,
            }))}
          />
        ) : null}
      </div>

      <Alert variant="warning" title="Offline historical simulation only (not physical farm validation).">
        {replay.disclaimer ??
          'Assumes a fixed 20 minute valve ramp lead time on historical Preore 20 minute data without flow dynamics, liquid oxygen feedback, or fish behavior response. Any live controller must OR proactive forecast triggers with a reactive hardware safety latch.'}
      </Alert>

      {activeThreshold ? (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[12.5px] text-[var(--ink-muted)] tabular-nums">
            <span>{`${formatThresholdKey(selectedKey)}: ${formatNumber(activeThreshold.threshold_mg_l, 2)} mg/L`}</span>
            <span>{`${formatInteger(activeThreshold.episodes_total)} episodes (${formatInteger(activeThreshold.n_ticks_below)} ticks below threshold)`}</span>
          </div>
          <DataTable
            columns={columns}
            rows={policyRows}
            emptyMessage="No aeration replay policies available for this threshold."
          />
          {selectedKey === 'operational_8_5' ? (
            <p className="text-[12px] text-[var(--ink-secondary)]">
              Median point forecasts occasionally shut off early during rebounds, producing negative avoided exposure at 8.50 mg/L. Using lower quantile triggers (q10) or OR latching with a hardware probe prevents early shutoff.
            </p>
          ) : null}
        </div>
      ) : null}

      <FigureFrame
        src={figureUrl('aeration_replay.png')}
        alt="Offline proactive aeration trigger replay comparing preemption rate, avoided exposure, and duty overhead"
        caption="Preore 20 min offline proactive aeration replay comparing Reactive probe, Timestral 28M median, Timestral 28M q10, Timestral 5M median, AquaPatch, and residual XGBoost across p10 (9.63 mg/L) and operational 8.50 mg/L thresholds."
      />
    </Card>
  );
}
