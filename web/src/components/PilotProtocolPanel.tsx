import { ShieldCheck } from 'lucide-react';
import type { PilotProtocolData, PilotReadinessGate } from '../lib/types';
import { formatInteger } from '../lib/format';
import { Badge, Card, DataTable, EmptyState, type DataTableColumn } from './ui';

export interface PilotProtocolPanelProps {
  protocol: PilotProtocolData | null;
}

function trackBadgeVariant(track?: string) {
  if (track === 'track_1') return 'brand' as const;
  if (track === 'track_2') return 'teal' as const;
  if (track === 'governance') return 'success' as const;
  if (track === 'statistical') return 'lavender' as const;
  return 'default' as const;
}

function formatTrackLabel(track?: string) {
  if (!track) return 'Shared';
  if (track === 'track_1') return 'Track 1';
  if (track === 'track_2') return 'Track 2';
  return track.charAt(0).toUpperCase() + track.slice(1).replace(/_/g, ' ');
}

export function PilotProtocolPanel({ protocol }: PilotProtocolPanelProps) {
  if (!protocol) {
    return (
      <EmptyState
        title="Pilot protocol not exported yet."
        description="The Dual Track French rainbow trout raceway passive trial protocol will appear here once pilot_protocol.json is available."
        icon={<ShieldCheck className="h-5 w-5" />}
      />
    );
  }

  const gateColumns: DataTableColumn<PilotReadinessGate>[] = [
    {
      key: 'id',
      header: 'Gate',
      render: (g) => <Badge variant="dark">{g.id}</Badge>,
    },
    {
      key: 'track',
      header: 'Track',
      render: (g) => (
        <Badge variant={trackBadgeVariant(g.track)}>{formatTrackLabel(g.track)}</Badge>
      ),
    },
    {
      key: 'requirement',
      header: 'Readiness requirement',
      render: (g) => <span className="font-medium text-[var(--ink-primary)]">{g.requirement}</span>,
    },
    {
      key: 'artifact',
      header: 'Verification artifact',
      render: (g) => <span className="text-[var(--ink-secondary)]">{g.artifact}</span>,
    },
  ];

  const gates = protocol.readiness_gates ?? [];
  const phases = protocol.phases ?? [];
  const cadence = protocol.cadence;

  return (
    <Card className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[#FA500F]" />
            <h3 className="text-[18px] font-medium tracking-[-0.015em] text-[var(--ink-primary)]">
              {`${protocol.title ?? 'Dual Track French trout raceway passive pilot protocol'}.`}
            </h3>
          </div>
          <p className="text-[13px] text-[var(--ink-secondary)]">
            {`Target species: ${protocol.target_species ?? 'Oncorhynchus mykiss (rainbow trout)'}. Zero automated PLC write access or valve actuation.`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Badge variant="brand">Dual Track</Badge>
          <Badge variant="success">Passive shadow only</Badge>
        </div>
      </div>

      {/* Dual Track scope cards */}
      {protocol.tracks ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="space-y-1.5 rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-medium text-[var(--ink-primary)]">
                Track 1: Oxygen control
              </span>
              <Badge variant="brand">Sensor first</Badge>
            </div>
            <p className="text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
              {protocol.tracks.track_1}
            </p>
          </div>
          <div className="space-y-1.5 rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[13px] font-medium text-[var(--ink-primary)]">
                Track 2: Camera intelligence
              </span>
              <Badge variant="teal">Standalone backup</Badge>
            </div>
            <p className="text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
              {protocol.tracks.track_2}
            </p>
          </div>
        </div>
      ) : null}

      {/* Key targets strip */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">Minimum duration</p>
          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
            {`${formatInteger(protocol.minimum_duration_days)} days`}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">Target paired hours</p>
          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatInteger(protocol.target_paired_hours)}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">Independent blocks</p>
          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatInteger(protocol.target_independent_blocks)}
          </p>
        </div>
        <div className="rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3">
          <p className="text-[11px] font-medium text-[var(--ink-muted)]">Target excursions</p>
          <p className="mt-1 text-[20px] font-medium text-[var(--ink-primary)] tabular-nums">
            {formatInteger(protocol.target_low_oxygen_excursions)}
          </p>
        </div>
      </div>

      {/* Cadence summary */}
      {cadence ? (
        <div className="flex flex-wrap gap-2">
          <Badge variant="default">
            <span className="tabular-nums">{`Raw sensor: ${cadence.raw_sensor_minutes ?? 1} min`}</span>
          </Badge>
          <Badge variant="default">
            <span className="tabular-nums">{`Model bin: ${cadence.aligned_model_bin_minutes ?? 5} min`}</span>
          </Badge>
          <Badge variant="default">
            <span className="tabular-nums">{`Continuous video: ${cadence.video_continuous_fps ?? 5} fps`}</span>
          </Badge>
          <Badge variant="default">
            <span className="tabular-nums">{`Event burst: ${cadence.video_event_burst_fps ?? 25} fps`}</span>
          </Badge>
          <Badge variant="teal">
            <span className="tabular-nums">{`Primary horizon: ${cadence.primary_horizon_minutes ?? 30} min`}</span>
          </Badge>
          <Badge variant="teal">
            <span className="tabular-nums">{`Continuity horizon: ${cadence.continuity_horizon_minutes ?? 60} min`}</span>
          </Badge>
        </div>
      ) : null}

      {/* Structured Phases */}
      {phases.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {phases.map((phase, idx) => (
            <div
              key={phase.id}
              className="space-y-2 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--bg-soft)]/60 p-4"
            >
              <div className="flex items-center gap-2">
                <span className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[5px] border border-[var(--border-light)] bg-[var(--bg-canvas)] text-[11px] font-medium text-[#FA500F] tabular-nums">
                  {idx + 1}
                </span>
                <h4 className="text-[14px] font-medium text-[var(--ink-primary)]">{phase.name}</h4>
              </div>
              <ul className="space-y-1.5 pl-1 text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
                {phase.items.map((item, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-[var(--ink-muted)]" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      ) : null}

      {/* Readiness Gates */}
      {gates.length > 0 ? (
        <div className="space-y-2.5">
          <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">
            Go or no go readiness gates.
          </h4>
          <DataTable columns={gateColumns} rows={gates} />
        </div>
      ) : null}
    </Card>
  );
}
