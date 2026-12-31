import { useState } from 'react';
import { ChevronDown, ChevronRight, Globe } from 'lucide-react';
import { FireRampBar } from './FireRampBar';

export interface ReasoningCardProps {
  title?: string;
  duration?: string;
  sourcesCount?: number;
  researching?: boolean;
  steps?: string[];
  defaultOpen?: boolean;
  className?: string;
}

const DEFAULT_STEPS = [
  'Mapped core concepts from astrophysics primers and observatory notes.',
  'Cross checked event horizon formulas and Schwarzschild radius comparisons.',
  'Synthesized plain language draft with inline citations for the document pane.',
];

export function ReasoningCard({
  title,
  duration = '1s',
  sourcesCount = 30,
  researching = false,
  steps = DEFAULT_STEPS,
  defaultOpen = false,
  className = '',
}: ReasoningCardProps) {
  const [open, setOpen] = useState(defaultOpen);
  const label = title ?? (researching ? 'Researching...' : `Thought for ${duration}`);

  return (
    <div
      className={`overflow-hidden rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-canvas)] ${className}`}
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-[var(--bg-soft)]"
        aria-expanded={open}
      >
        <div className="flex items-center gap-2">
          {open ? (
            <ChevronDown className="h-4 w-4 text-[var(--ink-muted)]" />
          ) : (
            <ChevronRight className="h-4 w-4 text-[var(--ink-muted)]" />
          )}
          <span className="text-[13px] font-medium text-[var(--ink-primary)]">{label}</span>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex -space-x-1.5" aria-hidden="true">
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--bg-canvas)] bg-[#FFF8E0] text-[#B45309]">
              <Globe className="h-2.5 w-2.5" />
            </span>
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--bg-canvas)] bg-[#EFF6FF] text-[#2563EB] text-[9px] font-semibold">
              N
            </span>
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-full border border-[var(--bg-canvas)] bg-[#F3E8FF] text-[#7C3AED] text-[9px] font-semibold">
              A
            </span>
          </div>
          <span className="tabular-nums rounded-full border border-[var(--border-light)] bg-[var(--bg-soft)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)]">
            {sourcesCount} Sources
          </span>
        </div>
      </button>

      {researching ? (
        <div className="px-4 pb-3">
          <FireRampBar variant="mosaic" height={10} />
        </div>
      ) : null}

      {open ? (
        <div className="space-y-2 border-t border-[var(--border-subtle)] bg-[var(--bg-soft)] px-4 py-3">
          {steps.map((step, index) => (
            <div key={index} className="flex items-start gap-2.5 text-[12.5px] leading-relaxed text-[var(--ink-secondary)]">
              <span className="tabular-nums mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded bg-[var(--bg-canvas)] border border-[var(--border-light)] text-[10px] font-medium text-[var(--ink-muted)]">
                {index + 1}
              </span>
              <span>{step}</span>
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
