import { useState, type KeyboardEvent } from 'react';
import { ArrowUp, ChevronDown, GitBranch, Mail, Plus, Zap } from 'lucide-react';

export interface AgentComposerProps {
  agentName: string;
  placeholder?: string;
  onSubmit?: (message: string, mode: string) => void;
  showConnectors?: boolean;
  className?: string;
}

export function AgentComposer({
  agentName,
  placeholder = 'Type / for quick access',
  onSubmit,
  showConnectors = true,
  className = '',
}: AgentComposerProps) {
  const [value, setValue] = useState('');
  const [mode, setMode] = useState<'Fast' | 'Reasoning'>('Fast');

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    onSubmit?.(trimmed, mode);
    setValue('');
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div className={`overflow-hidden rounded-[16px] border border-[#FA500F] bg-[#FA500F] ${className}`}>
      <div className="flex items-center justify-between px-3.5 py-2 text-white">
        <span className="truncate text-[12.5px] font-semibold tracking-[-0.01em]">
          @{agentName || 'New agent'}
        </span>
        <span className="text-[11px] font-medium text-white/85">Agent preview</span>
      </div>

      <div className="rounded-t-[13px] bg-[var(--bg-canvas)] p-3">
        <textarea
          rows={2}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={placeholder}
          className="w-full resize-none bg-transparent px-1 text-[13.5px] leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
        />

        <div className="mt-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              className="inline-flex h-7 w-7 items-center justify-center rounded-full border border-[var(--border-light)] text-[var(--ink-secondary)] hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
              aria-label="Add context"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            {showConnectors ? (
              <div className="flex items-center gap-1">
                <span className="inline-flex h-6 w-6 items-center justify-center rounded-[6px] border border-[var(--border-light)] bg-[var(--bg-soft)] text-[var(--ink-secondary)]" title="Gmail">
                  <Mail className="h-3 w-3" />
                </span>
                <span className="inline-flex h-6 w-6 items-center justify-center rounded-[6px] border border-[var(--border-light)] bg-[var(--bg-soft)] text-[var(--ink-secondary)]" title="GitHub">
                  <GitBranch className="h-3 w-3" />
                </span>
              </div>
            ) : null}
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setMode((m) => (m === 'Fast' ? 'Reasoning' : 'Fast'))}
              className="inline-flex h-7 items-center gap-1 rounded-[7px] px-2 text-[12px] font-medium text-[var(--ink-secondary)] hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
            >
              <Zap className="h-3 w-3 text-[#FA500F]" />
              <span>{mode}</span>
              <ChevronDown className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={handleSend}
              disabled={!value.trim()}
              className="inline-flex h-8 w-8 items-center justify-center rounded-[8px] bg-[#FA500F] text-white transition-colors hover:bg-[#E04308] disabled:opacity-45"
              aria-label="Send message to agent"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
