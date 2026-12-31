import { useState, type KeyboardEvent } from 'react';
import { ArrowUp, ChevronDown, Mic, Paperclip, Plus } from 'lucide-react';

export interface ChatComposerProps {
  placeholder?: string;
  onSubmit?: (message: string, model: string) => void;
  defaultModel?: string;
  models?: string[];
  className?: string;
}

const DEFAULT_MODELS = ['Fast', 'Mistral Large', 'Codestral'];

export function ChatComposer({
  placeholder = 'Type / for quick access',
  onSubmit,
  defaultModel = 'Fast',
  models = DEFAULT_MODELS,
  className = '',
}: ChatComposerProps) {
  const [value, setValue] = useState('');
  const [model, setModel] = useState(defaultModel);
  const [menuOpen, setMenuOpen] = useState(false);
  const [attachNotice, setAttachNotice] = useState(false);

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    onSubmit?.(trimmed, model);
    setValue('');
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  return (
    <div
      className={`rounded-[16px] border border-[var(--border-light)] bg-[var(--bg-canvas)] p-3 transition-colors focus-within:border-[var(--border-strong)] ${className}`}
    >
      <textarea
        rows={2}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        className="w-full resize-none bg-transparent px-1 text-[14px] leading-relaxed text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
      />
      <div className="mt-2 flex items-center justify-between gap-2">
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => {
              setAttachNotice(true);
              window.setTimeout(() => setAttachNotice(false), 1800);
            }}
            className="inline-flex h-8 w-8 items-center justify-center rounded-[8px] border border-[var(--border-light)] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
            aria-label="Add attachment or connector"
          >
            <Plus className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => {
              setAttachNotice(true);
              window.setTimeout(() => setAttachNotice(false), 1800);
            }}
            className="inline-flex h-8 items-center gap-1.5 rounded-[8px] px-2.5 text-[12.5px] font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
          >
            <Paperclip className="h-3.5 w-3.5" />
            <span>{attachNotice ? 'Files ready' : 'Tools'}</span>
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <div className="relative">
            <button
              type="button"
              onClick={() => setMenuOpen((o) => !o)}
              className="inline-flex h-8 items-center gap-1 rounded-[8px] px-2.5 text-[12.5px] font-medium text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
            >
              {model}
              <ChevronDown className="h-3.5 w-3.5" />
            </button>
            {menuOpen ? (
              <div className="absolute bottom-10 right-0 z-20 min-w-[148px] rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-elevated)] p-1 shadow-[0_8px_24px_rgba(0,0,0,0.12)]">
                {models.map((item) => (
                  <button
                    key={item}
                    type="button"
                    onClick={() => {
                      setModel(item);
                      setMenuOpen(false);
                    }}
                    className={`flex w-full items-center justify-between rounded-[7px] px-2.5 py-1.5 text-left text-[12.5px] transition-colors ${
                      item === model
                        ? 'bg-[var(--bg-soft)] font-medium text-[var(--ink-primary)]'
                        : 'text-[var(--ink-secondary)] hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]'
                    }`}
                  >
                    <span>{item}</span>
                    {item === model ? <span className="h-1.5 w-1.5 rounded-full bg-[#FA500F]" /> : null}
                  </button>
                ))}
              </div>
            ) : null}
          </div>

          <button
            type="button"
            className="inline-flex h-8 w-8 items-center justify-center rounded-[8px] text-[var(--ink-secondary)] transition-colors hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]"
            aria-label="Record audio"
          >
            <Mic className="h-4 w-4" />
          </button>

          <button
            type="button"
            onClick={handleSend}
            className="inline-flex h-8 w-8 items-center justify-center rounded-[8px] bg-[#FA500F] text-white transition-colors hover:bg-[#E04308] disabled:opacity-45"
            aria-label="Send message"
            disabled={!value.trim()}
          >
            <ArrowUp className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
}
