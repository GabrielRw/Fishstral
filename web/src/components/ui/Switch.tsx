export interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label?: string;
  description?: string;
  ariaLabel?: string;
  disabled?: boolean;
  color?: 'brand' | 'green';
}

export function Switch({
  checked,
  onChange,
  label,
  description,
  ariaLabel,
  disabled = false,
  color = 'brand',
}: SwitchProps) {
  const checkedClasses = color === 'green' ? 'border-[#22C55E] bg-[#22C55E]' : 'border-[#FA500F] bg-[#FA500F]';
  return (
    <label className={`flex items-start justify-between gap-4 ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}>
      {(label || description) ? (
        <div className="space-y-0.5">
          {label ? <span className="block text-[13.5px] font-medium text-[var(--ink-primary)]">{label}</span> : null}
          {description ? <span className="block text-[12.5px] text-[var(--ink-muted)]">{description}</span> : null}
        </div>
      ) : null}
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={ariaLabel ?? label}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#FA500F] ${
          checked
            ? checkedClasses
            : 'border-[var(--border-light)] bg-[var(--bg-soft)]'
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow-xs transition-transform duration-150 ${
            checked ? 'translate-x-[18px]' : 'translate-x-[2px]'
          }`}
        />
      </button>
    </label>
  );
}
