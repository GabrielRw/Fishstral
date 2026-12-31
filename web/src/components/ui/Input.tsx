import { useState, type InputHTMLAttributes, type SelectHTMLAttributes, type TextareaHTMLAttributes } from 'react';
import { ChevronDown, Eye, EyeOff, Search } from 'lucide-react';

const fieldBase =
  'w-full rounded-[8px] border border-[var(--border-light)] bg-[var(--bg-canvas)] text-[13.5px] text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] transition-colors duration-150 focus:border-[var(--border-strong)] focus:outline-none disabled:opacity-50';

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  hint?: string;
}

export function Input({ label, hint, className = '', id, ...props }: InputProps) {
  const inputEl = <input id={id} className={`${fieldBase} h-9 px-3 ${className}`} {...props} />;
  if (!label && !hint) return inputEl;
  return (
    <div className="space-y-1.5">
      {label ? (
        <label htmlFor={id} className="block text-[12.5px] font-medium text-[var(--ink-primary)]">
          {label}
        </label>
      ) : null}
      {inputEl}
      {hint ? <p className="text-[12px] text-[var(--ink-muted)]">{hint}</p> : null}
    </div>
  );
}

export function PasswordInput({ label, className = '', id, ...props }: InputProps) {
  const [visible, setVisible] = useState(false);
  return (
    <div className="space-y-1.5">
      {label ? (
        <label htmlFor={id} className="block text-[12.5px] font-medium text-[var(--ink-primary)]">
          {label}
        </label>
      ) : null}
      <div className="relative">
        <input
          id={id}
          type={visible ? 'text' : 'password'}
          className={`${fieldBase} h-9 pl-3 pr-9 ${className}`}
          {...props}
        />
        <button
          type="button"
          onClick={() => setVisible((v) => !v)}
          className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
          aria-label={visible ? 'Hide password' : 'Show password'}
        >
          {visible ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
        </button>
      </div>
    </div>
  );
}

export interface SearchInputProps extends InputHTMLAttributes<HTMLInputElement> {
  shortcut?: string;
}

export function SearchInput({ shortcut = '⌘K', className = '', ...props }: SearchInputProps) {
  return (
    <div className="relative">
      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
      <input
        type="search"
        className={`${fieldBase} h-9 pl-8 ${shortcut ? 'pr-11' : 'pr-3'} ${className}`}
        {...props}
      />
      {shortcut ? (
        <kbd className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 rounded border border-[var(--border-light)] bg-[var(--bg-soft)] px-1.5 py-0.5 text-[10.5px] font-medium text-[var(--ink-muted)]">
          {shortcut}
        </kbd>
      ) : null}
    </div>
  );
}

export interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
}

export function Textarea({ label, className = '', id, ...props }: TextareaProps) {
  const el = <textarea id={id} className={`${fieldBase} px-3 py-2 leading-relaxed ${className}`} {...props} />;
  if (!label) return el;
  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="block text-[12.5px] font-medium text-[var(--ink-primary)]">
        {label}
      </label>
      {el}
    </div>
  );
}

export interface SelectOption {
  value: string;
  label: string;
}

export interface SelectProps extends SelectHTMLAttributes<HTMLSelectElement> {
  label?: string;
  options: SelectOption[];
}

export function Select({ label, options, className = '', id, ...props }: SelectProps) {
  const el = (
    <div className="relative">
      <select
        id={id}
        className={`${fieldBase} mistral-select h-9 appearance-none pl-3 pr-8 ${className}`}
        style={{ WebkitAppearance: 'none', MozAppearance: 'none', appearance: 'none', backgroundImage: 'none' }}
        {...props}
      >
        {options.map((opt) => (
          <option key={opt.value} value={opt.value}>
            {opt.label}
          </option>
        ))}
      </select>
      <ChevronDown className="pointer-events-none absolute right-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
    </div>
  );
  if (!label) return el;
  return (
    <div className="space-y-1.5">
      <label htmlFor={id} className="block text-[12.5px] font-medium text-[var(--ink-primary)]">
        {label}
      </label>
      {el}
    </div>
  );
}
