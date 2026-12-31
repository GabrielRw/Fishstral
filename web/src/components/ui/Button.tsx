import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Loader2 } from 'lucide-react';

export type ButtonVariant = 'primary' | 'brand' | 'secondary' | 'ghost' | 'danger';
export type ButtonSize = 'sm' | 'md' | 'lg';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  icon?: ReactNode;
  loading?: boolean;
}

const sizeClasses: Record<ButtonSize, string> = {
  sm: 'h-8 px-3 text-[13px] gap-1.5 rounded-[7px]',
  md: 'h-9 px-3.5 text-[13px] gap-2 rounded-[8px]',
  lg: 'h-11 px-5 text-[14px] gap-2 rounded-[9px]',
};

const variantStyles: Record<ButtonVariant, string> = {
  primary:
    'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-ink)] border border-transparent hover:bg-[var(--btn-primary-hover)]',
  brand:
    'bg-[#FA500F] text-white border border-transparent hover:bg-[#E04308]',
  secondary:
    'bg-[var(--bg-canvas)] text-[var(--ink-primary)] border border-[var(--border-light)] hover:bg-[var(--bg-soft)]',
  ghost:
    'bg-transparent text-[var(--ink-secondary)] border border-transparent hover:bg-[var(--bg-soft)] hover:text-[var(--ink-primary)]',
  danger:
    'bg-[var(--error-bg)] text-[var(--error-text)] border border-[var(--border-light)] hover:border-[var(--error-text)]',
};

export function Button({
  variant = 'primary',
  size = 'md',
  icon,
  loading = false,
  disabled,
  className = '',
  children,
  type = 'button',
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      className={`inline-flex items-center justify-center font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#FA500F] disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap ${sizeClasses[size]} ${variantStyles[variant]} ${className}`}
      {...props}
    >
      {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : icon ? <span className="shrink-0">{icon}</span> : null}
      {children}
    </button>
  );
}
