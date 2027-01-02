import type { ReactNode } from 'react';

export type BadgeVariant =
  | 'default'
  | 'brand'
  | 'new'
  | 'success'
  | 'error'
  | 'lavender'
  | 'blue'
  | 'olive'
  | 'teal'
  | 'dark';

export interface BadgeProps {
  variant?: BadgeVariant;
  children: ReactNode;
  className?: string;
}

const variantClasses: Record<BadgeVariant, string> = {
  default: 'bg-[var(--bg-soft)] text-[var(--ink-secondary)] border-[var(--border-light)]',
  brand: 'bg-[#FFF1EB] text-[#C93D0B] border-[#FCD6C5] dark:bg-[#FA500F]/20 dark:text-[#FF9E75] dark:border-[#FA500F]/30',
  new: 'bg-[#FEF3C7] text-[#92400E] border-[#FCD34D] dark:bg-[#78350F]/45 dark:text-[#FDE68A] dark:border-[#F59E0B]/45',
  success: 'bg-[var(--success-bg)] text-[var(--success-text)] border-transparent',
  error: 'bg-[var(--error-bg)] text-[var(--error-text)] border-transparent',
  lavender: 'bg-[var(--agent-lavender-soft)] text-[var(--agent-lavender)] border-transparent',
  blue: 'bg-[var(--info-blue-soft)] text-[var(--info-blue)] border-transparent',
  olive: 'bg-[var(--audio-olive-soft)] text-[var(--audio-olive)] border-transparent',
  teal: 'bg-[var(--teal-bg)] text-[var(--teal-text)] border-transparent',
  dark: 'bg-[#18181B] text-white border-transparent dark:bg-[#F4F4F5] dark:text-[#18181B]',
};

export function Badge({ variant = 'default', children, className = '' }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4 whitespace-nowrap ${variantClasses[variant]} ${className}`}
    >
      {children}
    </span>
  );
}
