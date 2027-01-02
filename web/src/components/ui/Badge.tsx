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

const dotColors: Partial<Record<BadgeVariant, string>> = {
  brand: 'bg-[#FA500F]',
  new: 'bg-[#D97706]',
  success: 'bg-[#16A34A]',
  error: 'bg-[#DC2626]',
  teal: 'bg-[#0D9488]',
  blue: 'bg-[#2563EB]',
  lavender: 'bg-[#7C3AED]',
  olive: 'bg-[#65A30D]',
};

const baseClasses =
  'inline-flex items-center gap-1.5 rounded-[4px] border px-2 py-0.5 font-mono text-[11px] font-medium leading-4';

const neutralClasses =
  'border-[var(--border-light)] bg-[var(--bg-soft)] text-[var(--ink-secondary)]';

const darkClasses =
  'border-transparent bg-[#18181B] text-white dark:bg-[#F4F4F5] dark:text-[#18181B]';

export function Badge({ variant = 'default', children, className = '' }: BadgeProps) {
  const dotColor = dotColors[variant];
  const toneClasses = variant === 'dark' ? darkClasses : neutralClasses;
  const wrapClass = className.includes('whitespace-') ? '' : 'whitespace-nowrap';
  return (
    <span className={`${baseClasses} ${wrapClass} ${toneClasses} ${className}`}>
      {dotColor ? (
        <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dotColor}`} aria-hidden="true" />
      ) : null}
      {children}
    </span>
  );
}
