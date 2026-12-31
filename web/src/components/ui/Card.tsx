import type { HTMLAttributes, ReactNode } from 'react';

export type CardVariant = 'default' | 'warm' | 'elevated' | 'interactive';

export interface CardProps extends HTMLAttributes<HTMLDivElement> {
  variant?: CardVariant;
  children: ReactNode;
}

const variantClasses: Record<CardVariant, string> = {
  default: 'bg-[var(--bg-canvas)] border border-[var(--border-light)]',
  warm: 'bg-[var(--bg-soft)] border border-[var(--border-light)]',
  elevated: 'bg-[var(--bg-elevated)] border border-[var(--border-light)] shadow-[0_2px_10px_rgba(24,24,27,0.04)]',
  interactive:
    'bg-[var(--bg-canvas)] border border-[var(--border-light)] transition-colors duration-150 hover:border-[var(--border-strong)]',
};

export function Card({ variant = 'default', className = '', children, ...props }: CardProps) {
  return (
    <div className={`rounded-[12px] p-5 ${variantClasses[variant]} ${className}`} {...props}>
      {children}
    </div>
  );
}
