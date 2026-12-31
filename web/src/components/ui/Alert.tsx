import type { ReactNode } from 'react';
import { AlertCircle, CheckCircle2, Info, TriangleAlert } from 'lucide-react';
import { MistralLogo } from './MistralLogo';

export type AlertVariant = 'info' | 'success' | 'warning' | 'error';

export interface AlertProps {
  variant?: AlertVariant;
  title?: string;
  children: ReactNode;
  className?: string;
}

const alertStyles: Record<AlertVariant, { bg: string; text: string; icon: ReactNode }> = {
  info: {
    bg: 'bg-[var(--info-blue-soft)]',
    text: 'text-[var(--info-blue)]',
    icon: <Info className="h-4 w-4 shrink-0" />,
  },
  success: {
    bg: 'bg-[var(--success-bg)]',
    text: 'text-[var(--success-text)]',
    icon: <CheckCircle2 className="h-4 w-4 shrink-0" />,
  },
  warning: {
    bg: 'bg-[var(--warning-bg)]',
    text: 'text-[var(--warning-text)]',
    icon: <TriangleAlert className="h-4 w-4 shrink-0" />,
  },
  error: {
    bg: 'bg-[var(--error-bg)]',
    text: 'text-[var(--error-text)]',
    icon: <AlertCircle className="h-4 w-4 shrink-0" />,
  },
};

export function Alert({ variant = 'info', title, children, className = '' }: AlertProps) {
  const style = alertStyles[variant];
  return (
    <div className={`flex items-start gap-2.5 rounded-[10px] border border-[var(--border-light)] px-4 py-3 ${style.bg} ${className}`}>
      <span className={`mt-0.5 ${style.text}`}>{style.icon}</span>
      <div className="space-y-0.5 text-[13px] leading-relaxed">
        {title ? <p className={`font-medium ${style.text}`}>{title}</p> : null}
        <div className="text-[var(--ink-primary)]">{children}</div>
      </div>
    </div>
  );
}

export interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
  icon?: ReactNode;
  className?: string;
}

export function EmptyState({ title, description, action, icon, className = '' }: EmptyStateProps) {
  return (
    <div
      className={`flex flex-col items-center justify-center rounded-[12px] border border-dashed border-[var(--border-light)] bg-[var(--bg-soft)]/50 px-6 py-10 text-center ${className}`}
    >
      <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-canvas)] text-[var(--ink-muted)]">
        {icon ?? <MistralLogo variant="fire" size={24} />}
      </div>
      <h4 className="text-[15px] font-medium text-[var(--ink-primary)]">{title}</h4>
      <p className="mt-1 max-w-[360px] text-[13px] leading-relaxed text-[var(--ink-muted)]">{description}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </div>
  );
}
