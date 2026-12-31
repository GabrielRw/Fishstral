import type { ReactNode } from 'react';

export interface TabItem<T extends string = string> {
  id: T;
  label: string;
  count?: number | string;
  icon?: ReactNode;
}

export interface TabsProps<T extends string = string> {
  items: TabItem<T>[];
  activeId: T;
  onChange: (id: T) => void;
  variant?: 'pill' | 'underline';
  className?: string;
}

export function Tabs<T extends string = string>({
  items,
  activeId,
  onChange,
  variant = 'pill',
  className = '',
}: TabsProps<T>) {
  if (variant === 'underline') {
    return (
      <div className={`flex items-center gap-5 border-b border-[var(--border-light)] overflow-x-auto ${className}`} role="tablist">
        {items.map((item) => {
          const active = item.id === activeId;
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onChange(item.id)}
              className={`inline-flex items-center gap-1.5 border-b-2 px-0.5 py-2.5 text-[13px] font-medium whitespace-nowrap transition-colors ${
                active
                  ? 'border-[#FA500F] text-[var(--ink-primary)]'
                  : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink-primary)]'
              }`}
            >
              {item.icon}
              {item.label}
              {item.count !== undefined ? (
                <span className="tabular-nums text-[11px] text-[var(--ink-muted)]">{item.count}</span>
              ) : null}
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div
      className={`inline-flex items-center gap-1 rounded-[10px] border border-[var(--border-light)] bg-[var(--bg-soft)] p-1 overflow-x-auto ${className}`}
      role="tablist"
    >
      {items.map((item) => {
        const active = item.id === activeId;
        return (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(item.id)}
            className={`inline-flex items-center gap-1.5 rounded-[7px] px-3 py-1.5 text-[12.5px] font-medium whitespace-nowrap transition-colors ${
              active
                ? 'bg-[var(--bg-canvas)] text-[var(--ink-primary)] border border-[var(--border-light)]'
                : 'border border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]'
            }`}
          >
            {item.icon}
            {item.label}
            {item.count !== undefined ? (
              <span className="tabular-nums rounded-full bg-[var(--bg-soft)] px-1.5 text-[10.5px] text-[var(--ink-muted)]">
                {item.count}
              </span>
            ) : null}
          </button>
        );
      })}
    </div>
  );
}
