const FIRE_STOPS = ['#FFD800', '#FFAF01', '#FF8204', '#FA500F', '#E51300', '#C4001D'];

export interface FireRampBarProps {
  variant?: 'blocks' | 'mosaic';
  height?: number;
  className?: string;
}

export function FireRampBar({ variant = 'blocks', height = 6, className = '' }: FireRampBarProps) {
  if (variant === 'mosaic') {
    const cells = 24;
    return (
      <div
        className={`grid w-full gap-[2px] ${className}`}
        style={{ gridTemplateColumns: `repeat(${cells}, minmax(0, 1fr))` }}
        role="progressbar"
        aria-label="Reasoning progress"
      >
        {Array.from({ length: cells }).map((_, idx) => {
          const stopIdx = Math.min(FIRE_STOPS.length - 1, Math.floor((idx / cells) * FIRE_STOPS.length));
          const rowColor = FIRE_STOPS[stopIdx];
          const delay = (idx % 12) * 0.09;
          return (
            <span
              key={idx}
              className="mistral-mosaic-cell block w-full"
              style={{
                height: `${Math.max(4, height)}px`,
                backgroundColor: rowColor,
                animationDelay: `${delay}s`,
              }}
            />
          );
        })}
      </div>
    );
  }

  return (
    <div
      className={`mistral-fire-ramp w-full ${className}`}
      style={{ height: `${height}px` }}
      aria-hidden="true"
    />
  );
}
