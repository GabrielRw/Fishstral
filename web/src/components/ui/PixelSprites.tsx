export type PixelSpriteName = 'analyst' | 'tutor' | 'summarizer' | 'explorer' | 'cat';

export interface PixelSpriteProps {
  sprite: PixelSpriteName;
  size?: number;
  className?: string;
}

const HORIZON_BANDS = ['#FAF0CA', '#FFD700', '#FFB000', '#FF7A00', '#FA520F', '#E10500'];

export function PixelSprite({ sprite, size = 48, className = '' }: PixelSpriteProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 16 16"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      shapeRendering="crispEdges"
      className={className}
      aria-label={`${sprite} pixel sprite`}
    >
      {sprite === 'analyst' ? (
        <g>
          <rect x="7" y="1" width="2" height="2" fill="#06B6D4" />
          <rect x="4" y="3" width="8" height="6" fill="#18181B" />
          <rect x="5" y="4" width="6" height="4" fill="#22D3EE" />
          <rect x="6" y="5" width="1" height="2" fill="#18181B" />
          <rect x="9" y="5" width="1" height="2" fill="#18181B" />
          <rect x="5" y="9" width="6" height="4" fill="#18181B" />
          <rect x="6" y="10" width="4" height="2" fill="#67E8F9" />
          <rect x="3" y="9" width="2" height="3" fill="#0891B2" />
          <rect x="11" y="9" width="2" height="3" fill="#0891B2" />
          <rect x="5" y="13" width="2" height="2" fill="#18181B" />
          <rect x="9" y="13" width="2" height="2" fill="#18181B" />
        </g>
      ) : null}

      {sprite === 'tutor' ? (
        <g>
          <rect x="4" y="2" width="8" height="2" fill="#4C1D95" />
          <rect x="2" y="4" width="12" height="1" fill="#4C1D95" />
          <rect x="5" y="5" width="6" height="5" fill="#D946EF" />
          <rect x="6" y="6" width="1" height="2" fill="#18181B" />
          <rect x="9" y="6" width="1" height="2" fill="#18181B" />
          <rect x="7" y="8" width="2" height="1" fill="#FFFFFF" />
          <rect x="4" y="10" width="8" height="4" fill="#7C3AED" />
          <rect x="6" y="11" width="4" height="3" fill="#FDE047" />
          <rect x="3" y="11" width="1" height="3" fill="#4C1D95" />
          <rect x="12" y="11" width="1" height="3" fill="#4C1D95" />
        </g>
      ) : null}

      {sprite === 'summarizer' ? (
        <g>
          <rect x="3" y="2" width="10" height="10" fill="#1E1B4B" />
          <rect x="4" y="3" width="8" height="8" fill="#312E81" />
          <rect x="5" y="5" width="6" height="1" fill="#FDE047" />
          <rect x="5" y="7" width="4" height="1" fill="#FFFFFF" />
          <rect x="5" y="9" width="5" height="1" fill="#FA500F" />
          <rect x="6" y="12" width="4" height="2" fill="#1E1B4B" />
          <rect x="4" y="14" width="8" height="1" fill="#1E1B4B" />
        </g>
      ) : null}

      {sprite === 'explorer' ? (
        <g>
          <rect x="7" y="1" width="2" height="2" fill="#FA500F" />
          <rect x="4" y="3" width="8" height="7" fill="#7C3AED" />
          <rect x="5" y="4" width="6" height="4" fill="#C4B5FD" />
          <rect x="6" y="5" width="1" height="2" fill="#18181B" />
          <rect x="9" y="5" width="1" height="2" fill="#18181B" />
          <rect x="3" y="7" width="10" height="1" fill="#FFD800" />
          <rect x="5" y="10" width="6" height="3" fill="#5B21B6" />
          <rect x="4" y="13" width="3" height="2" fill="#18181B" />
          <rect x="9" y="13" width="3" height="2" fill="#18181B" />
        </g>
      ) : null}

      {sprite === 'cat' ? (
        <g>
          {/* Ears */}
          <rect x="3" y="4" width="2" height="2" fill="#18181B" />
          <rect x="9" y="4" width="2" height="2" fill="#18181B" />
          <rect x="4" y="5" width="1" height="1" fill="#FA500F" />
          <rect x="9" y="5" width="1" height="1" fill="#FA500F" />
          {/* Head */}
          <rect x="3" y="6" width="8" height="4" fill="#18181B" />
          <rect x="5" y="7" width="1" height="1" fill="#FFD800" />
          <rect x="8" y="7" width="1" height="1" fill="#FFD800" />
          <rect x="6" y="8" width="2" height="1" fill="#FA500F" />
          {/* Body */}
          <rect x="4" y="10" width="7" height="4" fill="#18181B" />
          <rect x="6" y="11" width="3" height="2" fill="#FFFFFF" />
          {/* Tail */}
          <rect x="11" y="12" width="2" height="1" fill="#18181B" />
          <rect x="12" y="10" width="2" height="2" fill="#18181B" />
          {/* Paws */}
          <rect x="4" y="14" width="2" height="1" fill="#18181B" />
          <rect x="9" y="14" width="2" height="1" fill="#18181B" />
        </g>
      ) : null}
    </svg>
  );
}

export interface PixelHorizonProps {
  className?: string;
  bandHeight?: number;
  showCat?: boolean;
}

export function PixelHorizon({ className = '', bandHeight = 14, showCat = true }: PixelHorizonProps) {
  return (
    <div className={`relative w-full overflow-hidden ${className}`} aria-hidden="true">
      {showCat ? (
        <div className="pointer-events-none relative z-10 mx-auto max-w-[1160px] px-6 -mb-[6px] flex justify-end pr-12 sm:pr-24">
          <PixelSprite sprite="cat" size={44} />
        </div>
      ) : null}
      <div className="flex w-full flex-col">
        {HORIZON_BANDS.map((color) => (
          <div key={color} style={{ backgroundColor: color, height: `${bandHeight}px` }} className="w-full" />
        ))}
      </div>
    </div>
  );
}
