import { useId } from 'react';

export interface FishstralLogoProps {
  variant?: 'badge' | 'fire' | 'solid';
  size?: number;
  className?: string;
}

export type MistralLogoProps = FishstralLogoProps;

interface PixelRect {
  x: number;
  y: number;
  w: number;
  h: number;
  fill: string;
}

const FIRE_FISH_RECTS: PixelRect[] = [
  // Dorsal fin (y=4 to y=8)
  { x: 14, y: 4, w: 4, h: 2, fill: '#FFD800' },
  { x: 12, y: 6, w: 8, h: 2, fill: '#FFD800' },

  // Upper back crown highlight and upper body (y=8 to y=12)
  { x: 12, y: 8, w: 2, h: 2, fill: '#FFAF01' },
  { x: 14, y: 8, w: 6, h: 2, fill: '#FFD800' },
  { x: 20, y: 8, w: 4, h: 2, fill: '#FFAF01' },
  { x: 10, y: 10, w: 16, h: 2, fill: '#FFAF01' },

  // Main body and upper nose (y=12 to y=16)
  { x: 8, y: 12, w: 20, h: 2, fill: '#FF8204' },
  { x: 6, y: 14, w: 24, h: 2, fill: '#FF8204' },

  // Lower body with subtle mouth notch at x=26 to x=30 (y=16 to y=20)
  { x: 6, y: 16, w: 20, h: 2, fill: '#FA500F' },
  { x: 8, y: 18, w: 20, h: 2, fill: '#FA500F' },

  // Lower belly edge (y=20 to y=22)
  { x: 10, y: 20, w: 16, h: 2, fill: '#E51300' },

  // Lower chin curve and pelvic fin (y=22 to y=26)
  { x: 12, y: 22, w: 12, h: 2, fill: '#E51300' },
  { x: 14, y: 24, w: 6, h: 2, fill: '#C4001D' },

  // Forked tail fin on the left (x=2 to x=6) connected to waist (x=6 to x=8)
  { x: 2, y: 10, w: 2, h: 4, fill: '#FA500F' },
  { x: 4, y: 12, w: 2, h: 4, fill: '#FF8204' },
  { x: 4, y: 16, w: 2, h: 4, fill: '#FA500F' },
  { x: 2, y: 18, w: 2, h: 4, fill: '#E51300' },
];

const SILHOUETTE_RECTS: Array<{ x: number; y: number; w: number; h: number }> = [
  { x: 14, y: 4, w: 4, h: 2 },
  { x: 12, y: 6, w: 8, h: 2 },
  { x: 12, y: 8, w: 12, h: 2 },
  { x: 10, y: 10, w: 16, h: 2 },
  { x: 8, y: 12, w: 20, h: 2 },
  { x: 6, y: 14, w: 24, h: 2 },
  { x: 6, y: 16, w: 20, h: 2 },
  { x: 8, y: 18, w: 20, h: 2 },
  { x: 10, y: 20, w: 16, h: 2 },
  { x: 12, y: 22, w: 12, h: 2 },
  { x: 14, y: 24, w: 6, h: 2 },
  { x: 2, y: 10, w: 2, h: 4 },
  { x: 4, y: 12, w: 2, h: 8 },
  { x: 2, y: 18, w: 2, h: 4 },
];

export function FishstralLogo({ variant = 'fire', size = 32, className = '' }: FishstralLogoProps) {
  const gradId = useId();
  const maskId = useId();

  if (variant === 'badge') {
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        shapeRendering="crispEdges"
        aria-label="Fishstral orange pixel fish logo"
      >
        <defs>
          <linearGradient id={gradId} x1="16" y1="0" x2="16" y2="32" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FFD800" />
            <stop offset="35%" stopColor="#FF8204" />
            <stop offset="70%" stopColor="#FA500F" />
            <stop offset="100%" stopColor="#C4001D" />
          </linearGradient>
        </defs>
        <rect width="32" height="32" rx="7" fill={`url(#${gradId})`} shapeRendering="geometricPrecision" />
        <g fill="#FFFFFF">
          {SILHOUETTE_RECTS.map((r) => (
            <rect key={`${r.x}-${r.y}`} x={r.x} y={r.y} width={r.w} height={r.h} />
          ))}
        </g>
        <rect x="22" y="12" width="2" height="2" fill="#FA500F" />
      </svg>
    );
  }

  if (variant === 'solid') {
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        shapeRendering="crispEdges"
        aria-label="Fishstral orange pixel fish logo"
      >
        <defs>
          <mask id={maskId}>
            <rect width="32" height="32" fill="#FFFFFF" />
            <rect x="22" y="12" width="2" height="2" fill="#000000" />
          </mask>
        </defs>
        <g fill="currentColor" mask={`url(#${maskId})`}>
          {SILHOUETTE_RECTS.map((r) => (
            <rect key={`${r.x}-${r.y}`} x={r.x} y={r.y} width={r.w} height={r.h} />
          ))}
        </g>
      </svg>
    );
  }

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      shapeRendering="crispEdges"
      aria-label="Fishstral orange pixel fish logo"
    >
      <g>
        {FIRE_FISH_RECTS.map((r) => (
          <rect key={`${r.x}-${r.y}-${r.fill}`} x={r.x} y={r.y} width={r.w} height={r.h} fill={r.fill} />
        ))}
        {/* Dark pixel eye with tiny bright highlight glint */}
        <rect x="22" y="12" width="2" height="2" fill="#111113" />
        <rect x="22" y="12" width="1" height="1" fill="#FFFFFF" />
      </g>
    </svg>
  );
}

export const MistralLogo = FishstralLogo;
