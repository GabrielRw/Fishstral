import { useId } from 'react';

export interface MistralLogoProps {
  variant?: 'badge' | 'fire' | 'solid';
  size?: number;
  className?: string;
}

export function MistralLogo({ variant = 'badge', size = 32, className = '' }: MistralLogoProps) {
  const gradId = useId();

  const pixelM = (fill: string) => (
    <g fill={fill}>
      {/* Row 1: ears */}
      <rect x="6" y="7" width="4" height="4" />
      <rect x="22" y="7" width="4" height="4" />
      {/* Row 2: inner upper */}
      <rect x="6" y="11" width="8" height="4" />
      <rect x="18" y="11" width="8" height="4" />
      {/* Row 3: center bridge */}
      <rect x="6" y="15" width="20" height="4" />
      {/* Row 4: columns */}
      <rect x="6" y="19" width="4" height="4" />
      <rect x="14" y="19" width="4" height="4" />
      <rect x="22" y="19" width="4" height="4" />
      {/* Row 5: feet */}
      <rect x="4" y="23" width="8" height="3" />
      <rect x="20" y="23" width="8" height="3" />
    </g>
  );

  if (variant === 'badge') {
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        aria-label="Mistral pixel emblem"
      >
        <defs>
          <linearGradient id={gradId} x1="16" y1="0" x2="16" y2="32" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FFD800" />
            <stop offset="35%" stopColor="#FF8204" />
            <stop offset="70%" stopColor="#FA500F" />
            <stop offset="100%" stopColor="#C4001D" />
          </linearGradient>
        </defs>
        <rect width="32" height="32" rx="7" fill={`url(#${gradId})`} />
        {pixelM('#FFFFFF')}
      </svg>
    );
  }

  if (variant === 'fire') {
    return (
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={className}
        aria-label="Mistral pixel emblem"
      >
        <g>
          <rect x="6" y="7" width="4" height="4" fill="#FFD800" />
          <rect x="22" y="7" width="4" height="4" fill="#FFD800" />
          <rect x="6" y="11" width="8" height="4" fill="#FFAF01" />
          <rect x="18" y="11" width="8" height="4" fill="#FFAF01" />
          <rect x="6" y="15" width="20" height="4" fill="#FF8204" />
          <rect x="6" y="19" width="4" height="4" fill="#FA500F" />
          <rect x="14" y="19" width="4" height="4" fill="#FA500F" />
          <rect x="22" y="19" width="4" height="4" fill="#FA500F" />
          <rect x="4" y="23" width="8" height="3" fill="#E51300" />
          <rect x="20" y="23" width="8" height="3" fill="#C4001D" />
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
      aria-label="Mistral pixel emblem"
    >
      {pixelM('currentColor')}
    </svg>
  );
}
