import { useEffect, useState } from 'react';
import { ImageOff } from 'lucide-react';
import { EmptyState } from './ui';

export interface FigureFrameProps {
  src: string;
  alt: string;
  caption: string;
  fallbackTitle?: string;
  fallbackDescription?: string;
}

export function FigureFrame({
  src,
  alt,
  caption,
  fallbackTitle = 'Figure not exported yet.',
  fallbackDescription = 'Run the audit or benchmark script to render this visual.',
}: FigureFrameProps) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (failed) {
    return (
      <EmptyState
        title={fallbackTitle}
        description={fallbackDescription}
        icon={<ImageOff className="h-5 w-5" />}
      />
    );
  }

  return (
    <figure className="overflow-hidden rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-canvas)]">
      <div className="bg-[var(--bg-soft)] p-2">
        <img
          src={src}
          alt={alt}
          onError={() => setFailed(true)}
          className="h-auto w-full rounded-[8px] border border-[var(--border-subtle)] bg-white object-contain"
        />
      </div>
      <figcaption className="border-t border-[var(--border-subtle)] px-4 py-2.5 text-[12px] text-[var(--ink-secondary)]">
        {caption}
      </figcaption>
    </figure>
  );
}
