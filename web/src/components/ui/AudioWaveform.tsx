import { useEffect, useState } from 'react';
import { Pause, Play } from 'lucide-react';

const BARS = [
  24, 42, 68, 52, 84, 96, 60, 38, 72, 88, 48, 30, 64, 92, 74, 46,
  58, 86, 40, 76, 98, 62, 34, 54, 80, 90, 44, 28, 66, 78, 50, 36,
  70, 94, 56, 42, 82, 60, 32, 48,
];

const SPEEDS = [1, 1.25, 1.5] as const;

export interface AudioWaveformProps {
  title?: string;
  durationSeconds?: number;
  className?: string;
}

function formatTime(seconds: number) {
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function AudioWaveform({
  title = 'Briefing recording.wav',
  durationSeconds = 92,
  className = '',
}: AudioWaveformProps) {
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0.28);
  const [speedIndex, setSpeedIndex] = useState(0);

  const speed = SPEEDS[speedIndex];

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setProgress((prev) => {
        const next = prev + (0.25 * speed) / durationSeconds;
        if (next >= 1) {
          setPlaying(false);
          return 0;
        }
        return next;
      });
    }, 250);
    return () => window.clearInterval(id);
  }, [playing, speed, durationSeconds]);

  const elapsed = progress * durationSeconds;

  return (
    <div
      className={`flex flex-wrap items-center gap-3 rounded-[12px] border border-[var(--border-light)] bg-[var(--bg-canvas)] px-4 py-3 ${className}`}
    >
      <button
        type="button"
        onClick={() => setPlaying((p) => !p)}
        className="inline-flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-[#FA500F] text-white transition-colors hover:bg-[#E04308]"
        aria-label={playing ? 'Pause audio' : 'Play audio'}
      >
        {playing ? <Pause className="h-4 w-4 fill-current" /> : <Play className="h-4 w-4 translate-x-[1px] fill-current" />}
      </button>

      <div className="min-w-[200px] flex-1 space-y-1">
        <div className="flex items-center justify-between gap-2 text-[12px]">
          <span className="font-medium text-[var(--ink-primary)] truncate">{title}</span>
          <span className="tabular-nums font-mono text-[11.5px] text-[var(--ink-muted)]">
            {formatTime(elapsed)} / {formatTime(durationSeconds)}
          </span>
        </div>

        <div className="flex h-8 items-center gap-[3px]" role="slider" aria-label="Audio progress" aria-valuenow={Math.round(progress * 100)} aria-valuemin={0} aria-valuemax={100}>
          {BARS.map((height, idx) => {
            const ratio = idx / BARS.length;
            const active = ratio <= progress;
            return (
              <button
                key={idx}
                type="button"
                onClick={() => setProgress(ratio)}
                className="flex h-full flex-1 items-center focus:outline-none"
                aria-label={`Jump to ${Math.round(ratio * 100)} percent`}
              >
                <span
                  className={`block w-full rounded-full transition-colors duration-100 ${
                    active ? 'bg-[#FA500F]' : 'bg-[var(--border-light)] hover:bg-[var(--ink-muted)]'
                  }`}
                  style={{ height: `${Math.max(18, height)}%` }}
                />
              </button>
            );
          })}
        </div>
      </div>

      <button
        type="button"
        onClick={() => setSpeedIndex((idx) => (idx + 1) % SPEEDS.length)}
        className="tabular-nums rounded-[7px] border border-[var(--border-light)] bg-[var(--bg-soft)] px-2.5 py-1 text-[12px] font-medium text-[var(--ink-primary)] hover:border-[var(--border-strong)]"
        aria-label="Change playback speed"
      >
        {speed}x
      </button>
    </div>
  );
}
