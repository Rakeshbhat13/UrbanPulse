import { Loader2 } from 'lucide-react';
import type { ReactNode } from 'react';

/* Loading skeleton */
export function LoadingState({ message = 'Loading…' }: { message?: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-16 gap-3 animate-fade-up">
      <Loader2 className="w-6 h-6 text-accent animate-spin" />
      <p className="text-sm text-txt-muted">{message}</p>
    </div>
  );
}

/* Empty state */
export function EmptyState({ icon, title, desc }: { icon: ReactNode; title: string; desc: string }) {
  return (
    <div className="flex flex-col items-center justify-center py-16 gap-3 animate-fade-up">
      <div className="w-12 h-12 rounded-xl bg-white/[0.04] flex items-center justify-center text-txt-dim">{icon}</div>
      <p className="text-sm font-medium text-txt">{title}</p>
      <p className="text-xs text-txt-muted max-w-xs text-center">{desc}</p>
    </div>
  );
}

/* Progress bar */
export function ProgressBar({ value, label }: { value: number; label?: string }) {
  const pct = Math.min(Math.max(value * 100, 0), 100);
  return (
    <div className="w-full">
      {label && <div className="flex items-center justify-between mb-1.5">
        <span className="text-xs text-txt-muted">{label}</span>
        <span className="text-xs font-medium text-accent tabular-nums">{pct.toFixed(0)}%</span>
      </div>}
      <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
        <div
          className="h-full rounded-full bg-gradient-to-r from-accent/80 to-accent transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

/* Section wrapper */
export function Section({ title, children, action }: { title: string; children: ReactNode; action?: ReactNode }) {
  return (
    <div>
      <div className="flex items-center justify-between mb-4">
        <h3 className="section-title mb-0">{title}</h3>
        {action}
      </div>
      {children}
    </div>
  );
}
