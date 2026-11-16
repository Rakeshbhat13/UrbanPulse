interface Props {
  status: 'normal' | 'warning' | 'critical' | 'pending' | 'processing' | 'offline';
  label?: string;
  pulse?: boolean;
}

const STYLES: Record<string, string> = {
  normal: 'badge-ok',
  warning: 'badge-warn',
  critical: 'badge-crit',
  pending: 'badge-info',
  processing: 'badge-info',
  offline: 'bg-white/[0.06] text-txt-dim',
};

const LABELS: Record<string, string> = {
  normal: 'Normal',
  warning: 'Warning',
  critical: 'Alert Active',
  pending: 'Pending Review',
  processing: 'Processing',
  offline: 'Offline',
};

const DOT_COLORS: Record<string, string> = {
  normal: 'bg-accent',
  warning: 'bg-warn',
  critical: 'bg-crit',
  pending: 'bg-secondary',
  processing: 'bg-secondary',
  offline: 'bg-txt-dim',
};

export default function StatusBadge({ status, label, pulse = false }: Props) {
  return (
    <span className={`badge ${STYLES[status]}`}>
      <span className={`w-1.5 h-1.5 rounded-full ${DOT_COLORS[status]} ${pulse ? 'animate-pulse-dot' : ''}`} />
      {label ?? LABELS[status]}
    </span>
  );
}
