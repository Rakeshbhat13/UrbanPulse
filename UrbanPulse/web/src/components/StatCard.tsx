import type { ReactNode } from 'react';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';

interface Props {
  icon: ReactNode;
  label: string;
  value: string | number;
  sub?: string;
  trend?: 'up' | 'down' | 'flat';
  accent?: 'default' | 'warn' | 'crit' | 'secondary';
}

const ACCENT_MAP = {
  default: 'bg-accent/10 text-accent border-accent/20',
  warn: 'bg-warn/10 text-warn border-warn/20',
  crit: 'bg-crit/10 text-crit border-crit/20',
  secondary: 'bg-secondary/10 text-secondary border-secondary/20',
};

const ICON_BG = {
  default: 'bg-accent/10 text-accent',
  warn: 'bg-warn/10 text-warn',
  crit: 'bg-crit/10 text-crit',
  secondary: 'bg-secondary/10 text-secondary',
};

export default function StatCard({ icon, label, value, sub, trend, accent = 'default' }: Props) {
  return (
    <div className="card group">
      <div className="flex items-start justify-between mb-3">
        <div className={`w-9 h-9 rounded-lg flex items-center justify-center ${ICON_BG[accent]}`}>
          {icon}
        </div>
        {trend && (
          <div className={`badge ${trend === 'up' ? 'badge-ok' : trend === 'down' ? 'badge-crit' : 'badge-info'}`}>
            {trend === 'up' ? <TrendingUp className="w-3 h-3" /> : trend === 'down' ? <TrendingDown className="w-3 h-3" /> : <Minus className="w-3 h-3" />}
          </div>
        )}
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {sub && <div className="text-[10px] text-txt-dim mt-0.5">{sub}</div>}
    </div>
  );
}
