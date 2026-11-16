import { useLocation } from 'react-router-dom';
import { Bell, Search, Wifi } from 'lucide-react';

const TITLES: Record<string, string> = {
  '/': 'System Overview',
  '/monitoring': 'Live Monitoring',
  '/analytics': 'Crowd Analytics',
  '/anomaly': 'Anomaly Detection',
  '/incidents': 'Incident History',
  '/reports': 'Reports & Export',
  '/settings': 'Settings',
};

interface Props {
  connected: boolean;
  alertCount: number;
}

export default function TopBar({ connected, alertCount }: Props) {
  const { pathname } = useLocation();
  const title = TITLES[pathname] ?? 'UrbanPulse';

  return (
    <header className="flex items-center justify-between h-14 px-6 border-b border-white/[0.06] bg-bg-card/60 backdrop-blur-sm shrink-0">
      <h2 className="text-sm font-semibold text-txt">{title}</h2>

      <div className="flex items-center gap-4">
        {/* Search placeholder */}
        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-white/[0.04] border border-white/[0.06] text-txt-dim text-xs">
          <Search className="w-3.5 h-3.5" />
          <span>Search…</span>
        </div>

        {/* Connection status */}
        <div className={`flex items-center gap-1.5 text-xs ${connected ? 'text-accent' : 'text-crit'}`}>
          <Wifi className="w-3.5 h-3.5" />
          <span className="hidden sm:inline">{connected ? 'Connected' : 'Offline'}</span>
        </div>

        {/* Alerts bell */}
        <button className="relative p-1.5 rounded-lg hover:bg-white/[0.04] transition-colors">
          <Bell className="w-4 h-4 text-txt-muted" />
          {alertCount > 0 && (
            <span className="absolute -top-0.5 -right-0.5 w-4 h-4 rounded-full bg-crit text-[9px] text-white
                           flex items-center justify-center font-bold">{alertCount}</span>
          )}
        </button>

        {/* User avatar */}
        <div className="w-8 h-8 rounded-full bg-secondary/20 border border-secondary/30 flex items-center justify-center">
          <span className="text-xs font-semibold text-secondary">OP</span>
        </div>
      </div>
    </header>
  );
}
