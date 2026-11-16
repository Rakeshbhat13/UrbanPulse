import { useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  LayoutDashboard, MonitorPlay, BarChart3, ShieldAlert,
  ClipboardList, FileBarChart, Settings, ChevronLeft, ChevronRight,
  Radio,
} from 'lucide-react';

const NAV = [
  { to: '/',            icon: LayoutDashboard, label: 'Overview' },
  { to: '/monitoring',  icon: MonitorPlay,     label: 'Live Monitoring' },
  { to: '/analytics',   icon: BarChart3,       label: 'Crowd Analytics' },
  { to: '/anomaly',     icon: ShieldAlert,     label: 'Anomaly Detection' },
  { to: '/incidents',   icon: ClipboardList,   label: 'Incident History' },
  { to: '/reports',     icon: FileBarChart,    label: 'Reports' },
  { to: '/settings',    icon: Settings,        label: 'Settings' },
];

export default function Sidebar() {
  const [collapsed, setCollapsed] = useState(false);
  const location = useLocation();

  return (
    <aside
      className={`flex flex-col h-screen bg-bg-card border-r border-white/[0.06]
                  transition-all duration-300 ${collapsed ? 'w-[68px]' : 'w-[240px]'}`}
    >
      {/* Brand */}
      <div className="flex items-center gap-3 px-4 h-16 border-b border-white/[0.06] shrink-0">
        <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center shrink-0">
          <Radio className="w-4 h-4 text-accent" />
        </div>
        {!collapsed && (
          <div className="overflow-hidden">
            <h1 className="text-sm font-semibold text-txt leading-tight truncate">UrbanPulse</h1>
            <p className="text-[10px] text-txt-muted leading-tight">AI Crowd Intelligence</p>
          </div>
        )}
      </div>

      {/* Nav items */}
      <nav className="flex-1 py-3 px-2 space-y-0.5 overflow-y-auto">
        {NAV.map(({ to, icon: Icon, label }) => {
          const active = location.pathname === to;
          return (
            <NavLink
              key={to}
              to={to}
              className={`group flex items-center gap-3 px-3 py-2.5 rounded-lg text-[13px] font-medium
                         transition-all duration-200 relative
                         ${active
                           ? 'bg-accent/[0.08] text-accent'
                           : 'text-txt-muted hover:text-txt hover:bg-white/[0.04]'}`}
            >
              {active && (
                <div className="absolute left-0 top-1/2 -translate-y-1/2 w-[3px] h-5 rounded-r-full bg-accent" />
              )}
              <Icon className={`w-[18px] h-[18px] shrink-0 ${active ? 'text-accent' : 'text-txt-dim group-hover:text-txt-muted'}`} />
              {!collapsed && <span className="truncate">{label}</span>}
            </NavLink>
          );
        })}
      </nav>

      {/* Collapse toggle */}
      <button
        onClick={() => setCollapsed(!collapsed)}
        className="flex items-center justify-center h-10 border-t border-white/[0.06]
                   text-txt-dim hover:text-txt-muted transition-colors shrink-0"
      >
        {collapsed ? <ChevronRight className="w-4 h-4" /> : <ChevronLeft className="w-4 h-4" />}
      </button>
    </aside>
  );
}
