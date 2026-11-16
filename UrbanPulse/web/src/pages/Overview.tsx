import { Users, Activity, ShieldAlert, Clock, Zap, Eye, Video } from 'lucide-react';
import StatCard from '../components/StatCard';
import StatusBadge from '../components/StatusBadge';
import { Section } from '../components/Shared';
import { DEMO_TELEMETRY, DEMO_EVENTS, DEMO_SUMMARY, DEMO_HISTORY } from '../api/demoData';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';

export default function Overview() {
  const s = DEMO_SUMMARY;
  const hasAnomaly = s.has_anomaly;
  const latestTele = DEMO_TELEMETRY.slice(-60);

  return (
    <div className="animate-fade-up space-y-6">
      {/* System status banner */}
      <div className={`card-flat flex items-center justify-between ${hasAnomaly ? 'border-crit/30 shadow-glow-crit' : 'border-accent/20 shadow-glow'}`}>
        <div className="flex items-center gap-3">
          <div className={`w-2.5 h-2.5 rounded-full ${hasAnomaly ? 'bg-crit animate-pulse-dot' : 'bg-accent'}`} />
          <span className="text-sm font-medium">{hasAnomaly ? 'Anomaly Detected — Review Required' : 'All Systems Operational — Command Centre Ready'}</span>
          <StatusBadge status={hasAnomaly ? 'critical' : 'normal'} pulse={hasAnomaly} />
        </div>
        <div className="flex items-center gap-2 text-xs text-txt-muted">
          <span className="w-2 h-2 rounded-full bg-accent inline-block"></span>
          <span>YOLO11n + ByteTrack + LSTM Online</span>
        </div>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-4">
        <StatCard icon={<Users className="w-4 h-4" />} label="Total People (Peak)" value={s.max_crowd} sub={`Avg Count: ${s.avg_crowd}`} />
        <StatCard icon={<Eye className="w-4 h-4" />} label="Active Cameras" value="1 Feed" sub="UMN Feed Plaza" accent="secondary" />
        <StatCard icon={<Activity className="w-4 h-4" />} label="Movement Velocity" value={`${s.avg_speed} px/s`} sub={`Peak: ${s.max_speed} px/s`} />
        <StatCard icon={<ShieldAlert className="w-4 h-4" />} label="Recent Alerts" value={s.events_count} accent={s.events_count > 0 ? 'crit' : 'default'} sub="Debounced Engine" />
        <StatCard icon={<Clock className="w-4 h-4" />} label="Video Duration" value={`${s.duration_sec}s`} sub={`${s.fps} FPS Base`} accent="secondary" />
        <StatCard icon={<Zap className="w-4 h-4" />} label="Inference Time" value={`${s.inference_time_sec}s`} sub="97.24% Test Acc" accent="warn" />
      </div>

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-flat">
          <Section title="Crowd Density Overview">
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={latestTele}>
                  <defs>
                    <linearGradient id="gc" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#35D6C0" stopOpacity={0.25} />
                      <stop offset="100%" stopColor="#35D6C0" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${v.toFixed(1)}s`} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: '#151C24', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 8, fontSize: 12 }} />
                  <Area type="monotone" dataKey="person_count" stroke="#35D6C0" fill="url(#gc)" strokeWidth={2} name="Pedestrians" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>

        <div className="card-flat">
          <Section title="Movement Status & LSTM Anomaly Timeline">
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={latestTele}>
                  <defs>
                    <linearGradient id="ga" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#F05B67" stopOpacity={0.25} />
                      <stop offset="100%" stopColor="#F05B67" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tick={{ fontSize: 10 }} tickFormatter={(v: number) => `${v.toFixed(1)}s`} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ background: '#151C24', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 8, fontSize: 12 }} />
                  <Area type="monotone" dataKey="anomaly_probability" stroke="#F05B67" fill="url(#ga)" strokeWidth={2} name="Anomaly Score" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>
      </div>

      {/* Recent incident timeline & History */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <div className="lg:col-span-2 card-flat">
          <Section title="Recent Incident Timeline">
            {DEMO_EVENTS.length === 0 ? (
              <p className="text-sm text-txt-muted py-4">No incidents detected in the current session.</p>
            ) : (
              <div className="space-y-3">
                {DEMO_EVENTS.map((ev, i) => (
                  <div key={i} className="flex items-center gap-4 p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04] hover:border-crit/20 transition-colors">
                    <div className="w-9 h-9 rounded-lg bg-crit/10 flex items-center justify-center shrink-0">
                      <ShieldAlert className="w-5 h-5 text-crit" />
                    </div>
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate text-txt">{ev.event_type}</p>
                      <p className="text-xs text-txt-muted mt-0.5">
                        Interval: {ev.start_time} – {ev.end_time} ({ev.duration_sec.toFixed(1)}s) · Peak Anomaly Score: <span className="font-mono text-crit">{ev.peak_score.toFixed(3)}</span>
                      </p>
                    </div>
                    <StatusBadge status="critical" label="Pending Review" />
                  </div>
                ))}
              </div>
            )}
            <p className="text-[10px] text-txt-dim mt-4 italic">
              ℹ Standard Safety Nomenclature: All alerts designated as "Potentially Abnormal Movement" for human-in-the-loop audit.
            </p>
          </Section>
        </div>

        <div className="card-flat">
          <Section title="Feed Activity History">
            <div className="space-y-2.5">
              {DEMO_HISTORY.map((h) => (
                <div key={h.video_id} className="p-3 rounded-lg bg-white/[0.02] border border-white/[0.04]">
                  <div className="flex items-center gap-2">
                    <Video className="w-3.5 h-3.5 text-txt-muted" />
                    <p className="text-xs font-medium truncate text-txt">{h.video_name}</p>
                  </div>
                  <div className="flex items-center justify-between mt-2">
                    <span className="text-[11px] text-txt-muted">{h.timestamp.split(' ')[1]}</span>
                    <StatusBadge status={h.has_anomaly ? 'critical' : 'normal'} label={h.has_anomaly ? 'Anomaly Flagged' : 'Normal'} />
                  </div>
                </div>
              ))}
            </div>
            <p className="text-[10px] text-txt-dim mt-3 italic">Autonomous surveillance history log</p>
          </Section>
        </div>
      </div>
    </div>
  );
}
