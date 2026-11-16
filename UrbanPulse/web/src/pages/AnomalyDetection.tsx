import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine,
  ResponsiveContainer,
} from 'recharts';
import { ShieldAlert, ShieldCheck, Clock, BarChart3, AlertOctagon, CheckCircle2 } from 'lucide-react';
import { Section } from '../components/Shared';
import StatusBadge from '../components/StatusBadge';
import StatCard from '../components/StatCard';
import { DEMO_TELEMETRY, DEMO_EVENTS, DEMO_SUMMARY } from '../api/demoData';

const TT_STYLE = {
  background: '#151C24',
  border: '1px solid rgba(255,255,255,0.08)',
  borderRadius: 8,
  fontSize: 12,
  color: '#E8EDF2',
};

export default function AnomalyDetection() {
  const data = DEMO_TELEMETRY;
  const events = DEMO_EVENTS;
  const s = DEMO_SUMMARY;
  const normalCount = data.filter((r) => r.alert_status === 'NORMAL').length;
  const abnormalCount = data.filter((r) => r.alert_status !== 'NORMAL').length;

  return (
    <div className="animate-fade-up space-y-6">
      {/* Top Engine Notice */}
      <div className="card-flat flex items-center justify-between py-3 border-crit/20">
        <div className="flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-crit" />
          <span className="text-xs font-semibold uppercase tracking-wider text-txt">
            TEMPORAL LSTM SEQUENCE CLASSIFIER & DEBOUNCED PERSISTENCE ENGINE
          </span>
        </div>
        <span className="text-xs text-txt-muted">30-Step Sliding Window · 3-Window Raise & Clear State Machine</span>
      </div>

      {/* KPI row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard icon={<ShieldAlert className="w-4 h-4" />} label="Peak Anomaly Score" value={s.peak_anomaly_score.toFixed(3)} accent="crit" sub="Threshold: 0.9354" />
        <StatCard icon={<ShieldCheck className="w-4 h-4" />} label="Normal Windows" value={normalCount} accent="default" sub="Orderly Movement" />
        <StatCard icon={<AlertOctagon className="w-4 h-4" />} label="Abnormal Windows" value={abnormalCount} accent="crit" sub="Panic / Sudden Dispersal" />
        <StatCard icon={<BarChart3 className="w-4 h-4" />} label="Confirmed Incidents" value={events.length} accent="warn" sub="Debounced & Clustered" />
      </div>

      {/* Main anomaly timeline with threshold */}
      <div className="card-flat">
        <Section title="LSTM Anomaly Probability & Decision Threshold">
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data}>
                <defs>
                  <linearGradient id="anomGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#F05B67" stopOpacity={0.3} />
                    <stop offset="100%" stopColor="#F05B67" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 1.05]} tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={TT_STYLE} formatter={(v: number) => [v.toFixed(4), 'Score']} />
                <ReferenceLine
                  y={0.9354}
                  stroke="#F5B942"
                  strokeDasharray="6 4"
                  strokeWidth={1.5}
                  label={{ value: 'Decision Threshold (0.9354)', position: 'insideTopLeft', fill: '#F5B942', fontSize: 11 }}
                />
                <Area type="monotone" dataKey="anomaly_probability" stroke="#F05B67" fill="url(#anomGrad)" strokeWidth={2} name="Anomaly Score" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Section>
      </div>

      {/* Activity Indicators Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-flat border-accent/20">
          <Section title="Routine Activity Baseline (Class 0)">
            <div className="flex items-start gap-4 p-4 rounded-lg bg-accent/[0.03] border border-accent/10">
              <CheckCircle2 className="w-6 h-6 text-accent shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="text-sm font-semibold text-txt">Orderly Pedestrian Motion</p>
                <p className="text-xs text-txt-muted leading-relaxed">
                  Low velocity divergence, high directional flow consistency (R &gt; 0.70), and gradual crowd count transitions.
                </p>
                <div className="flex items-center gap-2 pt-1 text-[11px] text-accent">
                  <span className="w-1.5 h-1.5 rounded-full bg-accent inline-block"></span>
                  <span>Evaluated as normal baseline</span>
                </div>
              </div>
            </div>
          </Section>
        </div>

        <div className="card-flat border-crit/20">
          <Section title="Divergent Activity Profile (Class 1)">
            <div className="flex items-start gap-4 p-4 rounded-lg bg-crit/[0.03] border border-crit/10">
              <AlertOctagon className="w-6 h-6 text-crit shrink-0 mt-0.5" />
              <div className="space-y-1">
                <p className="text-sm font-semibold text-txt">Sudden Dispersal & Outlier Acceleration</p>
                <p className="text-xs text-txt-muted leading-relaxed">
                  Rapid velocity spikes (&gt; 90 px/s), chaotic multi-directional scattering (variance &gt; 0.60), and rapid person depletion.
                </p>
                <div className="flex items-center gap-2 pt-1 text-[11px] text-crit">
                  <span className="w-1.5 h-1.5 rounded-full bg-crit inline-block"></span>
                  <span>Designated: Potentially Abnormal Movement</span>
                </div>
              </div>
            </div>
          </Section>
        </div>
      </div>

      {/* Event Details & Review Table */}
      <div className="card-flat">
        <Section title="Debounced Anomaly Intervals & Operator Audit Log">
          {events.length === 0 ? (
            <p className="text-sm text-txt-muted py-6 text-center">No persistent abnormal crowd movement events detected.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-white/[0.06] text-txt-muted">
                    <th className="text-left py-3 px-3 text-xs font-semibold">EVENT #</th>
                    <th className="text-left py-3 px-3 text-xs font-semibold">TIME INTERVAL</th>
                    <th className="text-left py-3 px-3 text-xs font-semibold">DURATION</th>
                    <th className="text-left py-3 px-3 text-xs font-semibold">PEAK PROBABILITY</th>
                    <th className="text-left py-3 px-3 text-xs font-semibold">CLASSIFICATION</th>
                    <th className="text-left py-3 px-3 text-xs font-semibold">AUDIT STATUS</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev, i) => (
                    <tr key={i} className="border-b border-white/[0.03] hover:bg-white/[0.02] transition-colors">
                      <td className="py-3 px-3 font-semibold text-txt">INC-00{i + 1}</td>
                      <td className="py-3 px-3 text-txt">{ev.start_time} – {ev.end_time}</td>
                      <td className="py-3 px-3 text-txt-muted">{ev.duration_sec.toFixed(1)}s</td>
                      <td className="py-3 px-3 font-mono font-semibold text-crit">{ev.peak_score.toFixed(3)}</td>
                      <td className="py-3 px-3 text-txt">{ev.event_type}</td>
                      <td className="py-3 px-3">
                        <StatusBadge status="critical" label="Pending Review" />
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Section>
      </div>
    </div>
  );
}
