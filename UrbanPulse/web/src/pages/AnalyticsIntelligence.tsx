import {
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, ResponsiveContainer, Legend
} from 'recharts';
import {
  BarChart3, TrendingUp, Compass, ShieldAlert, CheckCircle2, AlertOctagon, Brain, Eye
} from 'lucide-react';
import { Section } from '../components/Shared';
import StatCard from '../components/StatCard';
import { DEMO_TELEMETRY, DEMO_SUMMARY } from '../api/demoData';

const TT_STYLE = {
  background: '#151C24',
  border: '1px solid rgba(255,255,255,0.08)',
  borderRadius: 8,
  fontSize: 12,
  color: '#E8EDF2',
};

export default function AnalyticsIntelligence() {
  const data = DEMO_TELEMETRY;
  const s = DEMO_SUMMARY;

  const avgFlow = (data.reduce((a, r) => a + r.flow_consistency, 0) / data.length).toFixed(2);
  const avgDirVar = (data.reduce((a, r) => a + r.direction_variation, 0) / data.length).toFixed(2);

  return (
    <div className="animate-fade-up space-y-6">
      {/* ── Top Feature Engine Banner ────────────────────────────────────────── */}
      <div className="card-flat flex items-center justify-between py-3 border-accent/20">
        <div className="flex items-center gap-2.5">
          <Brain className="w-4 h-4 text-accent" />
          <span className="text-xs font-semibold uppercase tracking-wider text-txt">
            10-DIMENSIONAL KINEMATIC DYNAMICS & TEMPORAL LSTM SEQUENCE INTELLIGENCE
          </span>
        </div>
        <span className="text-xs text-txt-muted">Input: (30, 10) · Circular Direction Vectors · Rolling Density Changes</span>
      </div>

      {/* ── Summary KPI Row ─────────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard icon={<Eye className="w-4 h-4" />} label="Peak Crowd Volume" value={`${s.max_crowd} persons`} sub={`Average: ${s.avg_crowd} persons`} />
        <StatCard icon={<TrendingUp className="w-4 h-4" />} label="Mean Velocity" value={`${s.avg_speed} px/s`} sub="Median Flow Speed" accent="secondary" />
        <StatCard icon={<BarChart3 className="w-4 h-4" />} label="Peak Velocity" value={`${s.max_speed} px/s`} sub="Sudden Sprint / Run" accent="warn" />
        <StatCard icon={<ShieldAlert className="w-4 h-4" />} label="Peak Anomaly Score" value={s.peak_anomaly_score.toFixed(3)} sub="Threshold: 0.9354" accent="crit" />
      </div>

      {/* ── 2 Main Synchronized Intelligence Charts ─────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Chart 1: Crowd Volume */}
        <div className="card-flat">
          <Section title="Crowd Volume & Density Progression">
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data}>
                  <defs>
                    <linearGradient id="cGrad2" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#35D6C0" stopOpacity={0.25} />
                      <stop offset="100%" stopColor="#35D6C0" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TT_STYLE} />
                  <Area type="monotone" dataKey="person_count" stroke="#35D6C0" fill="url(#cGrad2)" strokeWidth={2} name="Pedestrians" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>

        {/* Chart 2: LSTM Anomaly Probability with Decision Threshold */}
        <div className="card-flat">
          <Section title="LSTM Anomaly Probability & Decision Threshold">
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={data}>
                  <defs>
                    <linearGradient id="aGrad2" x1="0" y1="0" x2="0" y2="1">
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
                    strokeDasharray="4 4"
                    strokeWidth={1.5}
                    label={{ value: 'Tuned Threshold (0.9354)', position: 'insideTopLeft', fill: '#F5B942', fontSize: 10 }}
                  />
                  <Area type="monotone" dataKey="anomaly_probability" stroke="#F05B67" fill="url(#aGrad2)" strokeWidth={2} name="Score" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>
      </div>

      {/* ── Kinematic Velocity Breakdown ────────────────────────────────────── */}
      <div className="card-flat">
        <Section title="Multi-Velocity Kinematic Distribution (px/s)">
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={TT_STYLE} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line type="monotone" dataKey="avg_speed" stroke="#35D6C0" strokeWidth={2} dot={false} name="Mean Velocity" />
                <Line type="monotone" dataKey="median_speed" stroke="#648CFF" strokeWidth={2} dot={false} name="Median Velocity" />
                <Line type="monotone" dataKey="max_speed" stroke="#F5B942" strokeWidth={1.5} strokeDasharray="4 3" dot={false} name="Peak Sprint Speed" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </Section>
      </div>

      {/* ── Behavioral Profile Comparison ───────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-flat border-accent/20">
          <div className="flex items-start gap-4 p-4 rounded-lg bg-accent/[0.03] border border-accent/10">
            <CheckCircle2 className="w-6 h-6 text-accent shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="text-sm font-semibold text-txt">Routine Baseline Movement (Class 0)</p>
              <p className="text-xs text-txt-muted leading-relaxed">
                Smooth velocity distribution, high directional flow consistency (R &gt; 0.70), and stable crowd numbers over time.
              </p>
              <div className="flex items-center gap-2 pt-1 text-[11px] text-accent">
                <span className="w-1.5 h-1.5 rounded-full bg-accent inline-block" />
                <span>Verified as nominal pedestrian flow</span>
              </div>
            </div>
          </div>
        </div>

        <div className="card-flat border-crit/20">
          <div className="flex items-start gap-4 p-4 rounded-lg bg-crit/[0.03] border border-crit/10">
            <AlertOctagon className="w-6 h-6 text-crit shrink-0 mt-0.5" />
            <div className="space-y-1">
              <p className="text-sm font-semibold text-txt">Potentially Abnormal Movement (Class 1)</p>
              <p className="text-xs text-txt-muted leading-relaxed">
                Sudden velocity spikes (&gt; 90 px/s), chaotic multi-directional scattering (direction variation &gt; 0.60), and rapid crowd depletion.
              </p>
              <div className="flex items-center gap-2 pt-1 text-[11px] text-crit">
                <span className="w-1.5 h-1.5 rounded-full bg-crit inline-block" />
                <span>Flagged for operator review and confirmation</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
