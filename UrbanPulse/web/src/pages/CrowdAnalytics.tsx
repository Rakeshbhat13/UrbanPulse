import {
  AreaChart, Area, LineChart, Line, BarChart, Bar,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from 'recharts';
import { BarChart3, TrendingUp, Wind, Users, Compass, Eye } from 'lucide-react';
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

export default function CrowdAnalytics() {
  const data = DEMO_TELEMETRY;
  const s = DEMO_SUMMARY;

  const avgFlow = (data.reduce((a, r) => a + r.flow_consistency, 0) / data.length).toFixed(2);
  const avgDirVar = (data.reduce((a, r) => a + r.direction_variation, 0) / data.length).toFixed(2);

  return (
    <div className="animate-fade-up space-y-6">
      {/* Top Banner Notice */}
      <div className="card-flat flex items-center justify-between py-3 border-accent/20">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-accent" />
          <span className="text-xs font-semibold uppercase tracking-wider text-txt">
            10-DIMENSIONAL KINEMATIC FEATURE ENGINE
          </span>
        </div>
        <span className="text-xs text-txt-muted">Circular Statistics · Mean Direction Vectors · Velocity Percentiles</span>
      </div>

      {/* Summary KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard icon={<Users className="w-4 h-4" />} label="Peak Crowd Volume" value={`${s.max_crowd} persons`} sub={`Average: ${s.avg_crowd} persons`} />
        <StatCard icon={<TrendingUp className="w-4 h-4" />} label="Mean Walking Speed" value={`${s.avg_speed} px/s`} sub="50th Percentile Median" accent="secondary" />
        <StatCard icon={<BarChart3 className="w-4 h-4" />} label="Peak Individual Speed" value={`${s.max_speed} px/s`} sub="Sprint / Panic Run Velocity" accent="warn" />
        <StatCard icon={<Compass className="w-4 h-4" />} label="Directional Coherence" value={avgFlow} sub={`Direction Var: ${avgDirVar}`} accent="default" />
      </div>

      {/* Crowd count over time */}
      <div className="card-flat">
        <Section title="Crowd Volume & Density Progression Over Time">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data}>
                <defs>
                  <linearGradient id="cc" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#35D6C0" stopOpacity={0.25} />
                    <stop offset="100%" stopColor="#35D6C0" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip contentStyle={TT_STYLE} />
                <Area type="monotone" dataKey="person_count" stroke="#35D6C0" fill="url(#cc)" strokeWidth={2} name="Pedestrian Count" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Section>
      </div>

      {/* Speed & Direction analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="card-flat">
          <Section title="Movement Velocity Dynamics (px/s)">
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TT_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="avg_speed" stroke="#35D6C0" strokeWidth={2} dot={false} name="Mean Speed" />
                  <Line type="monotone" dataKey="median_speed" stroke="#648CFF" strokeWidth={2} dot={false} name="Median Speed" />
                  <Line type="monotone" dataKey="max_speed" stroke="#F5B942" strokeWidth={1.5} strokeDasharray="4 3" dot={false} name="Peak Speed" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>

        <div className="card-flat">
          <Section title="Movement Direction & Flow Consistency">
            <div className="h-60">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.filter((_, i) => i % 3 === 0)}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TT_STYLE} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="flow_consistency" fill="#35D6C0" opacity={0.8} name="Flow Consistency (R)" radius={[3, 3, 0, 0]} />
                  <Bar dataKey="direction_variation" fill="#648CFF" opacity={0.8} name="Direction Variation (1 - R)" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Section>
        </div>
      </div>
    </div>
  );
}
