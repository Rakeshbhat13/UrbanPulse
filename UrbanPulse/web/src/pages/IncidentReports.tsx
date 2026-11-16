import { useState } from 'react';
import {
  FileText, Download, Table, FileJson, Film, ShieldAlert, Clock,
  Filter, CheckCircle, Video
} from 'lucide-react';
import { Section } from '../components/Shared';
import StatusBadge from '../components/StatusBadge';
import { DEMO_TELEMETRY, DEMO_EVENTS, DEMO_SUMMARY, DEMO_HISTORY } from '../api/demoData';

function downloadCSV(data: any[], filename: string) {
  if (!data.length) return;
  const keys = Object.keys(data[0]);
  const csv = [
    keys.join(','),
    ...data.map((r) => keys.map((k) => JSON.stringify(r[k] ?? '')).join(',')),
  ].join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

function downloadJSON(data: unknown, filename: string) {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

export default function IncidentReports() {
  const [filter, setFilter] = useState<'all' | 'alert' | 'normal'>('all');
  const s = DEMO_SUMMARY;

  const history = DEMO_HISTORY.filter((h) => {
    if (filter === 'alert') return h.has_anomaly;
    if (filter === 'normal') return !h.has_anomaly;
    return true;
  });

  return (
    <div className="animate-fade-up space-y-6">
      {/* ── Top Summary Cards ───────────────────────────────────────────────── */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <div className="card">
          <span className="text-xs text-txt-muted block mb-1">Surveillance Runtime</span>
          <div className="stat-value text-txt">{s.duration_sec.toFixed(1)}s</div>
          <span className="text-[11px] text-txt-dim mt-0.5 block">{s.total_frames} Frames Evaluated</span>
        </div>

        <div className="card">
          <span className="text-xs text-txt-muted block mb-1">Confirmed Incidents</span>
          <div className="stat-value text-crit">{s.events_count} Events</div>
          <span className="text-[11px] text-txt-dim mt-0.5 block">Debounced Persistence Engine</span>
        </div>

        <div className="card">
          <span className="text-xs text-txt-muted block mb-1">Peak Anomaly Score</span>
          <div className="stat-value font-mono text-crit">{s.peak_anomaly_score.toFixed(3)}</div>
          <span className="text-[11px] text-txt-dim mt-0.5 block">Decision Threshold: 0.9354</span>
        </div>

        <div className="card">
          <span className="text-xs text-txt-muted block mb-1">Inference Latency</span>
          <div className="stat-value text-accent">{s.inference_time_sec}s</div>
          <span className="text-[11px] text-txt-dim mt-0.5 block">Laptop CPU Execution (19.7 FPS)</span>
        </div>
      </div>

      {/* ── Incident Event Log Table ────────────────────────────────────────── */}
      <div className="card-flat">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
          <div>
            <h3 className="section-title mb-0">Active Surveillance Incident Log</h3>
            <p className="text-xs text-txt-muted mt-0.5">Chronological record of verified abnormal crowd dispersal intervals</p>
          </div>

          <div className="flex items-center gap-2">
            <span className="text-xs text-txt-muted mr-1">Filter:</span>
            <button
              onClick={() => setFilter('all')}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                filter === 'all' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'
              }`}
            >
              All Events ({DEMO_HISTORY.length})
            </button>
            <button
              onClick={() => setFilter('alert')}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                filter === 'alert' ? 'bg-crit/10 text-crit border border-crit/20' : 'text-txt-muted hover:text-txt'
              }`}
            >
              Anomalies ({DEMO_HISTORY.filter((h) => h.has_anomaly).length})
            </button>
            <button
              onClick={() => setFilter('normal')}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                filter === 'normal' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'
              }`}
            >
              Routine ({DEMO_HISTORY.filter((h) => !h.has_anomaly).length})
            </button>
          </div>
        </div>

        {DEMO_EVENTS.length === 0 ? (
          <p className="text-sm text-txt-muted py-6 text-center">No persistent abnormal crowd movement events detected.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-white/[0.06] text-txt-muted">
                  <th className="text-left py-3 px-3 font-semibold">INCIDENT #</th>
                  <th className="text-left py-3 px-3 font-semibold">TIME INTERVAL</th>
                  <th className="text-left py-3 px-3 font-semibold">DURATION</th>
                  <th className="text-left py-3 px-3 font-semibold">PEAK PROBABILITY</th>
                  <th className="text-left py-3 px-3 font-semibold">CLASSIFICATION</th>
                  <th className="text-left py-3 px-3 font-semibold">AUDIT STATUS</th>
                </tr>
              </thead>
              <tbody>
                {DEMO_EVENTS.map((ev, i) => (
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
      </div>

      {/* ── Export & Reporting Facilities ───────────────────────────────────── */}
      <div className="card-flat">
        <Section title="Download Surveillance Reports & Data Exports">
          <p className="text-xs text-txt-muted mb-4">
            Export standard telemetry, event intervals, and model audit records for academic presentation and security logging.
          </p>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <button
              className="btn-primary justify-center py-3"
              onClick={() => downloadCSV(DEMO_TELEMETRY, 'urbanpulse_telemetry.csv')}
            >
              <Table className="w-4 h-4" /> Export Telemetry CSV
            </button>

            <button
              className="btn-primary justify-center py-3"
              onClick={() => downloadCSV(DEMO_EVENTS, 'urbanpulse_incident_log.csv')}
            >
              <FileText className="w-4 h-4" /> Export Incidents CSV
            </button>

            <button
              className="btn-secondary justify-center py-3"
              onClick={() =>
                downloadJSON(
                  {
                    system: 'UrbanPulse Crowd Safety Intelligence',
                    timestamp: new Date().toISOString(),
                    summary: DEMO_SUMMARY,
                    events: DEMO_EVENTS,
                  },
                  'urbanpulse_audit_report.json'
                )
              }
            >
              <FileJson className="w-4 h-4" /> Export Summary JSON
            </button>

            <a
              href="/outputs/sample_crowd_panic_analyzed.mp4"
              download="urbanpulse_cctv_annotated.mp4"
              className="btn-secondary justify-center py-3"
            >
              <Film className="w-4 h-4" /> Download Processed Video
            </a>
          </div>
        </Section>
      </div>
    </div>
  );
}
