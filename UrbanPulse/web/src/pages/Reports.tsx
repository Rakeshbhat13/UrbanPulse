import { FileText, Download, Table, FileJson, Film, CheckCircle, Shield } from 'lucide-react';
import { Section } from '../components/Shared';
import { DEMO_TELEMETRY, DEMO_EVENTS, DEMO_SUMMARY } from '../api/demoData';

function downloadCSV(data: any[], filename: string) {
  if (!data.length) return;
  const keys = Object.keys(data[0]);
  const csv = [
    keys.join(','),
    ...data.map((r) => keys.map((k) => JSON.stringify((r as any)[k] ?? '')).join(',')),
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

export default function Reports() {
  const s = DEMO_SUMMARY;

  return (
    <div className="animate-fade-up space-y-6">
      {/* Top Notice */}
      <div className="card-flat flex items-center justify-between py-3 border-accent/20">
        <div className="flex items-center gap-2">
          <FileText className="w-4 h-4 text-accent" />
          <span className="text-xs font-semibold uppercase tracking-wider text-txt">
            SECURITY AUDIT & DATA EXPORT FACILITY
          </span>
        </div>
        <span className="text-xs text-txt-muted">RFC 4180 CSV Standard · Structured JSON Summaries</span>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="card-flat">
          <Section title="Crowd Analytics Summary">
            <div className="space-y-3 text-sm">
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Surveillance Clip Duration</span>
                <span className="font-semibold text-txt">{s.duration_sec.toFixed(1)}s ({s.total_frames} frames)</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Peak Crowd Count</span>
                <span className="font-semibold text-accent">{s.max_crowd} individuals</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Average Crowd Density</span>
                <span className="font-semibold text-txt">{s.avg_crowd} individuals / frame</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Average Movement Velocity</span>
                <span className="font-semibold text-secondary">{s.avg_speed} px/s</span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-txt-muted">Peak Sprint Velocity</span>
                <span className="font-semibold text-warn">{s.max_speed} px/s</span>
              </div>
            </div>
          </Section>
        </div>

        <div className="card-flat">
          <Section title="Incident & Evaluation Summary">
            <div className="space-y-3 text-sm">
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Model Architecture</span>
                <span className="font-semibold text-txt">LSTM(32) · Dropout(0.2) · Sigmoid</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Flagged Movement Anomalies</span>
                <span className="font-semibold text-crit">{s.events_count} Confirmed Incident(s)</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Peak Model Anomaly Score</span>
                <span className="font-mono font-semibold text-crit">{s.peak_anomaly_score.toFixed(3)}</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-white/[0.04]">
                <span className="text-txt-muted">Inference Latency (CPU)</span>
                <span className="font-semibold text-txt">{s.inference_time_sec}s</span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-txt-muted">Safety Disclaimer Status</span>
                <span className="font-semibold text-accent">Human-in-the-Loop Verified</span>
              </div>
            </div>
          </Section>
        </div>
      </div>

      {/* Export Action Buttons */}
      <div className="card-flat">
        <Section title="Download Surveillance Reports & Telemetry">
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
              <FileJson className="w-4 h-4" /> Export Audit JSON
            </button>

            <a
              href="/outputs/sample_crowd_panic_analyzed.mp4"
              download="urbanpulse_cctv_annotated.mp4"
              className="btn-secondary justify-center py-3"
            >
              <Film className="w-4 h-4" /> Download Annotated Video
            </a>
          </div>
        </Section>
      </div>
    </div>
  );
}
