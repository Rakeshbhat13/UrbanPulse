import { useState } from 'react';
import { ShieldAlert, Video, Clock, Filter, Play, CheckCircle2, AlertTriangle } from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { Section, EmptyState } from '../components/Shared';
import { DEMO_HISTORY, DEMO_EVENTS } from '../api/demoData';

export default function IncidentHistory() {
  const [filter, setFilter] = useState<'all' | 'alert' | 'normal'>('all');

  const history = DEMO_HISTORY.filter((h) => {
    if (filter === 'alert') return h.has_anomaly;
    if (filter === 'normal') return !h.has_anomaly;
    return true;
  });

  return (
    <div className="animate-fade-up space-y-6">
      {/* Top filter bar */}
      <div className="card-flat flex flex-wrap items-center justify-between gap-4 py-3">
        <div className="flex items-center gap-2">
          <Clock className="w-4 h-4 text-accent" />
          <span className="text-xs font-semibold uppercase tracking-wider text-txt">
            AUDIT LOG & INCIDENT ARCHIVE
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span className="text-xs text-txt-muted mr-1">Filter:</span>
          <button
            onClick={() => setFilter('all')}
            className={`px-3 py-1 rounded-lg text-xs font-medium transition-colors ${filter === 'all' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'}`}
          >
            All Logs ({DEMO_HISTORY.length})
          </button>
          <button
            onClick={() => setFilter('alert')}
            className={`px-3 py-1 rounded-lg text-xs font-medium transition-colors ${filter === 'alert' ? 'bg-crit/10 text-crit border border-crit/20' : 'text-txt-muted hover:text-txt'}`}
          >
            Anomalies ({DEMO_HISTORY.filter((h) => h.has_anomaly).length})
          </button>
          <button
            onClick={() => setFilter('normal')}
            className={`px-3 py-1 rounded-lg text-xs font-medium transition-colors ${filter === 'normal' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'}`}
          >
            Routine ({DEMO_HISTORY.filter((h) => !h.has_anomaly).length})
          </button>
        </div>
      </div>

      {/* Incident List */}
      <div className="card-flat">
        <Section title="Surveillance Event Logs">
          {history.length === 0 ? (
            <EmptyState
              icon={<ShieldAlert className="w-6 h-6" />}
              title="No Logs Matching Filter"
              desc="No surveillance video sessions match your active filter."
            />
          ) : (
            <div className="space-y-3">
              {history.map((h) => (
                <div
                  key={h.video_id}
                  className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-4 rounded-lg bg-white/[0.02] border border-white/[0.04] hover:border-white/[0.08] transition-all"
                >
                  {/* Left: Icon & Details */}
                  <div className="flex items-center gap-3 min-w-0">
                    <div
                      className={`w-10 h-10 rounded-lg flex items-center justify-center shrink-0 ${h.has_anomaly ? 'bg-crit/10 text-crit' : 'bg-accent/10 text-accent'}`}
                    >
                      {h.has_anomaly ? <ShieldAlert className="w-5 h-5" /> : <Video className="w-5 h-5" />}
                    </div>

                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-txt truncate">{h.video_name}</span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-white/[0.04] text-txt-muted font-mono">
                          ID: {h.video_id}
                        </span>
                      </div>
                      <div className="flex flex-wrap items-center gap-3 mt-1 text-xs text-txt-muted">
                        <span className="flex items-center gap-1">
                          <Clock className="w-3 h-3 text-txt-dim" /> {h.timestamp}
                        </span>
                        <span>Duration: {h.duration_sec.toFixed(1)}s</span>
                        <span>Peak Crowd: {h.max_people} people</span>
                      </div>
                    </div>
                  </div>

                  {/* Right: Severity & Review Status */}
                  <div className="flex items-center gap-3 shrink-0 self-end sm:self-center">
                    <div className="text-right hidden md:block">
                      <div className="text-xs font-semibold text-txt">
                        {h.has_anomaly ? `${h.events_count} Confirmed Incident(s)` : 'No Incidents'}
                      </div>
                      <div className="text-[10px] text-txt-muted">
                        {h.has_anomaly ? 'Severity: Elevated Dispersal' : 'Severity: Nominal'}
                      </div>
                    </div>

                    <StatusBadge
                      status={h.has_anomaly ? 'critical' : 'normal'}
                      label={h.has_anomaly ? 'Pending Review' : 'Verified Normal'}
                    />

                    <a
                      href="/outputs/sample_crowd_panic_analyzed.mp4"
                      target="_blank"
                      rel="noreferrer"
                      className="p-2 rounded-lg bg-white/[0.04] hover:bg-accent/10 hover:text-accent transition-colors text-txt-muted"
                      title="Inspect Clip"
                    >
                      <Play className="w-4 h-4" />
                    </a>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Section>
      </div>
    </div>
  );
}
