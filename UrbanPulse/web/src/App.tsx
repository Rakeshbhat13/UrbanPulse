import { useState, useRef, useEffect, useCallback } from 'react';
import {
  Upload, Play, Pause, MonitorPlay, Users, Activity, ShieldAlert,
  Download, FileText, Sliders, CheckCircle, RotateCcw, Video, Film, X
} from 'lucide-react';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine,
  ResponsiveContainer,
} from 'recharts';
import * as api from './api/client';
import { DEMO_TELEMETRY, DEMO_EVENTS, DEMO_SUMMARY } from './api/demoData';

const TT_STYLE = {
  background: '#151C24',
  border: '1px solid rgba(255,255,255,0.08)',
  borderRadius: 8,
  fontSize: 12,
  color: '#E8EDF2',
};

export default function App() {
  // Video & Playback State
  const [videoUrl, setVideoUrl] = useState('/outputs/sample_crowd_panic_analyzed.mp4');
  const [videoId, setVideoId] = useState('sample_feed');
  const [isPlaying, setIsPlaying] = useState(false);
  const [frameIdx, setFrameIdx] = useState(0);
  const [totalFrames, setTotalFrames] = useState(103);
  const [telemetry, setTelemetry] = useState<any[]>(DEMO_TELEMETRY);
  const [events, setEvents] = useState<any[]>(DEMO_EVENTS);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [settingsOpen, setSettingsOpen] = useState(false);

  // Settings
  const [threshold, setThreshold] = useState(0.9354);
  const [frameSkip, setFrameSkip] = useState(2);

  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // Active frame row
  const activeRow = telemetry[Math.min(frameIdx, telemetry.length - 1)] || {
    person_count: 14,
    avg_speed: 48.2,
    anomaly_probability: 0.0,
    alert_status: 'NORMAL',
    timestamp_sec: 0,
  };

  const isAlert = activeRow.alert_status === 'ABNORMAL_MOVEMENT' || activeRow.anomaly_probability >= threshold;

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (isPlaying) {
      videoRef.current.pause();
      setIsPlaying(false);
    } else {
      videoRef.current.play();
      setIsPlaying(true);
    }
  };

  const handleFileUpload = useCallback(async (file: File) => {
    setIsUploading(true);
    setUploadProgress(0.1);
    try {
      const res = await api.uploadVideo(file, { threshold, frameSkip });
      setVideoId(res.video_id);

      const poll = async () => {
        try {
          const st = await api.pollStatus(res.video_id);
          setUploadProgress(st.progress);
          if (st.status === 'complete') {
            const result: any = await api.getResult(res.video_id);
            setVideoUrl(api.videoStreamUrl(res.video_id));
            if (result.telemetry && result.telemetry.length > 0) {
              setTelemetry(result.telemetry);
              setTotalFrames(result.telemetry.length);
            }
            if (result.events) setEvents(result.events);
            setIsUploading(false);
          } else if (st.status === 'error') {
            setIsUploading(false);
            alert('Video analysis failed. Please try again.');
          } else {
            setTimeout(poll, 800);
          }
        } catch {
          setTimeout(poll, 1500);
        }
      };
      poll();
    } catch (err) {
      setIsUploading(false);
      alert('Upload failed. Please check network connection.');
    }
  }, [threshold, frameSkip]);

  const downloadCSV = (data: any[], filename: string) => {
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
  };

  return (
    <div className="min-h-screen bg-bg text-txt flex flex-col font-sans selection:bg-accent/20">
      {/* ── TOP COMMAND HEADER ─────────────────────────────────────────────────── */}
      <header className="h-16 px-6 border-b border-white/[0.06] bg-bg-card/70 backdrop-blur-md flex items-center justify-between sticky top-0 z-30">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-accent/10 border border-accent/20 flex items-center justify-center">
            <MonitorPlay className="w-5 h-5 text-accent" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-txt">URBANPULSE</h1>
            <p className="text-[11px] text-txt-muted">AI Crowd Safety Monitoring Platform</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {/* Status Badge */}
          <div className={`px-3 py-1 rounded-full text-xs font-medium flex items-center gap-2 border ${
            isAlert ? 'bg-crit/10 text-crit border-crit/30 shadow-glow-crit' : 'bg-accent/10 text-accent border-accent/20'
          }`}>
            <span className={`w-2 h-2 rounded-full ${isAlert ? 'bg-crit animate-pulse' : 'bg-accent'}`} />
            <span>{isAlert ? '⚠ ABNORMAL MOVEMENT DETECTED' : '● ALL SYSTEMS NORMAL'}</span>
          </div>

          {/* Upload Button */}
          <button
            onClick={() => fileRef.current?.click()}
            disabled={isUploading}
            className="btn-primary text-xs"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>{isUploading ? `Analyzing (${Math.round(uploadProgress * 100)}%)...` : 'Upload CCTV Video'}</span>
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.[0]) handleFileUpload(e.target.files[0]);
            }}
          />

          {/* Settings Toggle */}
          <button
            onClick={() => setSettingsOpen(true)}
            className="p-2 rounded-lg bg-white/[0.04] hover:bg-white/[0.08] text-txt-muted hover:text-txt transition-colors"
            title="Settings"
          >
            <Sliders className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* ── MAIN DASHBOARD VIEW ────────────────────────────────────────────────── */}
      <main className="flex-1 p-6 max-w-7xl mx-auto w-full space-y-6">
        
        {/* SECTION 1: CCTV Surveillance Viewport (Visual Hero) */}
        <div className={`card-flat overflow-hidden p-0 border transition-all ${
          isAlert ? 'border-crit/40 shadow-glow-crit' : 'border-white/[0.08]'
        }`}>
          {/* Viewport Top Bar */}
          <div className="px-4 py-2.5 bg-bg-card/90 border-b border-white/[0.06] flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <span className="w-2 h-2 rounded-full bg-crit animate-pulse inline-block" />
              <span className="text-xs font-semibold text-txt uppercase tracking-wider">CCTV Surveillance Feed</span>
              <span className="text-xs text-txt-dim">|</span>
              <span className="text-xs text-accent font-mono">YOLO11n + ByteTrack Active</span>
            </div>

            <div className="text-xs text-txt-muted font-mono">
              Frame #{frameIdx} / {totalFrames} ({(frameIdx / 30).toFixed(2)}s)
            </div>
          </div>

          {/* Video Player */}
          <div className="relative bg-black aspect-video flex items-center justify-center overflow-hidden">
            <video
              ref={videoRef}
              src={videoUrl}
              playsInline
              className="w-full h-full object-contain cursor-pointer"
              onClick={togglePlay}
              onPlay={() => setIsPlaying(true)}
              onPause={() => setIsPlaying(false)}
              onTimeUpdate={() => {
                if (videoRef.current && totalFrames > 0) {
                  const dur = videoRef.current.duration || 1;
                  const cur = videoRef.current.currentTime || 0;
                  setFrameIdx(Math.floor((cur / dur) * totalFrames));
                }
              }}
            />

            {/* Play/Pause Center Overlay icon on hover */}
            {!isPlaying && (
              <button
                onClick={togglePlay}
                className="absolute inset-0 m-auto w-16 h-16 rounded-full bg-black/60 border border-white/20 text-accent flex items-center justify-center hover:scale-105 transition-transform"
              >
                <Play className="w-8 h-8 ml-1" />
              </button>
            )}
          </div>

          {/* Video Scrubbing Bar & Controls */}
          <div className="p-3 bg-bg-card/90 border-t border-white/[0.06] flex items-center gap-4">
            <button
              onClick={togglePlay}
              className="w-8 h-8 rounded-lg bg-accent/10 hover:bg-accent/20 text-accent flex items-center justify-center transition-colors shrink-0"
            >
              {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            </button>

            <div className="flex-1 flex items-center">
              <input
                type="range"
                min={0}
                max={Math.max(totalFrames - 1, 1)}
                value={frameIdx}
                onChange={(e) => {
                  const f = Number(e.target.value);
                  setFrameIdx(f);
                  if (videoRef.current && totalFrames > 0) {
                    videoRef.current.currentTime = (f / totalFrames) * (videoRef.current.duration || 1);
                  }
                }}
                className="w-full accent-accent h-1.5 bg-white/10 rounded-lg cursor-pointer"
              />
            </div>

            <a
              href={videoUrl}
              download="urbanpulse_annotated.mp4"
              className="btn-primary text-xs shrink-0 py-1.5"
            >
              <Film className="w-3.5 h-3.5" />
              <span>Download Video</span>
            </a>
          </div>
        </div>

        {/* SECTION 2: 4 Essential Live Telemetry KPI Cards */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="card">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs text-txt-muted">Pedestrians Detected</span>
              <Users className="w-4 h-4 text-accent" />
            </div>
            <div className="stat-value text-accent">{activeRow.person_count ?? 0} <span className="text-xs font-normal text-txt-muted">people</span></div>
            <div className="text-[11px] text-txt-dim mt-1">YOLO11n Real-Time Detections</div>
          </div>

          <div className="card">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs text-txt-muted">Crowd Velocity</span>
              <Activity className="w-4 h-4 text-secondary" />
            </div>
            <div className="stat-value text-secondary">
              {Number(activeRow.avg_speed ?? 0).toFixed(1)} <span className="text-xs font-normal text-txt-muted">px/s</span>
            </div>
            <div className="text-[11px] text-txt-dim mt-1">Median Movement Speed</div>
          </div>

          <div className="card">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs text-txt-muted">Anomaly Probability</span>
              <ShieldAlert className="w-4 h-4 text-crit" />
            </div>
            <div className={`stat-value font-mono ${isAlert ? 'text-crit' : 'text-txt'}`}>
              {Number(activeRow.anomaly_probability ?? 0).toFixed(3)}
            </div>
            <div className="text-[11px] text-txt-dim mt-1">LSTM Sequence Classifier Score</div>
          </div>

          <div className="card">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs text-txt-muted">Movement State</span>
              <CheckCircle className={`w-4 h-4 ${isAlert ? 'text-crit' : 'text-accent'}`} />
            </div>
            <div className={`text-lg font-bold mt-1 ${isAlert ? 'text-crit' : 'text-accent'}`}>
              {isAlert ? 'POTENTIALLY ABNORMAL' : 'NORMAL'}
            </div>
            <div className="text-[11px] text-txt-dim mt-1">{isAlert ? 'Unusual acceleration / panic' : 'Routine pedestrian traffic'}</div>
          </div>
        </div>

        {/* SECTION 3: 2 Core Side-by-Side Analytics Charts */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {/* Chart 1: Crowd Count */}
          <div className="card-flat">
            <h3 className="section-title">Crowd Volume Over Time</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={telemetry}>
                  <defs>
                    <linearGradient id="cGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#35D6C0" stopOpacity={0.25} />
                      <stop offset="100%" stopColor="#35D6C0" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TT_STYLE} />
                  <Area type="monotone" dataKey="person_count" stroke="#35D6C0" fill="url(#cGrad)" strokeWidth={2} name="People" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Chart 2: LSTM Anomaly Probability with Threshold */}
          <div className="card-flat">
            <h3 className="section-title">LSTM Anomaly Probability Curve</h3>
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={telemetry}>
                  <defs>
                    <linearGradient id="aGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#F05B67" stopOpacity={0.3} />
                      <stop offset="100%" stopColor="#F05B67" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="timestamp_sec" tickFormatter={(v: number) => `${v.toFixed(1)}s`} tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1.05]} tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={TT_STYLE} formatter={(v: number) => [v.toFixed(4), 'Score']} />
                  <ReferenceLine
                    y={threshold}
                    stroke="#F5B942"
                    strokeDasharray="4 4"
                    strokeWidth={1.5}
                    label={{ value: `Threshold (${threshold})`, position: 'insideTopLeft', fill: '#F5B942', fontSize: 10 }}
                  />
                  <Area type="monotone" dataKey="anomaly_probability" stroke="#F05B67" fill="url(#aGrad)" strokeWidth={2} name="Score" />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* SECTION 4: Incident Event Log & Export Actions */}
        <div className="card-flat">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="section-title mb-0">Detected Anomaly Events & Export</h3>
              <p className="text-xs text-txt-muted mt-0.5">Chronological record of debounced abnormal crowd movement</p>
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => downloadCSV(telemetry, 'urbanpulse_telemetry.csv')}
                className="btn-secondary text-xs"
              >
                <FileText className="w-3.5 h-3.5" />
                <span>Export Telemetry CSV</span>
              </button>
              <button
                onClick={() => downloadCSV(events, 'urbanpulse_events.csv')}
                className="btn-primary text-xs"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export Events CSV</span>
              </button>
            </div>
          </div>

          {events.length === 0 ? (
            <p className="text-xs text-txt-muted py-6 text-center">No persistent abnormal crowd movement events detected.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-white/[0.06] text-txt-muted">
                    <th className="text-left py-2 px-3 font-semibold">INCIDENT #</th>
                    <th className="text-left py-2 px-3 font-semibold">TIME WINDOW</th>
                    <th className="text-left py-2 px-3 font-semibold">DURATION</th>
                    <th className="text-left py-2 px-3 font-semibold">PEAK PROBABILITY</th>
                    <th className="text-left py-2 px-3 font-semibold">CLASSIFICATION</th>
                    <th className="text-left py-2 px-3 font-semibold">STATUS</th>
                  </tr>
                </thead>
                <tbody>
                  {events.map((ev, i) => (
                    <tr key={i} className="border-b border-white/[0.03] hover:bg-white/[0.02]">
                      <td className="py-2.5 px-3 font-semibold text-txt">INC-{String(i + 1).padStart(3, '0')}</td>
                      <td className="py-2.5 px-3 text-txt">{ev.start_time} – {ev.end_time}</td>
                      <td className="py-2.5 px-3 text-txt-muted">{Number(ev.duration_sec ?? 0).toFixed(1)}s</td>
                      <td className="py-2.5 px-3 font-mono font-semibold text-crit">{Number(ev.peak_score ?? 0).toFixed(3)}</td>
                      <td className="py-2.5 px-3 text-txt">{ev.event_type}</td>
                      <td className="py-2.5 px-3">
                        <span className="px-2 py-0.5 rounded-full bg-crit/10 text-crit text-[10px] font-medium">
                          Pending Review
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

      </main>

      {/* ── SETTINGS MODAL (CLEAN & NON-INTRUSIVE) ────────────────────────────── */}
      {settingsOpen && (
        <div className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-bg-card border border-white/10 rounded-xl max-w-md w-full p-5 space-y-4 animate-fade-up">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-accent" />
                <h3 className="text-sm font-semibold text-txt">Pipeline Settings</h3>
              </div>
              <button
                onClick={() => setSettingsOpen(false)}
                className="p-1 rounded-lg hover:bg-white/10 text-txt-muted hover:text-txt"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-4 text-xs">
              <div>
                <div className="flex justify-between mb-1.5">
                  <label className="text-txt-muted">Anomaly Threshold</label>
                  <span className="font-mono text-accent">{threshold.toFixed(4)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.99}
                  step={0.01}
                  value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))}
                  className="w-full accent-accent h-1.5 bg-white/10 rounded cursor-pointer"
                />
                <span className="text-[10px] text-txt-dim">Default tuned threshold: 0.9354</span>
              </div>

              <div>
                <label className="text-txt-muted block mb-1.5">Frame Skipping (Speed vs Quality)</label>
                <select
                  value={frameSkip}
                  onChange={(e) => setFrameSkip(parseInt(e.target.value))}
                  className="w-full px-3 py-2 rounded bg-white/[0.04] border border-white/[0.08] text-txt focus:outline-none focus:border-accent/30"
                >
                  <option value={1}>1 — Process every frame (Detailed)</option>
                  <option value={2}>2 — Process every 2nd frame (Optimal)</option>
                  <option value={3}>3 — Process every 3rd frame (Fast)</option>
                </select>
              </div>

              <div className="p-3 rounded bg-white/[0.02] border border-white/[0.04] space-y-1">
                <p className="font-medium text-txt">Model Information</p>
                <p className="text-txt-dim">Architecture: YOLO11n · ByteTrack · LSTM(32)</p>
                <p className="text-txt-dim">Dataset: UMN Unusual Crowd Activity (97.24% Test Acc)</p>
              </div>
            </div>

            <button
              onClick={() => setSettingsOpen(false)}
              className="btn-primary w-full justify-center py-2 text-xs"
            >
              Done
            </button>
          </div>
        </div>
      )}

      {/* ── FOOTER ───────────────────────────────────────────────────────────── */}
      <footer className="h-10 px-6 border-t border-white/[0.04] bg-bg-card/40 flex items-center justify-between text-[11px] text-txt-dim">
        <span>UrbanPulse AI Command Centre · Version 2.0</span>
        <span>YOLO11n + ByteTrack + LSTM Sequence Model</span>
      </footer>
    </div>
  );
}
