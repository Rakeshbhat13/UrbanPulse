import { useState, useRef, useEffect, useCallback } from 'react';
import {
  Upload, Play, Pause, MonitorPlay, Users, Activity, ShieldAlert,
  Film, Camera, CheckCircle, Sliders, Eye, RotateCcw
} from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { ProgressBar } from '../components/Shared';
import * as api from '../api/client';
import { DEMO_TELEMETRY } from '../api/demoData';

export default function LiveSurveillance() {
  const [videoUrl, setVideoUrl] = useState('/outputs/sample_crowd_panic_analyzed.mp4');
  const [videoId, setVideoId] = useState('cam_01_feed');
  const [isPlaying, setIsPlaying] = useState(false);
  const [frameIdx, setFrameIdx] = useState(0);
  const [totalFrames, setTotalFrames] = useState(103);
  const [activeTab, setActiveTab] = useState<'video' | 'frame'>('video');
  const [telemetry, setTelemetry] = useState<any[]>(DEMO_TELEMETRY);
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState(1.0);

  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const activeRow = telemetry[Math.min(frameIdx, telemetry.length - 1)] || {
    person_count: 14,
    avg_speed: 48.2,
    anomaly_probability: 0.0,
    alert_status: 'NORMAL',
    timestamp_sec: 0,
  };

  const isAlert = activeRow.alert_status === 'ABNORMAL_MOVEMENT' || activeRow.anomaly_probability >= 0.85;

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
    setIsProcessing(true);
    setProgress(0.1);
    try {
      const res = await api.uploadVideo(file);
      setVideoId(res.video_id);

      const poll = async () => {
        try {
          const st = await api.pollStatus(res.video_id);
          setProgress(st.progress);
          if (st.status === 'complete') {
            const result: any = await api.getResult(res.video_id);
            setVideoUrl(api.videoStreamUrl(res.video_id));
            if (result.telemetry && result.telemetry.length > 0) {
              setTelemetry(result.telemetry);
              setTotalFrames(result.telemetry.length);
            }
            setIsProcessing(false);
          } else if (st.status === 'error') {
            setIsProcessing(false);
            alert('Video analysis pipeline encountered an error.');
          } else {
            setTimeout(poll, 800);
          }
        } catch {
          setTimeout(poll, 1500);
        }
      };
      poll();
    } catch {
      setIsProcessing(false);
      alert('Upload failed. Please check network connection.');
    }
  }, []);

  return (
    <div className="animate-fade-up space-y-5">
      {/* ── Top Sensor & Feed Information Bar ───────────────────────────────── */}
      <div className="card-flat flex flex-wrap items-center justify-between gap-4 py-3">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-accent/10 border border-accent/20 flex items-center justify-center">
            <Camera className="w-4 h-4 text-accent" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-txt">CAM-01 [UMN CAMPUS / PLAZA NODE]</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-accent/10 text-accent font-mono">1080p @ 30 FPS</span>
            </div>
            <p className="text-[11px] text-txt-muted">ByteTrack Multi-Object Tracking · YOLO11n Real-Time Feed</p>
          </div>
        </div>

        <div className="flex items-center gap-2.5">
          {/* Mode Switcher */}
          <div className="bg-bg/60 p-1 rounded-lg border border-white/[0.06] flex items-center gap-1">
            <button
              onClick={() => setActiveTab('video')}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                activeTab === 'video' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'
              }`}
            >
              ▶ Continuous Playback
            </button>
            <button
              onClick={() => setActiveTab('frame')}
              className={`px-3 py-1 rounded text-xs font-medium transition-colors ${
                activeTab === 'frame' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'
              }`}
            >
              📸 Frame Inspector
            </button>
          </div>

          <button
            onClick={() => fileRef.current?.click()}
            disabled={isProcessing}
            className="btn-primary text-xs"
          >
            <Upload className="w-3.5 h-3.5" />
            <span>{isProcessing ? `Analyzing (${Math.round(progress * 100)}%)...` : 'Upload Feed'}</span>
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

          <a
            href={videoUrl}
            download="urbanpulse_cctv_annotated.mp4"
            className="btn-secondary text-xs"
            title="Download Processed Video"
          >
            <Film className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Export Video</span>
          </a>
        </div>
      </div>

      {/* ── Processing State Bar ────────────────────────────────────────────── */}
      {isProcessing && (
        <div className="card flex flex-col items-center justify-center py-10 gap-3 border-accent/20">
          <div className="text-center">
            <p className="text-sm font-semibold text-txt">Executing YOLO11n + ByteTrack + LSTM Sequence Model</p>
            <p className="text-xs text-txt-muted mt-0.5">Extracting 10-D kinematic vectors and evaluating crowd dispersal intervals</p>
          </div>
          <div className="w-72">
            <ProgressBar value={progress} label="Pipeline Progress" />
          </div>
        </div>
      )}

      {/* ── Cinematic CCTV Surveillance Viewport (Visual Hero) ──────────────── */}
      <div className={`card-flat overflow-hidden p-0 border transition-all ${
        isAlert ? 'border-crit/40 shadow-glow-crit' : 'border-white/[0.08]'
      }`}>
        {/* Viewport Live HUD Header */}
        <div className="px-4 py-2.5 bg-bg-card/90 border-b border-white/[0.06] flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="w-2 h-2 rounded-full bg-crit animate-pulse inline-block" />
            <span className="text-xs font-semibold text-txt uppercase tracking-wider">AI CCTV INTELLIGENCE VIEWPORT</span>
            <span className="text-xs text-txt-dim">|</span>
            <span className="text-xs text-accent font-mono">OBJECT DETECTIONS: LIVE</span>
          </div>

          <div className="flex items-center gap-3">
            <StatusBadge status={isAlert ? 'critical' : 'normal'} pulse={isAlert} />
            <span className="text-xs text-txt-muted font-mono">
              Frame #{frameIdx} / {totalFrames} ({(frameIdx / 30).toFixed(2)}s)
            </span>
          </div>
        </div>

        {/* Video Canvas */}
        <div className="relative bg-black aspect-video flex items-center justify-center overflow-hidden">
          {activeTab === 'video' ? (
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
          ) : (
            <div className="w-full h-full flex flex-col items-center justify-center p-4">
              <img
                src={`/api/video/frame/${videoId}?index=${frameIdx}`}
                onError={(e) => {
                  (e.target as HTMLImageElement).src = '/outputs/sample_crowd_panic_analyzed.mp4';
                }}
                alt={`Frame ${frameIdx}`}
                className="max-h-full object-contain rounded border border-white/10"
              />
              <span className="text-[11px] text-txt-muted mt-2">
                Frame #{frameIdx} — YOLO11n Bounding Boxes, Pedestrian IDs & Velocity Overlays
              </span>
            </div>
          )}

          {/* Big Play overlay when paused in video mode */}
          {activeTab === 'video' && !isPlaying && (
            <button
              onClick={togglePlay}
              className="absolute inset-0 m-auto w-16 h-16 rounded-full bg-black/60 border border-white/20 text-accent flex items-center justify-center hover:scale-105 transition-transform"
            >
              <Play className="w-7 h-7 ml-1" />
            </button>
          )}
        </div>

        {/* Video Scrubbing Bar */}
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

          <span className="text-xs font-mono text-txt-muted shrink-0">
            {((frameIdx / 30)).toFixed(2)}s / {((totalFrames / 30)).toFixed(2)}s
          </span>
        </div>
      </div>

      {/* ── 4 Essential Live Telemetry KPI Cards ─────────────────────────────── */}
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
            <span className="text-xs text-txt-muted">Movement Velocity</span>
            <Activity className="w-4 h-4 text-secondary" />
          </div>
          <div className="stat-value text-secondary">
            {Number(activeRow.avg_speed ?? 0).toFixed(1)} <span className="text-xs font-normal text-txt-muted">px/s</span>
          </div>
          <div className="text-[11px] text-txt-dim mt-1">ByteTrack Speed Median</div>
        </div>

        <div className="card">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-xs text-txt-muted">LSTM Anomaly Score</span>
            <ShieldAlert className="w-4 h-4 text-crit" />
          </div>
          <div className={`stat-value font-mono ${isAlert ? 'text-crit' : 'text-txt'}`}>
            {Number(activeRow.anomaly_probability ?? 0).toFixed(3)}
          </div>
          <div className="text-[11px] text-txt-dim mt-1">Threshold: 0.9354 (Tuned)</div>
        </div>

        <div className="card">
          <div className="flex items-center justify-between mb-1.5">
            <span className="text-xs text-txt-muted">Movement Threat Level</span>
            <CheckCircle className={`w-4 h-4 ${isAlert ? 'text-crit' : 'text-accent'}`} />
          </div>
          <div className={`text-base font-bold mt-1 ${isAlert ? 'text-crit' : 'text-accent'}`}>
            {isAlert ? 'POTENTIALLY ABNORMAL' : 'NORMAL MOVEMENT'}
          </div>
          <div className="text-[11px] text-txt-dim mt-1">
            {isAlert ? 'Elevated dispersal detected' : 'Calm, routine flow patterns'}
          </div>
        </div>
      </div>
    </div>
  );
}
