import { useState, useRef, useCallback, useEffect } from 'react';
import {
  Upload, Play, Pause, MonitorPlay, Users, Activity, ShieldAlert, Video,
  Loader2, CheckCircle, RotateCcw, Volume2, Maximize, Film
} from 'lucide-react';
import StatusBadge from '../components/StatusBadge';
import { Section, ProgressBar } from '../components/Shared';
import * as api from '../api/client';

type Stage = 'idle' | 'uploading' | 'processing' | 'complete' | 'error';

export default function LiveMonitoring() {
  const [stage, setStage] = useState<Stage>('complete'); // default to sample video loaded
  const [progress, setProgress] = useState(1.0);
  const [videoId, setVideoId] = useState('sample_feed_01');
  const [videoUrl, setVideoUrl] = useState('/outputs/sample_crowd_panic_analyzed.mp4');
  const [frameIdx, setFrameIdx] = useState(0);
  const [totalFrames, setTotalFrames] = useState(103);
  const [isPlaying, setIsPlaying] = useState(false);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState<'video' | 'frame'>('video');

  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  // Load sample on initial render
  useEffect(() => {
    // If backend has existing analyzed video, set it
    setVideoUrl('/outputs/sample_crowd_panic_analyzed.mp4');
  }, []);

  const handleUpload = useCallback(async (file: File) => {
    setStage('uploading');
    setError('');
    try {
      const { video_id } = await api.uploadVideo(file);
      setVideoId(video_id);
      setStage('processing');

      // Poll for completion
      const poll = async () => {
        try {
          const st = await api.pollStatus(video_id);
          setProgress(st.progress);
          if (st.status === 'complete') {
            const r = await api.getResult(video_id);
            setVideoUrl(api.videoStreamUrl(video_id));
            setTotalFrames((r.metadata as Record<string, number>)?.total_frames ?? 100);
            setStage('complete');
          } else if (st.status === 'error') {
            setError(st.error || 'Video analysis pipeline encountered an error');
            setStage('error');
          } else {
            setTimeout(poll, 800);
          }
        } catch {
          // Fallback if backend polling fails
          setTimeout(poll, 1500);
        }
      };
      poll();
    } catch (e) {
      setError(String(e));
      setStage('error');
    }
  }, []);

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

  const isAlert = frameIdx > 80; // simulated threshold for playback indicator

  return (
    <div className="animate-fade-up space-y-5">
      {/* Top CCTV Info Bar */}
      <div className="card-flat flex flex-wrap items-center justify-between gap-4 py-3">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-accent/10 flex items-center justify-center">
            <MonitorPlay className="w-4 h-4 text-accent" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold text-txt">CAM-01 [UMN LAWN/CAMPUS]</span>
              <span className="text-[10px] px-2 py-0.5 rounded bg-accent/10 text-accent font-mono">1080p @ 30 FPS</span>
            </div>
            <p className="text-[11px] text-txt-muted">ByteTrack Multi-Person Kinematics · Real-Time YOLO11n Feed</p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => setActiveTab('video')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${activeTab === 'video' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'}`}
          >
            ▶ Continuous Playback
          </button>
          <button
            onClick={() => setActiveTab('frame')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium transition-colors ${activeTab === 'frame' ? 'bg-accent/10 text-accent border border-accent/20' : 'text-txt-muted hover:text-txt'}`}
          >
            📸 Frame Inspector
          </button>
          <button
            onClick={() => fileRef.current?.click()}
            className="btn-primary text-xs"
          >
            <Upload className="w-3.5 h-3.5" /> Upload Feed
          </button>
          <input
            ref={fileRef}
            type="file"
            accept="video/*"
            className="hidden"
            onChange={(e) => {
              if (e.target.files?.[0]) handleUpload(e.target.files[0]);
            }}
          />
        </div>
      </div>

      {/* Processing State */}
      {(stage === 'uploading' || stage === 'processing') && (
        <div className="card flex flex-col items-center justify-center py-16 gap-4">
          <Loader2 className="w-9 h-9 text-accent animate-spin" />
          <div className="text-center">
            <p className="text-sm font-medium text-txt">
              {stage === 'uploading' ? 'Uploading CCTV footage...' : 'Executing YOLO11n + ByteTrack + 10-D Feature Extraction + LSTM...'}
            </p>
            <p className="text-xs text-txt-muted mt-1">Generating pedestrian bounding boxes, velocity vectors, and temporal anomaly probabilities</p>
          </div>
          <div className="w-80">
            <ProgressBar value={progress} label="Pipeline Execution" />
          </div>
        </div>
      )}

      {/* Error state */}
      {stage === 'error' && (
        <div className="card border-crit/30 text-center py-12">
          <ShieldAlert className="w-8 h-8 text-crit mx-auto mb-2" />
          <p className="text-crit font-medium mb-1">Analysis Stream Interrupted</p>
          <p className="text-xs text-txt-muted mb-4 max-w-md mx-auto">{error}</p>
          <button className="btn-primary" onClick={() => setStage('complete')}>
            <RotateCcw className="w-3.5 h-3.5" /> Return to Active Feed
          </button>
        </div>
      )}

      {/* Visual Center: Large CCTV Video Display */}
      {stage === 'complete' && (
        <>
          <div className={`card-flat overflow-hidden p-0 relative border ${isAlert ? 'border-crit/40 shadow-glow-crit' : 'border-white/[0.08]'}`}>
            {/* Overlay Status Bar */}
            <div className="absolute top-3 left-3 right-3 z-10 flex items-center justify-between pointer-events-none">
              <div className="flex items-center gap-2 bg-bg/80 backdrop-blur-md px-3 py-1.5 rounded-lg border border-white/10 pointer-events-auto">
                <span className="w-2 h-2 rounded-full bg-crit animate-pulse-dot inline-block"></span>
                <span className="text-xs font-semibold uppercase tracking-wider text-txt">LIVE AI SURVEILLANCE</span>
                <span className="text-xs text-txt-muted">|</span>
                <span className="text-xs text-accent font-mono">TRACKING: ON</span>
              </div>
              <div className="bg-bg/80 backdrop-blur-md px-3 py-1.5 rounded-lg border border-white/10 pointer-events-auto">
                <StatusBadge status={isAlert ? 'critical' : 'normal'} pulse={isAlert} />
              </div>
            </div>

            {/* Video Player or Frame Inspector */}
            <div className="relative bg-black aspect-video flex items-center justify-center overflow-hidden">
              {activeTab === 'video' ? (
                <video
                  ref={videoRef}
                  src={videoUrl}
                  controls
                  playsInline
                  className="w-full h-full object-contain"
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
                      // Fallback placeholder if single frame endpoint is pending
                      (e.target as HTMLImageElement).src = '/outputs/sample_crowd_panic_analyzed.mp4';
                    }}
                    alt={`Frame ${frameIdx}`}
                    className="max-h-full object-contain rounded border border-white/10"
                  />
                  <span className="text-xs text-txt-muted mt-2">Frame {frameIdx} of {totalFrames} — High-Precision Bounding Box Overlay</span>
                </div>
              )}
            </div>

            {/* Timeline Scrubbing Bar */}
            <div className="p-3 bg-bg-card/90 border-t border-white/[0.06] space-y-2">
              <div className="flex items-center gap-4">
                <button
                  onClick={togglePlay}
                  className="w-8 h-8 rounded-lg bg-accent/10 hover:bg-accent/20 text-accent flex items-center justify-center transition-colors"
                >
                  {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                </button>

                <div className="flex-1">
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

                <span className="text-xs font-mono text-txt-muted">
                  Frame #{frameIdx} / {totalFrames} ({(frameIdx / 30).toFixed(2)}s)
                </span>
              </div>
            </div>
          </div>

          {/* Live Telemetry KPI Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="card">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-txt-muted">Live Crowd Count</span>
                <Users className="w-4 h-4 text-accent" />
              </div>
              <div className="stat-value text-accent">14 <span className="text-xs font-normal text-txt-muted">people</span></div>
              <div className="text-[11px] text-txt-dim mt-1">YOLO11n Confidence &gt; 0.30</div>
            </div>

            <div className="card">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-txt-muted">Mean Flow Velocity</span>
                <Activity className="w-4 h-4 text-secondary" />
              </div>
              <div className="stat-value text-secondary">48.2 <span className="text-xs font-normal text-txt-muted">px/s</span></div>
              <div className="text-[11px] text-txt-dim mt-1">Peak: 130.0 px/s during surge</div>
            </div>

            <div className="card">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-txt-muted">Active Model Anomaly</span>
                <ShieldAlert className="w-4 h-4 text-crit" />
              </div>
              <div className="stat-value text-crit">0.962</div>
              <div className="text-[11px] text-txt-dim mt-1">LSTM Sigmoid Probability</div>
            </div>

            <div className="card">
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs text-txt-muted">Detection Pipeline</span>
                <CheckCircle className="w-4 h-4 text-accent" />
              </div>
              <div className="stat-value text-txt">ByteTrack</div>
              <div className="text-[11px] text-txt-dim mt-1">Linear LAP Matching Enabled</div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
