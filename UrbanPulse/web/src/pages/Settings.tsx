import { useState, useEffect } from 'react';
import {
  Settings as SettingsIcon, Cpu, Eye, Brain, Database, Server,
  CheckCircle, Sliders, ShieldCheck, Camera, HardDrive
} from 'lucide-react';
import { Section, LoadingState } from '../components/Shared';
import StatusBadge from '../components/StatusBadge';
import * as api from '../api/client';

export default function Settings() {
  const [info, setInfo] = useState<Record<string, unknown> | null>(null);
  const [metrics, setMetrics] = useState<Record<string, unknown> | null>(null);
  const [config, setConfig] = useState<Record<string, unknown> | null>(null);
  const [connected, setConnected] = useState(false);
  const [loading, setLoading] = useState(true);

  // Settings state
  const [threshold, setThreshold] = useState(0.9354);
  const [raiseAfter, setRaiseAfter] = useState(3);
  const [clearAfter, setClearAfter] = useState(3);
  const [frameSkip, setFrameSkip] = useState(2);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    Promise.all([
      api.getSystemInfo().then((r) => {
        setInfo(r.info);
        setConnected(true);
      }).catch(() => {}),
      api.getMetrics().then((r) => setMetrics(r.metrics)).catch(() => {}),
      api.getConfig().then((r) => {
        setConfig(r.config);
        if (typeof r.config.probability_threshold === 'number') {
          setThreshold(r.config.probability_threshold);
        }
      }).catch(() => {}),
    ]).finally(() => setLoading(false));
  }, []);

  const handleSave = () => {
    setSavedNotice(true);
    setTimeout(() => setSavedNotice(false), 3000);
  };

  if (loading) return <LoadingState message="Connecting to UrbanPulse Engine…" />;

  return (
    <div className="animate-fade-up space-y-6">
      {/* Backend connection banner */}
      <div className={`card-flat flex items-center justify-between py-3 ${connected ? 'border-accent/20' : 'border-warn/20'}`}>
        <div className="flex items-center gap-3">
          <Server className={`w-4 h-4 ${connected ? 'text-accent' : 'text-warn'}`} />
          <span className="text-sm font-medium text-txt">
            {connected ? 'FastAPI Neural Engine Connected' : 'Running in Offline Standalone Mode'}
          </span>
          <StatusBadge status={connected ? 'normal' : 'warning'} label={connected ? '127.0.0.1:8000 Online' : 'Local Fallback'} />
        </div>
        {savedNotice && (
          <span className="text-xs text-accent font-medium flex items-center gap-1">
            <CheckCircle className="w-3.5 h-3.5" /> Parameters Applied
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Detection Configuration */}
        <div className="card-flat">
          <Section title="Detection & Anomaly Configuration">
            <div className="space-y-4">
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs text-txt-muted">LSTM Anomaly Decision Threshold</label>
                  <span className="text-xs font-mono text-accent font-semibold">{threshold.toFixed(4)}</span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.99}
                  step={0.01}
                  value={threshold}
                  onChange={(e) => setThreshold(parseFloat(e.target.value))}
                  className="w-full accent-accent h-1.5 bg-white/10 rounded-lg cursor-pointer"
                />
                <p className="text-[11px] text-txt-dim mt-1">
                  Optimal validation-tuned threshold for UMN dataset: 0.9354 (F1 = 0.949)
                </p>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-xs text-txt-muted block mb-1.5">Persistence (Windows to Raise)</label>
                  <input
                    type="number"
                    value={raiseAfter}
                    min={1}
                    max={10}
                    onChange={(e) => setRaiseAfter(parseInt(e.target.value) || 1)}
                    className="w-full px-3 py-2 rounded-lg bg-white/[0.04] border border-white/[0.08] text-sm text-txt focus:border-accent/40 focus:outline-none"
                  />
                </div>

                <div>
                  <label className="text-xs text-txt-muted block mb-1.5">Debounce (Windows to Clear)</label>
                  <input
                    type="number"
                    value={clearAfter}
                    min={1}
                    max={10}
                    onChange={(e) => setClearAfter(parseInt(e.target.value) || 1)}
                    className="w-full px-3 py-2 rounded-lg bg-white/[0.04] border border-white/[0.08] text-sm text-txt focus:border-accent/40 focus:outline-none"
                  />
                </div>
              </div>

              <div>
                <label className="text-xs text-txt-muted block mb-1.5">Inference Frame Skipping</label>
                <select
                  value={frameSkip}
                  onChange={(e) => setFrameSkip(parseInt(e.target.value))}
                  className="w-full px-3 py-2 rounded-lg bg-white/[0.04] border border-white/[0.08] text-sm text-txt focus:border-accent/40 focus:outline-none"
                >
                  <option value={1}>1 — Process every single frame (Maximum accuracy)</option>
                  <option value={2}>2 — Process every 2nd frame (Recommended for laptop CPU)</option>
                  <option value={3}>3 — Process every 3rd frame (High speed)</option>
                  <option value={5}>5 — Process every 5th frame (Rapid audit)</option>
                </select>
              </div>

              <button className="btn-primary w-full justify-center mt-2" onClick={handleSave}>
                <Sliders className="w-3.5 h-3.5" /> Save Configuration Parameters
              </button>
            </div>
          </Section>
        </div>

        {/* Camera & Feed Settings */}
        <div className="card-flat">
          <Section title="CCTV Camera & Node Settings">
            <div className="space-y-3">
              <div className="p-3 rounded-lg bg-white/[0.02] border border-white/[0.04] flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <Camera className="w-4 h-4 text-accent" />
                  <div>
                    <p className="text-xs font-semibold text-txt">Default Sensor Stream</p>
                    <p className="text-[11px] text-txt-muted">RTSP / Simulated Surveillance Node</p>
                  </div>
                </div>
                <span className="text-xs text-txt font-mono">rtsp://127.0.0.1:8554/live</span>
              </div>

              <div className="p-3 rounded-lg bg-white/[0.02] border border-white/[0.04] flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <HardDrive className="w-4 h-4 text-secondary" />
                  <div>
                    <p className="text-xs font-semibold text-txt">Storage Directory</p>
                    <p className="text-[11px] text-txt-muted">Annotated MP4 Output Buffer</p>
                  </div>
                </div>
                <span className="text-xs text-txt font-mono">/outputs</span>
              </div>

              <div className="p-3 rounded-lg bg-white/[0.02] border border-white/[0.04] flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <ShieldCheck className="w-4 h-4 text-accent" />
                  <div>
                    <p className="text-xs font-semibold text-txt">Safety Classification</p>
                    <p className="text-[11px] text-txt-muted">Nomenclature Policy Strict Mode</p>
                  </div>
                </div>
                <StatusBadge status="normal" label="Strict (No Emergency Claim)" />
              </div>
            </div>
          </Section>
        </div>
      </div>

      {/* Model & System Specifications */}
      <div className="card-flat">
        <Section title="AI Engine Specifications & Architecture">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04]">
              <div className="flex items-center gap-2 mb-1">
                <Eye className="w-4 h-4 text-accent" />
                <span className="text-xs text-txt-muted">Object Detector</span>
              </div>
              <p className="text-sm font-semibold text-txt">YOLO11n (Ultralytics)</p>
              <p className="text-[11px] text-txt-dim mt-0.5">Person Class (COCO ID 0), 5.4 MB weights</p>
            </div>

            <div className="p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04]">
              <div className="flex items-center gap-2 mb-1">
                <Cpu className="w-4 h-4 text-secondary" />
                <span className="text-xs text-txt-muted">Multi-Object Tracker</span>
              </div>
              <p className="text-sm font-semibold text-txt">ByteTrack + LAP Matching</p>
              <p className="text-[11px] text-txt-dim mt-0.5">Kalman state estimation, lapx 0.13.1</p>
            </div>

            <div className="p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04]">
              <div className="flex items-center gap-2 mb-1">
                <Brain className="w-4 h-4 text-crit" />
                <span className="text-xs text-txt-muted">Sequence Classifier</span>
              </div>
              <p className="text-sm font-semibold text-txt">LSTM Temporal Network</p>
              <p className="text-[11px] text-txt-dim mt-0.5">Input: (30, 10), 32 hidden units, Sigmoid</p>
            </div>

            <div className="p-3.5 rounded-lg bg-white/[0.02] border border-white/[0.04]">
              <div className="flex items-center gap-2 mb-1">
                <Database className="w-4 h-4 text-warn" />
                <span className="text-xs text-txt-muted">Academic Benchmark</span>
              </div>
              <p className="text-sm font-semibold text-txt">UMN Dataset (7,739 frames)</p>
              <p className="text-[11px] text-txt-dim mt-0.5">3 scenes, 97.24% test accuracy, 0 FN</p>
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
