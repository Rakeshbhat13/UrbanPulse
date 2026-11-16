/**
 * DEMO DATA — Synthetic sample data for UI preview only.
 * Clearly separated from real analysis results.
 * All values are illustrative and do NOT represent real detections.
 */

import type { TelemetryRow, AlertEvent, HistoryEntry, AnalysisSummary } from './types';

/* Generate a realistic-looking telemetry sequence */
function generateTelemetry(frames = 120, fps = 30): TelemetryRow[] {
  const rows: TelemetryRow[] = [];
  for (let i = 0; i < frames; i++) {
    const t = i / fps;
    const panicStart = frames * 0.7;
    const isPanic = i > panicStart;
    const panicFactor = isPanic ? Math.min((i - panicStart) / 20, 1) : 0;

    const baseCount = 12 + Math.sin(i * 0.05) * 3;
    const count = Math.max(1, Math.round(baseCount - panicFactor * 8 + (Math.random() - 0.5) * 2));
    const speed = (20 + Math.random() * 10) * (1 + panicFactor * 4);
    const prob = isPanic ? Math.min(0.1 + panicFactor * 0.9 + Math.random() * 0.05, 1) : Math.random() * 0.08;

    rows.push({
      frame: i,
      timestamp_sec: parseFloat(t.toFixed(3)),
      person_count: count,
      avg_speed: parseFloat(speed.toFixed(1)),
      median_speed: parseFloat((speed * 0.9).toFixed(1)),
      max_speed: parseFloat((speed * 1.8).toFixed(1)),
      speed_std: parseFloat((speed * 0.3).toFixed(1)),
      speed_iqr: parseFloat((speed * 0.25).toFixed(1)),
      flow_consistency: parseFloat((isPanic ? 0.25 + Math.random() * 0.15 : 0.75 + Math.random() * 0.15).toFixed(3)),
      direction_variation: parseFloat((isPanic ? 0.6 + Math.random() * 0.2 : 0.1 + Math.random() * 0.15).toFixed(3)),
      anomaly_probability: parseFloat(prob.toFixed(4)),
      alert_status: prob > 0.8 ? 'ABNORMAL_MOVEMENT' : 'NORMAL',
    });
  }
  return rows;
}

export const DEMO_TELEMETRY = generateTelemetry();

export const DEMO_EVENTS: AlertEvent[] = [
  {
    start_frame: 88, end_frame: 105, peak_score: 0.962,
    start_time_sec: 2.93, end_time_sec: 3.5,
    start_time: '00:02', end_time: '00:03',
    duration_sec: 0.57, event_type: 'Potentially Abnormal Movement',
    review_status: 'Pending Review',
  },
];

export const DEMO_SUMMARY: AnalysisSummary = {
  total_frames: 120, max_crowd: 16, avg_crowd: 9.4, avg_speed: 42.3,
  max_speed: 128.7, peak_anomaly_score: 0.962, events_count: 1,
  has_anomaly: true, duration_sec: 4.0, fps: 30, inference_time_sec: 6.2,
};

export const DEMO_HISTORY: HistoryEntry[] = [
  { video_id: 'demo_001', video_name: 'campus_lawn_clip.mp4', timestamp: '2026-11-16 14:30:00', events_count: 1, duration_sec: 4.0, max_people: 16, has_anomaly: true },
  { video_id: 'demo_002', video_name: 'plaza_walkthrough.mp4', timestamp: '2026-11-16 10:15:00', events_count: 0, duration_sec: 12.5, max_people: 8, has_anomaly: false },
  { video_id: 'demo_003', video_name: 'indoor_corridor.mp4', timestamp: '2026-11-15 22:00:00', events_count: 2, duration_sec: 8.3, max_people: 22, has_anomaly: true },
];
