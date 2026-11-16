/* API types matching the FastAPI response shapes */

export interface TelemetryRow {
  frame: number;
  timestamp_sec: number;
  person_count: number;
  avg_speed: number;
  median_speed: number;
  max_speed: number;
  speed_std: number;
  speed_iqr: number;
  flow_consistency: number;
  direction_variation: number;
  anomaly_probability: number;
  alert_status: string;
  count_delta?: number;
  count_delta_abs_3?: number;
}

export interface AlertEvent {
  start_frame: number;
  end_frame: number;
  peak_score: number;
  start_time_sec: number;
  end_time_sec: number;
  start_time: string;
  end_time: string;
  duration_sec: number;
  event_type: string;
  review_status: string;
}

export interface VideoMetadata {
  fps: number;
  total_frames: number;
  processed_frames: number;
  width: number;
  height: number;
  duration_sec: number;
  inference_time_sec: number;
  frame_skip: number;
  events_flagged: number;
}

export interface AnalysisResult {
  video_id: string;
  status: string;
  video_name: string;
  telemetry: TelemetryRow[];
  events: AlertEvent[];
  statuses: string[];
  metadata: VideoMetadata;
}

export interface AnalysisSummary {
  total_frames: number;
  max_crowd: number;
  avg_crowd: number;
  avg_speed: number;
  max_speed: number;
  peak_anomaly_score: number;
  events_count: number;
  has_anomaly: boolean;
  duration_sec: number;
  fps: number;
  inference_time_sec: number;
}

export interface HistoryEntry {
  video_id: string;
  video_name: string;
  timestamp: string;
  events_count: number;
  duration_sec: number;
  max_people: number;
  has_anomaly: boolean;
}

export interface SystemInfo {
  project: string;
  version: string;
  detector: string;
  tracker: string;
  classifier: string;
  features: string;
  sequence_length: number;
  dataset: string;
  lstm_model_exists: boolean;
  yolo_model_exists: boolean;
  lstm_model_size_mb: number;
}

export interface EvalMetrics {
  threshold: number;
  val_precision: number;
  val_recall: number;
  val_f1: number;
  confusion_matrix: number[][];
  classification_report: Record<string, Record<string, number>>;
  pr_auc: number;
  roc_auc: number;
}
