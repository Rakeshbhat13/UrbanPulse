const BASE = '';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, init);
  if (!res.ok) throw new Error(`API ${res.status}: ${res.statusText}`);
  return res.json();
}

/* ── Video ────────────────────────────────────────────── */

export async function uploadVideo(
  file: File,
  opts: { threshold?: number; frameSkip?: number } = {},
) {
  const fd = new FormData();
  fd.append('file', file);
  const params = new URLSearchParams();
  if (opts.threshold) params.set('threshold', String(opts.threshold));
  if (opts.frameSkip) params.set('frame_skip', String(opts.frameSkip));
  const qs = params.toString() ? `?${params}` : '';
  return request<{ video_id: string; status: string }>(`/api/video/upload${qs}`, {
    method: 'POST',
    body: fd,
  });
}

export async function pollStatus(videoId: string) {
  return request<{ video_id: string; status: string; progress: number; error: string }>(
    `/api/video/status/${videoId}`,
  );
}

export async function getResult(videoId: string) {
  return request<Record<string, unknown>>(`/api/video/result/${videoId}`);
}

export function videoStreamUrl(videoId: string) {
  return `${BASE}/api/video/stream/${videoId}`;
}

export function frameUrl(videoId: string, index: number) {
  return `${BASE}/api/video/frame/${videoId}?index=${index}`;
}

/* ── Analytics ────────────────────────────────────────── */

export async function getTelemetry(videoId: string) {
  return request<{ telemetry: Record<string, unknown>[]; metadata: Record<string, unknown> }>(
    `/api/analytics/telemetry/${videoId}`,
  );
}

export async function getSummary(videoId: string) {
  return request<{ summary: Record<string, unknown> }>(`/api/analytics/summary/${videoId}`);
}

/* ── Alerts ───────────────────────────────────────────── */

export async function getEvents(videoId: string) {
  return request<{ events: Record<string, unknown>[]; statuses: string[] }>(
    `/api/alerts/events/${videoId}`,
  );
}

export async function getHistory() {
  return request<{ history: Record<string, unknown>[] }>('/api/alerts/history');
}

/* ── System ───────────────────────────────────────────── */

export async function getHealth() {
  return request<{ status: string }>('/api/system/health');
}

export async function getConfig() {
  return request<{ config: Record<string, unknown> }>('/api/system/config');
}

export async function getMetrics() {
  return request<{ metrics: Record<string, unknown> }>('/api/system/metrics');
}

export async function getSystemInfo() {
  return request<{ info: Record<string, unknown> }>('/api/system/info');
}
