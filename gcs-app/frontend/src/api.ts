import type {
  AnomalyConfig,
  ComparisonResponse,
  ComparisonSummary,
  CoveragePattern,
  DroneCommandAction,
  GcsConfig,
  GeofenceConfig,
  LatLon,
  PlanMissionResponse,
  SavedReportItem,
  SessionState,
  SlamOrigin,
} from './types';

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export function fetchConfig(): Promise<GcsConfig> {
  return requestJson<GcsConfig>('/api/config');
}

export function fetchSessionState(sessionId: string): Promise<SessionState> {
  return requestJson<SessionState>(`/api/sessions/${encodeURIComponent(sessionId)}/state`);
}

export function planMission(payload: {
  polygon: LatLon[];
  pattern: CoveragePattern;
  altitude_m: number;
  overlap_pct: number;
  hfov_deg?: number;
  line_spacing_m?: number | null;
}): Promise<PlanMissionResponse> {
  return requestJson<PlanMissionResponse>('/api/missions/plan', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function setGpsCutoff(
  sessionId: string,
  enabled: boolean,
  cutoffTsNs?: number | null
): Promise<{ ok: boolean; session_id: string; gps_cutoff_ts_ns: number | null }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/gps-cutoff`, {
    method: 'POST',
    body: JSON.stringify({
      enabled,
      ...(enabled && cutoffTsNs ? { cutoff_ts_ns: cutoffTsNs } : {}),
    }),
  });
}

export function uploadMission(missionId: string): Promise<{
  mission_id: string;
  ok: boolean;
  status: string;
  reason?: string;
  error?: string;
  waypoint_count?: number;
}> {
  return requestJson('/api/missions/upload', {
    method: 'POST',
    body: JSON.stringify({ mission_id: missionId }),
  });
}

export function sendDroneCommand(action: DroneCommandAction): Promise<{
  command_id: string;
  action: DroneCommandAction;
  ok: boolean;
  status: string;
  reason?: string;
  error?: string;
}> {
  return requestJson('/api/drone/command', {
    method: 'POST',
    body: JSON.stringify({ action }),
  });
}

export function updateAnomalyConfig(patch: Partial<AnomalyConfig>): Promise<{
  request_id: string;
  ok: boolean;
  status: string;
  reason?: string;
  error?: string;
  config: AnomalyConfig;
}> {
  return requestJson('/api/worker/anomaly-config', {
    method: 'POST',
    body: JSON.stringify(patch),
  });
}

export function updateGeofenceConfig(patch: Partial<GeofenceConfig>): Promise<{
  request_id: string;
  ok: boolean;
  status: string;
  reason?: string;
  error?: string;
  config: GeofenceConfig;
}> {
  return requestJson('/api/worker/geofence-config', {
    method: 'POST',
    body: JSON.stringify(patch),
  });
}

export function buildUiWsUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/ui`;
}

export function fetchComparison(sessionId: string): Promise<ComparisonResponse> {
  return requestJson<ComparisonResponse>(
    `/api/sessions/${encodeURIComponent(sessionId)}/comparison`
  );
}

export function buildComparisonExportUrl(
  sessionId: string,
  format: 'csv' | 'json'
): string {
  return `/api/sessions/${encodeURIComponent(sessionId)}/comparison/export?format=${format}`;
}

export function saveComparisonReport(sessionId: string): Promise<{
  ok: boolean;
  csv_file: string;
  json_file: string;
  csv_url: string;
  json_url: string;
  summary: ComparisonSummary;
}> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/comparison/save`, {
    method: 'POST',
  });
}

export function fetchSavedReports(): Promise<{ reports: SavedReportItem[] }> {
  return requestJson<{ reports: SavedReportItem[] }>('/api/reports');
}

export function resetSlamOrigin(
  sessionId: string
): Promise<{ ok: boolean; session_id: string; slam_origin: SlamOrigin }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/slam-reset`, {
    method: 'POST',
    body: JSON.stringify({}),
  });
}

export function clearSessionAnomalies(
  sessionId: string
): Promise<{ ok: boolean; session_id: string; deleted: number }> {
  return requestJson(`/api/sessions/${encodeURIComponent(sessionId)}/anomalies`, {
    method: 'DELETE',
  });
}
