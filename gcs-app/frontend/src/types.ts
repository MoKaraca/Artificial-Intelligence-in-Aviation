export interface LatLon {
  lat: number;
  lon: number;
}

export interface Waypoint extends LatLon {
  seq: number;
  alt_m: number;
}

export type CoveragePattern = 'boustrophedon' | 'octagon';

export type DroneCommandAction = 'hold' | 'rtl' | 'land' | 'resume';

export interface PlanMissionResponse {
  mission_id: string;
  pattern: CoveragePattern;
  altitude_m: number;
  overlap_pct: number;
  line_spacing_m: number;
  swath_width_m: number;
  area_m2: number;
  total_distance_m: number;
  waypoints: Waypoint[];
}

export interface AnomalyConfig {
  enabled: boolean;
  min_people: number;
  persist_s: number;
  hold_s: number;
  box_expand: number;
  color_bgr: [number, number, number];
}

export type GeofenceMode = 'drone' | 'fixed';

export interface GeofenceConfig {
  mode: GeofenceMode;
  center_lat: number;
  center_lon: number;
  radius_m: number;
  max_altitude_m: number;
}

export interface WorkerMeta {
  worker_id: string;
  fps: number;
  gpu_name: string;
  drone_connected: boolean;
  connected_at: string;
  last_heartbeat: string;
  anomaly_enabled?: boolean;
  anomaly_min_people?: number;
  anomaly_persist_s?: number;
  anomaly_hold_s?: number;
  anomaly_box_expand?: number;
  anomaly_color_bgr?: [number, number, number];
  geofence_mode?: GeofenceMode;
  geofence_center_lat?: number;
  geofence_center_lon?: number;
  geofence_radius_m?: number;
  max_altitude_m?: number;
}

export interface WorkerStatus {
  connected: boolean;
  worker: WorkerMeta | null;
  anomaly_config?: AnomalyConfig;
  geofence_config?: GeofenceConfig;
}

export interface TelemetryPoint {
  session_id: string;
  capture_ts_ns: number;
  lat: number;
  lon: number;
  baro_alt_m: number;
  heading_deg: number;
  speed_mps: number;
  battery_pct: number;
  mode: string;
  created_at: string;
}

export interface AnomalyItem {
  id: string;
  session_id: string;
  capture_ts_ns: number;
  lat: number;
  lon: number;
  classification: string;
  person_count: number;
  aspect_ratio: number;
  density: number;
  risk_level: string;
  group_id?: number | null;
  duration_s?: number | null;
  snapshot_url: string | null;
  created_at: string;
}

export interface SlamPose {
  session_id: string;
  capture_ts_ns: number;
  lat: number;
  lon: number;
  x: number;
  y: number;
  z: number;
  ate_m: number | null;
  tracking_state: string;
}

export interface SlamOrigin {
  reset_ts_ns: number;
  lat: number;
  lon: number;
  alt_m: number;
}

export interface GcsConfig {
  mediamtxWebrtcUrl: string;
  minAltitudeM?: number;
  maxAltitudeM: number;
  defaultCenter: [number, number];
  activeSession: string;
}

export interface SessionState {
  session_id: string;
  worker: WorkerStatus;
  telemetry: TelemetryPoint[];
  anomalies: AnomalyItem[];
  slam_poses: SlamPose[];
  ate_rmse_m: number | null;
  chunks: Array<{ id: number; chunk_seq: number; status: string }>;
  gps_cutoff_ts_ns: number | null;
  slam_origin?: SlamOrigin | null;
}

export interface ComparisonRow {
  elapsed_s: number;
  capture_ts_ns: number;
  timestamp_utc: string;
  gps_lat: number;
  gps_lon: number;
  gps_alt_m: number;
  gps_east_m: number;
  gps_north_m: number;
  slam_lat: number;
  slam_lon: number;
  slam_alt_m: number;
  slam_east_m: number;
  slam_north_m: number;
  error_2d_m: number;
  error_3d_m: number;
  tracking_state: string;
  gps_cutoff_active: boolean;
}

export interface ComparisonSummary {
  paired_seconds: number;
  ate_2d_rmse_m: number | null;
  ate_3d_rmse_m: number | null;
  mean_error_2d_m: number | null;
  median_error_2d_m: number | null;
  max_error_2d_m: number | null;
  rpe_1s_rmse_m: number | null;
  gps_distance_m: number;
  slam_distance_m: number;
  pre_cutoff_ate_2d_rmse_m: number | null;
  post_cutoff_ate_2d_rmse_m: number | null;
}

export interface ComparisonResponse {
  session_id: string;
  generated_at: string;
  gps_cutoff_ts_ns: number | null;
  summary: ComparisonSummary;
  rows: ComparisonRow[];
}

export interface SavedReportItem {
  name: string;
  size_bytes: number;
  modified_at: string;
  download_url: string;
}
