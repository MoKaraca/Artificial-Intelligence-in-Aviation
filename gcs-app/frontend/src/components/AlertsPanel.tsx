import { useCallback, useEffect, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  Minus,
  Plus,
  RefreshCw,
  Satellite,
  Save,
  Send,
} from 'lucide-react';
import {
  buildComparisonExportUrl,
  fetchComparison,
  fetchSavedReports,
  saveComparisonReport,
} from '../api';
import type {
  AnomalyConfig,
  AnomalyItem,
  ComparisonResponse,
  CoveragePattern,
  GeofenceConfig,
  LatLon,
  PlanMissionResponse,
  SavedReportItem,
  SlamOrigin,
  SlamPose,
} from '../types';

type ConsoleTab = 'mission' | 'anomalies' | 'slam';

const MIN_PEOPLE_PRESETS = [2, 3, 5, 8, 12];
const GEOFENCE_RADIUS_PRESETS = [0, 250, 500, 1500];

const BGR_COLOR_PRESETS: Array<{ label: string; bgr: [number, number, number]; hex: string }> = [
  { label: 'Royal Blue', bgr: [235, 100, 30], hex: '#1e64eb' },
  { label: 'Crimson', bgr: [60, 60, 235], hex: '#eb3c3c' },
  { label: 'Amber', bgr: [20, 175, 245], hex: '#f5af14' },
  { label: 'Emerald', bgr: [120, 200, 30], hex: '#1ec878' },
];

interface AlertsPanelProps {
  sessionId: string;
  polygonCount: number;
  pattern: CoveragePattern;
  minAltitudeM: number;
  maxAltitudeM: number;
  altitudeM: number;
  spacingMode: 'manual' | 'auto';
  lineSpacingM: number;
  hfovDeg: number;
  overlapPct: number;
  showSwathBand: boolean;
  plannedMission: PlanMissionResponse | null;
  uploadFeedback: string | null;
  planningBusy: boolean;
  uploadingBusy: boolean;
  anomalies: AnomalyItem[];
  anomalyConfig: AnomalyConfig;
  anomalyConfigBusy: boolean;
  anomalyConfigFeedback: string | null;
  geofenceConfig: GeofenceConfig;
  geofenceConfigBusy: boolean;
  geofenceConfigFeedback: string | null;
  workerConnected: boolean;
  slamTrail: SlamPose[];
  ateRmseM: number | null;
  chunksCount: number;
  gpsCutoffTsNs: number | null;
  showGhostGps: boolean;
  cutoffBusy: boolean;
  slamOrigin: SlamOrigin | null;
  slamResetBusy: boolean;
  slamResetFeedback: string | null;
  onPatternChange: (p: CoveragePattern) => void;
  onAltitudeChange: (alt: number) => void;
  onSpacingModeChange: (mode: 'manual' | 'auto') => void;
  onLineSpacingChange: (spacingM: number) => void;
  onHfovChange: (hfov: number) => void;
  onOverlapChange: (ov: number) => void;
  onToggleSwathBand: () => void;
  onToggleGpsCutoff: () => void;
  onToggleGhostGps: () => void;
  onPlanMission: () => void;
  onUploadMission: () => void;
  onUpdateAnomalyConfig: (patch: Partial<AnomalyConfig>) => Promise<void>;
  onUpdateGeofenceConfig: (patch: Partial<GeofenceConfig>) => Promise<void>;
  onResetSlamOrigin: () => Promise<void>;
  onClearAnomalies: () => Promise<void>;
  onSelectAnomaly: (pt: LatLon) => void;
}

function sameBgr(a: [number, number, number], b: [number, number, number]): boolean {
  return a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
}

export function AlertsPanel({
  sessionId,
  polygonCount,
  pattern,
  minAltitudeM,
  maxAltitudeM,
  altitudeM,
  spacingMode,
  lineSpacingM,
  hfovDeg,
  overlapPct,
  showSwathBand,
  plannedMission,
  uploadFeedback,
  planningBusy,
  uploadingBusy,
  anomalies,
  anomalyConfig,
  anomalyConfigBusy,
  anomalyConfigFeedback,
  geofenceConfig,
  geofenceConfigBusy,
  geofenceConfigFeedback,
  workerConnected,
  slamTrail,
  ateRmseM,
  chunksCount,
  gpsCutoffTsNs,
  showGhostGps,
  cutoffBusy,
  slamOrigin,
  slamResetBusy,
  slamResetFeedback,
  onPatternChange,
  onAltitudeChange,
  onSpacingModeChange,
  onLineSpacingChange,
  onHfovChange,
  onOverlapChange,
  onToggleSwathBand,
  onToggleGpsCutoff,
  onToggleGhostGps,
  onPlanMission,
  onUploadMission,
  onUpdateAnomalyConfig,
  onUpdateGeofenceConfig,
  onResetSlamOrigin,
  onClearAnomalies,
  onSelectAnomaly,
}: AlertsPanelProps) {
  const [tab, setTab] = useState<ConsoleTab>('mission');
  const [highOnly, setHighOnly] = useState(false);
  const [comparison, setComparison] = useState<ComparisonResponse | null>(null);
  const [savedReports, setSavedReports] = useState<SavedReportItem[]>([]);
  const [compBusy, setCompBusy] = useState(false);
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null);

  // Local draft for anomaly_config (never clobbered by heartbeats while dirty)
  const [draft, setDraft] = useState<AnomalyConfig>(anomalyConfig);
  const [cfgDirty, setCfgDirty] = useState(false);
  const [showAdvancedCfg, setShowAdvancedCfg] = useState(false);

  // Local draft for geofence_config (never clobbered by heartbeats while dirty)
  const [gfDraft, setGfDraft] = useState<GeofenceConfig>(geofenceConfig);
  const [gfDirty, setGfDirty] = useState(false);
  const [showGeofenceCfg, setShowGeofenceCfg] = useState(false);

  useEffect(() => {
    if (!cfgDirty) {
      setDraft(anomalyConfig);
    }
  }, [anomalyConfig, cfgDirty]);

  useEffect(() => {
    if (!gfDirty) {
      setGfDraft(geofenceConfig);
    }
  }, [geofenceConfig, gfDirty]);

  const loadComparison = useCallback(async () => {
    try {
      const [comp, reps] = await Promise.all([
        fetchComparison(sessionId),
        fetchSavedReports(),
      ]);
      setComparison(comp);
      setSavedReports(reps.reports || []);
    } catch {
      // Keep previous snapshot on transient errors
    }
  }, [sessionId]);

  useEffect(() => {
    if (tab !== 'slam') return;
    void loadComparison();
    const timer = window.setInterval(() => {
      void loadComparison();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [tab, loadComparison]);

  const handleSaveReport = async () => {
    setCompBusy(true);
    setSaveFeedback(null);
    try {
      const res = await saveComparisonReport(sessionId);
      setSaveFeedback(`Saved ${res.csv_file} + JSON`);
      await loadComparison();
    } catch (err) {
      setSaveFeedback(`Save error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setCompBusy(false);
    }
  };

  const handleApplyAnomalyCfg = async () => {
    const safeMin = Math.max(2, Math.min(100, Math.round(draft.min_people || 2)));
    const safePersist = Math.max(0, Number(draft.persist_s) || 0);
    const safeHold = Math.max(0, Number(draft.hold_s) || 0);
    const safeExpand = Math.max(0.5, Number(draft.box_expand) || 1.0);
    const patch: Partial<AnomalyConfig> = {
      enabled: draft.enabled,
      min_people: safeMin,
      persist_s: safePersist,
      hold_s: safeHold,
      box_expand: safeExpand,
      color_bgr: draft.color_bgr,
    };
    setCfgDirty(false);
    await onUpdateAnomalyConfig(patch);
  };

  const handleToggleAnomalyEnabled = async () => {
    const next = !draft.enabled;
    setDraft((d) => ({ ...d, enabled: next }));
    await onUpdateAnomalyConfig({ enabled: next });
  };

  const handleApplyGeofenceCfg = async () => {
    const safeRadius = Math.max(0, Number(gfDraft.radius_m) || 0);
    const safeMaxAlt = Math.max(1, Math.min(500, Number(gfDraft.max_altitude_m) || 100));
    const safeLat = Math.max(-90, Math.min(90, Number(gfDraft.center_lat) || 41.0255));
    const safeLon = Math.max(-180, Math.min(180, Number(gfDraft.center_lon) || 28.8895));
    const patch: Partial<GeofenceConfig> = {
      mode: gfDraft.mode,
      radius_m: safeRadius,
      max_altitude_m: safeMaxAlt,
      center_lat: safeLat,
      center_lon: safeLon,
    };
    setGfDirty(false);
    await onUpdateGeofenceConfig(patch);
  };

  const visibleAnomalies = highOnly
    ? anomalies.filter(
        (a) => a.risk_level.toLowerCase() === 'high' || /crowd|stampede/i.test(a.classification)
      )
    : anomalies;

  const latestSlam = slamTrail.length > 0 ? slamTrail[slamTrail.length - 1] : null;
  const startSlam =
    slamTrail.find((p) => p.tracking_state === 'OK') || (slamTrail.length > 0 ? slamTrail[0] : null);
  const slamLagSec =
    latestSlam && latestSlam.capture_ts_ns > 1_000_000_000_000_000
      ? Math.max(0, (Date.now() - latestSlam.capture_ts_ns / 1e6) / 1000)
      : null;

  return (
    <div className="flex min-h-0 flex-1 flex-col bg-[#111111]">
      {/* 3-Tab Operations Navigation */}
      <nav className="grid shrink-0 grid-cols-3 border-b border-[#262626] bg-[#111111] text-[10.5px] font-medium tracking-[0.06em]">
        {(
          [
            { id: 'mission', label: 'MISSION' },
            { id: 'anomalies', label: `ANOMALIES (${anomalies.length})` },
            { id: 'slam', label: 'SLAM & CHUNKS' },
          ] as Array<{ id: ConsoleTab; label: string }>
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`border-b-2 py-2.5 text-center ${
              tab === item.id
                ? 'border-[#f5f5f5] text-[#f5f5f5]'
                : 'border-transparent text-[#858585] hover:text-[#f5f5f5]'
            }`}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {/* Scrollable Tab Content */}
      <div className="min-h-0 flex-1 overflow-y-auto p-3.5 text-xs">
        {tab === 'mission' && (
          <div className="space-y-4">
            {/* Coverage Pattern */}
            <div>
              <div className="mb-1.5 flex items-center justify-between font-mono text-[9.5px] uppercase tracking-[0.08em] text-[#858585]">
                <span>Coverage Pattern</span>
                <span>{polygonCount} vertices</span>
              </div>
              <div className="grid grid-cols-2 gap-1 rounded-[4px] border border-[#262626] bg-[#090909] p-0.5">
                {(['boustrophedon', 'octagon'] as CoveragePattern[]).map((p) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => onPatternChange(p)}
                    className={`rounded-[3px] py-1.5 text-[11px] font-medium capitalize ${
                      pattern === p
                        ? 'bg-[#181818] text-[#ffffff] ring-1 ring-[#3f3f3f]'
                        : 'text-[#858585] hover:text-[#f5f5f5]'
                    }`}
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>

            {/* Spacing & Altitude */}
            <div className="space-y-3 border-t border-[#262626] pt-3.5">
              <div className="grid grid-cols-2 gap-1 rounded-[4px] border border-[#262626] bg-[#090909] p-0.5 text-[10.5px] font-medium">
                <button
                  type="button"
                  onClick={() => onSpacingModeChange('manual')}
                  className={`rounded-[3px] py-1 ${
                    spacingMode === 'manual'
                      ? 'bg-[#181818] text-[#ffffff] ring-1 ring-[#3f3f3f]'
                      : 'text-[#858585] hover:text-[#f5f5f5]'
                  }`}
                >
                  Manual Gap (m)
                </button>
                <button
                  type="button"
                  onClick={() => onSpacingModeChange('auto')}
                  className={`rounded-[3px] py-1 ${
                    spacingMode === 'auto'
                      ? 'bg-[#181818] text-[#ffffff] ring-1 ring-[#3f3f3f]'
                      : 'text-[#858585] hover:text-[#f5f5f5]'
                  }`}
                >
                  Camera Auto
                </button>
              </div>

              <label className="flex flex-col gap-1.5 text-[11px] text-[#b5b5b5]">
                <div className="flex justify-between font-mono text-[10px] tabular-nums">
                  <span>ALTITUDE</span>
                  <span className="font-medium text-[#f5f5f5]">{altitudeM.toFixed(0)}m</span>
                </div>
                <input
                  type="range"
                  min={minAltitudeM}
                  max={maxAltitudeM}
                  step={1}
                  value={altitudeM}
                  onChange={(e) => onAltitudeChange(Number(e.target.value))}
                />
              </label>

              {spacingMode === 'manual' ? (
                <label className="flex flex-col gap-1.5 text-[11px] text-[#b5b5b5]">
                  <div className="flex justify-between font-mono text-[10px] tabular-nums">
                    <span>LANE GAP</span>
                    <span className="font-medium text-[#ffffff]">{lineSpacingM.toFixed(1)}m</span>
                  </div>
                  <input
                    type="range"
                    min={1.0}
                    max={50.0}
                    step={0.5}
                    value={lineSpacingM}
                    onChange={(e) => onLineSpacingChange(Number(e.target.value))}
                  />
                </label>
              ) : (
                <div className="grid grid-cols-2 gap-3">
                  <label className="flex flex-col gap-1.5 text-[11px] text-[#b5b5b5]">
                    <div className="flex justify-between font-mono text-[10px] tabular-nums">
                      <span>HFOV</span>
                      <span className="font-medium text-[#f5f5f5]">{hfovDeg}°</span>
                    </div>
                    <input
                      type="range"
                      min={40}
                      max={120}
                      step={2}
                      value={hfovDeg}
                      onChange={(e) => onHfovChange(Number(e.target.value))}
                    />
                  </label>
                  <label className="flex flex-col gap-1.5 text-[11px] text-[#b5b5b5]">
                    <div className="flex justify-between font-mono text-[10px] tabular-nums">
                      <span>OVERLAP</span>
                      <span className="font-medium text-[#f5f5f5]">{overlapPct}%</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={60}
                      step={5}
                      value={overlapPct}
                      onChange={(e) => onOverlapChange(Number(e.target.value))}
                    />
                  </label>
                </div>
              )}

              <div className="flex items-center justify-between font-mono text-[10px] tabular-nums">
                <span className="text-[#858585]">
                  GAP{' '}
                  <span className="text-[#f5f5f5]">
                    {plannedMission
                      ? `${plannedMission.line_spacing_m.toFixed(1)}m`
                      : spacingMode === 'manual'
                        ? `${lineSpacingM.toFixed(1)}m`
                        : '--'}
                  </span>{' '}
                  · SWATH{' '}
                  <span className="text-[#b5b5b5]">
                    {plannedMission ? `${plannedMission.swath_width_m.toFixed(1)}m` : '--'}
                  </span>
                </span>
                <button
                  type="button"
                  onClick={onToggleSwathBand}
                  className={`inline-flex items-center gap-1 rounded-[3px] border px-2 py-0.5 text-[10px] ${
                    showSwathBand
                      ? 'border-[#3f3f3f] bg-[#181818] text-[#f5f5f5]'
                      : 'border-[#262626] bg-transparent text-[#858585]'
                  }`}
                >
                  {showSwathBand ? <Eye className="h-2.5 w-2.5" /> : <EyeOff className="h-2.5 w-2.5" />}
                  Swath
                </button>
              </div>
            </div>

            {/* Mission Metrics Strip */}
            <div className="grid grid-cols-3 divide-x divide-[#262626] rounded-[4px] border border-[#262626] bg-[#090909] py-2.5 text-center font-mono tabular-nums">
              <div>
                <div className="text-[9.5px] tracking-wider text-[#858585]">WAYPOINTS</div>
                <div className="mt-0.5 text-[15px] font-semibold text-[#f5f5f5]">
                  {plannedMission ? plannedMission.waypoints.length : '--'}
                </div>
              </div>
              <div>
                <div className="text-[9.5px] tracking-wider text-[#858585]">AREA</div>
                <div className="mt-0.5 text-[15px] font-semibold text-[#f5f5f5]">
                  {plannedMission ? `${plannedMission.area_m2.toFixed(0)}m²` : '--'}
                </div>
              </div>
              <div>
                <div className="text-[9.5px] tracking-wider text-[#858585]">PATH</div>
                <div className="mt-0.5 text-[15px] font-semibold text-[#ffffff]">
                  {plannedMission ? `${plannedMission.total_distance_m.toFixed(0)}m` : '--'}
                </div>
              </div>
            </div>

            {/* Primary Actions */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={polygonCount < 3 || planningBusy}
                onClick={onPlanMission}
                className="rounded-[4px] border border-[#262626] bg-[#181818] py-2 text-[11px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:cursor-not-allowed disabled:opacity-35"
              >
                {planningBusy ? 'Computing...' : 'Compute Route'}
              </button>
              <button
                type="button"
                disabled={!plannedMission || uploadingBusy}
                onClick={onUploadMission}
                className="inline-flex items-center justify-center gap-1.5 rounded-[4px] bg-[#f5f5f5] py-2 text-[11px] font-semibold text-[#090909] hover:bg-white disabled:cursor-not-allowed disabled:opacity-35"
              >
                <Send className="h-3 w-3" />
                {uploadingBusy ? 'Uploading...' : 'Upload to UAV'}
              </button>
            </div>

            {uploadFeedback && (
              <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2.5 py-2 font-mono text-[10.5px] text-[#f5f5f5]">
                {uploadFeedback}
              </div>
            )}

            {/* Collapsible Safety Geofence Section */}
            <section className="rounded-[4px] border border-[#262626] bg-[#181818] p-2.5">
              <button
                type="button"
                onClick={() => setShowGeofenceCfg((v) => !v)}
                className="flex w-full items-center justify-between gap-2 font-mono text-[9.5px] uppercase tracking-[0.08em] text-[#b5b5b5] hover:text-[#ffffff]"
              >
                <span className="inline-flex items-center gap-1.5">
                  {showGeofenceCfg ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )}
                  Safety Geofence
                </span>
                <span className="rounded-[2px] border border-[#262626] bg-[#090909] px-1.5 py-0.5 text-[9px] tabular-nums text-[#f5f5f5]">
                  {geofenceConfig.radius_m <= 0
                    ? 'OFF'
                    : `${geofenceConfig.mode.toUpperCase()} · ${Math.round(geofenceConfig.radius_m)}m`}
                </span>
              </button>

              {showGeofenceCfg && (
                <div className="mt-2.5 space-y-2.5 border-t border-[#262626] pt-2.5">
                  <div className="grid grid-cols-2 gap-1 rounded-[3px] border border-[#262626] bg-[#090909] p-0.5 text-[10.5px] font-medium">
                    <button
                      type="button"
                      onClick={() => {
                        setGfDirty(true);
                        setGfDraft((d) => ({ ...d, mode: 'drone' }));
                      }}
                      className={`rounded-[2px] py-1 ${
                        gfDraft.mode === 'drone'
                          ? 'bg-[#181818] text-[#ffffff] ring-1 ring-[#3f3f3f]'
                          : 'text-[#858585] hover:text-[#f5f5f5]'
                      }`}
                    >
                      Drone GPS
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setGfDirty(true);
                        setGfDraft((d) => ({ ...d, mode: 'fixed' }));
                      }}
                      className={`rounded-[2px] py-1 ${
                        gfDraft.mode === 'fixed'
                          ? 'bg-[#181818] text-[#ffffff] ring-1 ring-[#3f3f3f]'
                          : 'text-[#858585] hover:text-[#f5f5f5]'
                      }`}
                    >
                      Fixed
                    </button>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                      <span>RADIUS (m)</span>
                      <input
                        type="number"
                        aria-label="Geofence radius in meters"
                        min={0}
                        step={50}
                        value={gfDraft.radius_m}
                        onChange={(e) => {
                          const raw = Number(e.target.value);
                          if (Number.isNaN(raw)) return;
                          setGfDirty(true);
                          setGfDraft((d) => ({ ...d, radius_m: Math.max(0, raw) }));
                        }}
                        className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] tabular-nums text-[#f5f5f5] outline-none focus:border-[#525252]"
                      />
                    </label>
                    <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                      <span>MAX ALT (m)</span>
                      <input
                        type="number"
                        aria-label="Geofence max altitude in meters"
                        min={1}
                        max={500}
                        step={5}
                        value={gfDraft.max_altitude_m}
                        onChange={(e) => {
                          const raw = Number(e.target.value);
                          if (Number.isNaN(raw)) return;
                          setGfDirty(true);
                          setGfDraft((d) => ({ ...d, max_altitude_m: Math.max(1, Math.min(500, raw)) }));
                        }}
                        className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] tabular-nums text-[#f5f5f5] outline-none focus:border-[#525252]"
                      />
                    </label>
                  </div>

                  {gfDraft.mode === 'fixed' && (
                    <div className="grid grid-cols-2 gap-2">
                      <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                        <span>CENTER LAT</span>
                        <input
                          type="number"
                          aria-label="Geofence center latitude"
                          step={0.0001}
                          value={gfDraft.center_lat}
                          onChange={(e) => {
                            const raw = Number(e.target.value);
                            if (Number.isNaN(raw)) return;
                            setGfDirty(true);
                            setGfDraft((d) => ({ ...d, center_lat: raw }));
                          }}
                          className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] tabular-nums text-[#f5f5f5] outline-none focus:border-[#525252]"
                        />
                      </label>
                      <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                        <span>CENTER LON</span>
                        <input
                          type="number"
                          aria-label="Geofence center longitude"
                          step={0.0001}
                          value={gfDraft.center_lon}
                          onChange={(e) => {
                            const raw = Number(e.target.value);
                            if (Number.isNaN(raw)) return;
                            setGfDirty(true);
                            setGfDraft((d) => ({ ...d, center_lon: raw }));
                          }}
                          className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] tabular-nums text-[#f5f5f5] outline-none focus:border-[#525252]"
                        />
                      </label>
                    </div>
                  )}

                  <div className="flex items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1">
                      {GEOFENCE_RADIUS_PRESETS.map((r) => (
                        <button
                          key={r}
                          type="button"
                          onClick={() => {
                            setGfDirty(true);
                            setGfDraft((d) => ({ ...d, radius_m: r }));
                          }}
                          className={`rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                            gfDraft.radius_m === r
                              ? 'border-[#f5f5f5] bg-[#f5f5f5] font-semibold text-[#090909]'
                              : 'border-[#262626] bg-[#111111] text-[#b5b5b5] hover:border-[#3f3f3f] hover:bg-[#222222] hover:text-[#f5f5f5]'
                          }`}
                        >
                          {r === 0 ? 'Off' : r}
                        </button>
                      ))}
                    </div>
                    <button
                      type="button"
                      disabled={geofenceConfigBusy}
                      onClick={() => void handleApplyGeofenceCfg()}
                      className="rounded-[3px] bg-[#f5f5f5] px-3 py-1 text-[10.5px] font-semibold text-[#090909] hover:bg-white disabled:opacity-40"
                    >
                      {geofenceConfigBusy ? 'Sending...' : 'Apply'}
                    </button>
                  </div>

                  {geofenceConfigFeedback && (
                    <div className="truncate rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 font-mono text-[10px] text-[#f5f5f5]">
                      {geofenceConfigFeedback}
                    </div>
                  )}
                </div>
              )}
            </section>
          </div>
        )}

        {tab === 'anomalies' && (
          <div className="space-y-4">
            {/* Dynamic Anomaly Threshold Control Card */}
            <section className="space-y-3 rounded-[4px] border border-[#262626] bg-[#181818] p-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[9.5px] uppercase tracking-[0.08em] text-[#b5b5b5]">
                    Anomaly Threshold
                  </span>
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      workerConnected ? 'bg-[#ffffff]' : 'bg-[#404040]'
                    }`}
                    title={workerConnected ? 'Field node online' : 'Field node offline'}
                  />
                </div>
                <button
                  type="button"
                  disabled={anomalyConfigBusy}
                  onClick={() => void handleToggleAnomalyEnabled()}
                  className={`rounded-[3px] border px-2 py-0.5 font-mono text-[9.5px] font-medium tracking-wider disabled:opacity-40 ${
                    draft.enabled
                      ? 'border-[#525252] bg-[#222222] text-[#ffffff]'
                      : 'border-[#262626] bg-[#111111] text-[#858585]'
                  }`}
                >
                  {draft.enabled ? 'ENABLED' : 'PAUSED'}
                </button>
              </div>

              {/* Primary Min People Control */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium text-[#f5f5f5]">Min people</span>
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      aria-label="Decrease min people"
                      onClick={() => {
                        setCfgDirty(true);
                        setDraft((d) => ({ ...d, min_people: Math.max(2, d.min_people - 1) }));
                      }}
                      className="flex h-6 w-6 items-center justify-center rounded-[3px] border border-[#262626] bg-[#111111] text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222]"
                    >
                      <Minus className="h-3 w-3" />
                    </button>
                    <input
                      type="number"
                      aria-label="Minimum people for anomaly"
                      min={2}
                      max={100}
                      value={draft.min_people}
                      onChange={(e) => {
                        const raw = Number(e.target.value);
                        if (Number.isNaN(raw)) return;
                        setCfgDirty(true);
                        setDraft((d) => ({ ...d, min_people: Math.max(2, Math.min(100, Math.round(raw))) }));
                      }}
                      className="h-6 w-12 rounded-[3px] border border-[#262626] bg-[#090909] text-center font-mono text-[12px] font-semibold tabular-nums text-[#f5f5f5] outline-none focus:border-[#525252]"
                    />
                    <button
                      type="button"
                      aria-label="Increase min people"
                      onClick={() => {
                        setCfgDirty(true);
                        setDraft((d) => ({ ...d, min_people: Math.min(100, d.min_people + 1) }));
                      }}
                      className="flex h-6 w-6 items-center justify-center rounded-[3px] border border-[#262626] bg-[#111111] text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222]"
                    >
                      <Plus className="h-3 w-3" />
                    </button>
                  </div>
                </div>

                <input
                  type="range"
                  aria-label="Minimum people slider"
                  min={2}
                  max={50}
                  step={1}
                  value={Math.min(50, draft.min_people)}
                  onChange={(e) => {
                    setCfgDirty(true);
                    setDraft((d) => ({ ...d, min_people: Number(e.target.value) }));
                  }}
                  className="w-full"
                />

                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1">
                    {MIN_PEOPLE_PRESETS.map((n) => (
                      <button
                        key={n}
                        type="button"
                        onClick={() => {
                          setCfgDirty(true);
                          setDraft((d) => ({ ...d, min_people: n }));
                        }}
                        className={`rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                          draft.min_people === n
                            ? 'border-[#f5f5f5] bg-[#f5f5f5] font-semibold text-[#090909]'
                            : 'border-[#262626] bg-[#111111] text-[#b5b5b5] hover:border-[#3f3f3f] hover:bg-[#222222] hover:text-[#f5f5f5]'
                        }`}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                  <button
                    type="button"
                    disabled={anomalyConfigBusy}
                    onClick={() => void handleApplyAnomalyCfg()}
                    className="rounded-[3px] bg-[#f5f5f5] px-3 py-1 text-[10.5px] font-semibold text-[#090909] hover:bg-white disabled:opacity-40"
                  >
                    {anomalyConfigBusy ? 'Sending...' : 'Apply'}
                  </button>
                </div>
              </div>

              {/* Collapsible Advanced Timing & Overlay Controls */}
              <div className="border-t border-[#262626] pt-2">
                <button
                  type="button"
                  onClick={() => setShowAdvancedCfg((v) => !v)}
                  className="inline-flex w-full items-center justify-between font-mono text-[9.5px] uppercase tracking-[0.08em] text-[#858585] hover:text-[#f5f5f5]"
                >
                  <span>Timing & Overlay Options</span>
                  {showAdvancedCfg ? (
                    <ChevronDown className="h-3 w-3" />
                  ) : (
                    <ChevronRight className="h-3 w-3" />
                  )}
                </button>

                {showAdvancedCfg && (
                  <div className="mt-2.5 space-y-2.5">
                    <div className="grid grid-cols-3 gap-2">
                      <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                        <span>PERSIST (s)</span>
                        <input
                          type="number"
                          min={0}
                          step={0.5}
                          value={draft.persist_s}
                          onChange={(e) => {
                            setCfgDirty(true);
                            setDraft((d) => ({ ...d, persist_s: Math.max(0, Number(e.target.value)) }));
                          }}
                          className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] text-[#f5f5f5] outline-none focus:border-[#525252]"
                        />
                      </label>
                      <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                        <span>HOLD (s)</span>
                        <input
                          type="number"
                          min={0}
                          step={0.5}
                          value={draft.hold_s}
                          onChange={(e) => {
                            setCfgDirty(true);
                            setDraft((d) => ({ ...d, hold_s: Math.max(0, Number(e.target.value)) }));
                          }}
                          className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] text-[#f5f5f5] outline-none focus:border-[#525252]"
                        />
                      </label>
                      <label className="flex flex-col gap-1 font-mono text-[9.5px] text-[#858585]">
                        <span>EXPAND</span>
                        <input
                          type="number"
                          min={0.5}
                          step={0.1}
                          value={draft.box_expand}
                          onChange={(e) => {
                            setCfgDirty(true);
                            setDraft((d) => ({ ...d, box_expand: Math.max(0.5, Number(e.target.value)) }));
                          }}
                          className="h-6 rounded-[3px] border border-[#262626] bg-[#090909] px-1.5 text-[11px] text-[#f5f5f5] outline-none focus:border-[#525252]"
                        />
                      </label>
                    </div>

                    <div className="flex items-center justify-between">
                      <span className="font-mono text-[9.5px] uppercase text-[#858585]">
                        Box Color (BGR)
                      </span>
                      <div className="flex items-center gap-1.5">
                        {BGR_COLOR_PRESETS.map((preset) => {
                          const active = sameBgr(draft.color_bgr, preset.bgr);
                          return (
                            <button
                              key={preset.label}
                              type="button"
                              title={`${preset.label} [${preset.bgr.join(',')}]`}
                              onClick={() => {
                                setCfgDirty(true);
                                setDraft((d) => ({ ...d, color_bgr: [...preset.bgr] as [number, number, number] }));
                              }}
                              className={`h-4 w-4 rounded-full border transition ${
                                active
                                  ? 'scale-110 border-[#ffffff] ring-1 ring-white/50'
                                  : 'border-[#3f3f3f] opacity-80 hover:opacity-100'
                              }`}
                              style={{ backgroundColor: preset.hex }}
                            />
                          );
                        })}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {anomalyConfigFeedback && (
                <div className="truncate rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 font-mono text-[10px] text-[#f5f5f5]">
                  {anomalyConfigFeedback}
                </div>
              )}
            </section>

            {/* Anomaly Event Feed */}
            <div className="space-y-2 border-t border-[#262626] pt-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[9.5px] uppercase tracking-[0.08em] text-[#858585]">
                  Event Feed
                </span>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={anomalies.length === 0}
                    onClick={() => void onClearAnomalies()}
                    title="Clear all saved anomaly pins for this session"
                    className="rounded-[3px] border border-[#262626] bg-transparent px-2 py-0.5 font-mono text-[9.5px] text-[#858585] hover:border-[#3f3f3f] hover:text-[#f5f5f5] disabled:opacity-35"
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    onClick={() => setHighOnly((v) => !v)}
                    className={`rounded-[3px] border px-2 py-0.5 font-mono text-[9.5px] ${
                      highOnly
                        ? 'border-[#525252] bg-[#222222] text-[#ffffff]'
                        : 'border-[#262626] bg-transparent text-[#b5b5b5] hover:border-[#3f3f3f] hover:text-[#f5f5f5]'
                    }`}
                  >
                    {highOnly ? 'HIGH RISK ONLY' : 'ALL DETECTIONS'}
                  </button>
                </div>
              </div>

              {visibleAnomalies.length === 0 ? (
                <div className="rounded-[4px] border border-[#262626] bg-[#090909] py-8 text-center font-mono text-[10.5px] text-[#858585]">
                  No detections in current filter.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {visibleAnomalies.map((a) => {
                    const isHigh =
                      a.risk_level.toLowerCase() === 'high' || /crowd|stampede/i.test(a.classification);
                    const noGps = Math.abs(a.lat) < 0.001 && Math.abs(a.lon) < 0.001;
                    return (
                      <button
                        key={a.id}
                        type="button"
                        onClick={() => onSelectAnomaly({ lat: a.lat, lon: a.lon })}
                        className="flex w-full items-stretch overflow-hidden rounded-[4px] border border-[#262626] bg-[#181818] text-left hover:border-[#3f3f3f] hover:bg-[#222222]"
                      >
                        <span
                          className={`w-0.5 shrink-0 ${isHigh ? 'bg-[#ffffff]' : 'bg-[#525252]'}`}
                        />
                        <div className="flex min-w-0 flex-1 items-center justify-between gap-2.5 p-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5">
                              <span className="truncate font-medium text-[#f5f5f5]">
                                {a.classification}
                              </span>
                              {a.group_id != null && (
                                <span className="shrink-0 rounded-[2px] border border-[#262626] bg-[#090909] px-1 font-mono text-[9px] text-[#b5b5b5]">
                                  G#{a.group_id}
                                </span>
                              )}
                            </div>
                            <div className="mt-0.5 font-mono text-[10px] tabular-nums text-[#858585]">
                              {a.person_count} pax
                              {a.duration_s != null ? ` · ${a.duration_s.toFixed(1)}s` : ''} · AR{' '}
                              {a.aspect_ratio.toFixed(2)} · {a.density.toFixed(2)}/m²
                              {noGps ? ' · NO GPS' : ''}
                            </div>
                          </div>
                          {a.snapshot_url && (
                            <img
                              src={a.snapshot_url}
                              alt="Anomaly"
                              onError={(e) => {
                                e.currentTarget.style.display = 'none';
                              }}
                              className="h-9 w-12 shrink-0 rounded-[3px] border border-[#262626] object-cover"
                            />
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          </div>
        )}

        {tab === 'slam' && (
          <div className="space-y-3.5 font-mono tabular-nums">
            <div className="space-y-2 rounded-[4px] border border-[#262626] bg-[#181818] p-2.5">
              {gpsCutoffTsNs !== null && (
                <div className="rounded-[3px] border border-[#525252] bg-[#222222] px-2 py-1 text-[9.5px] font-medium tracking-wider text-[#ffffff]">
                  GPS CUTOFF ACTIVE — ORB-SLAM3 DEAD-RECKONING
                </div>
              )}
              <button
                type="button"
                disabled={cutoffBusy}
                onClick={onToggleGpsCutoff}
                className={`inline-flex w-full items-center justify-center gap-1.5 rounded-[4px] border py-2 text-[10.5px] font-medium disabled:opacity-40 ${
                  gpsCutoffTsNs !== null
                    ? 'border-[#f5f5f5] bg-[#f5f5f5] text-[#090909] hover:bg-white'
                    : 'border-[#262626] bg-[#111111] text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222]'
                }`}
              >
                <Satellite className="h-3.5 w-3.5" />
                {gpsCutoffTsNs !== null ? 'RESTORE GPS TRACKING' : 'SIMULATE GPS CUTOFF'}
              </button>
              {gpsCutoffTsNs !== null && (
                <button
                  type="button"
                  onClick={onToggleGhostGps}
                  className={`inline-flex w-full items-center justify-center gap-1.5 rounded-[3px] border py-1.5 text-[10px] font-medium ${
                    showGhostGps
                      ? 'border-[#525252] bg-[#222222] text-[#ffffff]'
                      : 'border-[#262626] bg-[#090909] text-[#858585] hover:border-[#3f3f3f] hover:text-[#f5f5f5]'
                  }`}
                >
                  {showGhostGps ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                  {showGhostGps ? 'HIDE GHOST GPS' : 'SHOW GHOST GPS'}
                </button>
              )}
              <button
                type="button"
                disabled={slamResetBusy}
                onClick={() => void onResetSlamOrigin()}
                className="inline-flex w-full items-center justify-center gap-1.5 rounded-[4px] border border-[#262626] bg-[#111111] py-2 text-[10.5px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:opacity-40"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                {slamResetBusy ? 'RESETTING SLAM ORIGIN...' : 'RESET SLAM ORIGIN TO LIVE GPS'}
              </button>
              {slamOrigin && (
                <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 text-[9.5px] text-[#b5b5b5]">
                  LOCKED ORIGIN: {slamOrigin.lat.toFixed(6)}, {slamOrigin.lon.toFixed(6)} @{' '}
                  {slamOrigin.alt_m.toFixed(1)}m
                </div>
              )}
              {slamResetFeedback && (
                <div className="truncate rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 text-[9.5px] text-[#f5f5f5]">
                  {slamResetFeedback}
                </div>
              )}
            </div>

            <div className="grid grid-cols-2 divide-x divide-y divide-[#262626] overflow-hidden rounded-[4px] border border-[#262626] bg-[#090909]">
              <div className="p-2.5">
                <div className="text-[9.5px] tracking-wider text-[#858585]">ATE RMSE (Sim3)</div>
                <div className="mt-1 text-[15px] font-semibold text-[#ffffff]">
                  {ateRmseM !== null ? `${ateRmseM.toFixed(3)} m` : '--'}
                </div>
              </div>
              <div className="p-2.5">
                <div className="text-[9.5px] tracking-wider text-[#858585]">ALIGNED POSES</div>
                <div className="mt-1 text-[15px] font-semibold text-[#f5f5f5]">
                  {slamTrail.length}
                </div>
              </div>
              <div className="p-2.5">
                <div className="text-[9.5px] tracking-wider text-[#858585]">TRACKING STATE</div>
                <div className="mt-1 text-[13px] font-semibold text-[#f5f5f5]">
                  {latestSlam ? latestSlam.tracking_state : 'IDLE'}
                </div>
              </div>
              <div className="p-2.5">
                <div className="text-[9.5px] tracking-wider text-[#858585]">CLEAN CHUNKS</div>
                <div className="mt-1 text-[15px] font-semibold text-[#f5f5f5]">{chunksCount}</div>
              </div>
            </div>

            <div className="space-y-1.5 rounded-[4px] border border-[#262626] bg-[#181818] p-2.5 text-[10.5px]">
              <div className="flex items-center justify-between">
                <span className="text-[9.5px] tracking-wider text-[#858585]">START ORIGIN</span>
                <span className="text-[#b5b5b5]">
                  {startSlam ? `${startSlam.lat.toFixed(6)}, ${startSlam.lon.toFixed(6)}` : '--'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[9.5px] tracking-wider text-[#858585]">ESTIMATED POS</span>
                <span className="font-medium text-[#ffffff]">
                  {latestSlam ? `${latestSlam.lat.toFixed(6)}, ${latestSlam.lon.toFixed(6)}` : '--'}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[9.5px] tracking-wider text-[#858585]">EST. LAG</span>
                <span className="text-[#b5b5b5]">
                  {slamLagSec !== null ? `${slamLagSec.toFixed(1)} s` : '--'}
                </span>
              </div>
            </div>

            <div className="space-y-2 border-t border-[#262626] pt-3">
              <div className="flex items-center justify-between">
                <span className="text-[9.5px] font-medium tracking-[0.08em] text-[#b5b5b5]">
                  GPS VS. ORB-SLAM3 (1 Hz)
                </span>
                <button
                  type="button"
                  onClick={() => void loadComparison()}
                  title="Refresh 1 Hz comparison"
                  className="inline-flex items-center gap-1 rounded-[3px] border border-[#262626] bg-[#181818] px-1.5 py-0.5 text-[9px] text-[#b5b5b5] hover:border-[#3f3f3f] hover:bg-[#222222] hover:text-[#f5f5f5]"
                >
                  <RefreshCw className="h-2.5 w-2.5" /> Refresh
                </button>
              </div>

              <div className="grid grid-cols-2 gap-1.5 text-[10px]">
                <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1.5">
                  <div className="text-[9px] text-[#858585]">2D ATE RMSE</div>
                  <div className="mt-0.5 font-semibold text-[#ffffff]">
                    {comparison?.summary.ate_2d_rmse_m != null
                      ? `${comparison.summary.ate_2d_rmse_m.toFixed(2)} m`
                      : '--'}
                  </div>
                </div>
                <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1.5">
                  <div className="text-[9px] text-[#858585]">1s RPE RMSE</div>
                  <div className="mt-0.5 font-semibold text-[#f5f5f5]">
                    {comparison?.summary.rpe_1s_rmse_m != null
                      ? `${comparison.summary.rpe_1s_rmse_m.toFixed(2)} m`
                      : '--'}
                  </div>
                </div>
                <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1.5">
                  <div className="text-[9px] text-[#858585]">MEAN / MAX ERR</div>
                  <div className="mt-0.5 font-semibold text-[#f5f5f5]">
                    {comparison?.summary.mean_error_2d_m != null &&
                    comparison?.summary.max_error_2d_m != null
                      ? `${comparison.summary.mean_error_2d_m.toFixed(1)} / ${comparison.summary.max_error_2d_m.toFixed(1)}m`
                      : '--'}
                  </div>
                </div>
                <div className="rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1.5">
                  <div className="text-[9px] text-[#858585]">PAIRED SEC</div>
                  <div className="mt-0.5 font-semibold text-[#f5f5f5]">
                    {comparison ? `${comparison.summary.paired_seconds} s` : '--'}
                  </div>
                </div>
              </div>

              {comparison &&
                (comparison.summary.pre_cutoff_ate_2d_rmse_m != null ||
                  comparison.summary.post_cutoff_ate_2d_rmse_m != null) && (
                  <div className="flex items-center justify-between rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 text-[10px]">
                    <span className="text-[#858585]">
                      PRE CUT:{' '}
                      <span className="font-medium text-[#b5b5b5]">
                        {comparison.summary.pre_cutoff_ate_2d_rmse_m != null
                          ? `${comparison.summary.pre_cutoff_ate_2d_rmse_m.toFixed(2)}m`
                          : '--'}
                      </span>
                    </span>
                    <span className="text-[#858585]">
                      POST CUT:{' '}
                      <span className="font-medium text-[#ffffff]">
                        {comparison.summary.post_cutoff_ate_2d_rmse_m != null
                          ? `${comparison.summary.post_cutoff_ate_2d_rmse_m.toFixed(2)}m`
                          : '--'}
                      </span>
                    </span>
                  </div>
                )}

              {comparison && comparison.rows.length >= 2 && (() => {
                const pts = comparison.rows.slice(-120);
                const maxErr = Math.max(1, ...pts.map((r) => r.error_2d_m));
                const w = 310;
                const h = 44;
                const poly = pts
                  .map((r, i) => {
                    const x = (i / (pts.length - 1)) * w;
                    const y = h - (r.error_2d_m / maxErr) * (h - 6) - 3;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ');
                const cutIdx = pts.findIndex((r) => r.gps_cutoff_active);
                const cutX = cutIdx >= 0 ? (cutIdx / (pts.length - 1)) * w : -1;
                return (
                  <div className="rounded-[3px] border border-[#262626] bg-[#090909] p-1.5">
                    <div className="mb-1 flex justify-between text-[9px] text-[#858585]">
                      <span>2D Error (m) · last {pts.length}s</span>
                      <span>max {maxErr.toFixed(1)}m</span>
                    </div>
                    <svg viewBox={`0 0 ${w} ${h}`} className="h-11 w-full overflow-visible">
                      {cutX >= 0 && (
                        <line
                          x1={cutX}
                          y1={0}
                          x2={cutX}
                          y2={h}
                          stroke="#737373"
                          strokeWidth="1.2"
                          strokeDasharray="3 2"
                        />
                      )}
                      <polyline
                        fill="none"
                        stroke="#f5f5f5"
                        strokeWidth="1.8"
                        points={poly}
                      />
                    </svg>
                  </div>
                );
              })()}

              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  disabled={compBusy || !comparison || comparison.rows.length === 0}
                  onClick={() => void handleSaveReport()}
                  className="inline-flex items-center justify-center gap-1 rounded-[3px] border border-[#262626] bg-[#181818] py-1.5 text-[10px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:opacity-40"
                >
                  <Save className="h-3 w-3" /> Save NAS
                </button>
                <a
                  href={buildComparisonExportUrl(sessionId, 'csv')}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-[3px] border border-[#262626] bg-[#181818] py-1.5 text-[10px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222]"
                >
                  <Download className="h-3 w-3" /> CSV
                </a>
                <a
                  href={buildComparisonExportUrl(sessionId, 'json')}
                  download
                  className="inline-flex items-center justify-center gap-1 rounded-[3px] border border-[#262626] bg-[#181818] py-1.5 text-[10px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222]"
                >
                  <Download className="h-3 w-3" /> JSON
                </a>
              </div>

              {saveFeedback && (
                <div className="truncate rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 text-[10px] text-[#f5f5f5]">
                  {saveFeedback}
                </div>
              )}

              {comparison && comparison.rows.length > 0 && (
                <div className="max-h-36 overflow-y-auto rounded-[3px] border border-[#262626] bg-[#090909]">
                  <table className="w-full text-left text-[9px]">
                    <thead className="sticky top-0 bg-[#181818] text-[#858585]">
                      <tr>
                        <th className="px-1.5 py-1">t</th>
                        <th className="px-1.5 py-1">GPS (E,N)</th>
                        <th className="px-1.5 py-1">SLAM (E,N)</th>
                        <th className="px-1.5 py-1 text-right">Err</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1f1f1f]">
                      {comparison.rows
                        .slice(-30)
                        .reverse()
                        .map((r) => (
                          <tr key={r.elapsed_s} className={r.gps_cutoff_active ? 'bg-white/5' : ''}>
                            <td className="px-1.5 py-0.5 text-[#858585]">
                              {r.elapsed_s}s{r.gps_cutoff_active ? '*' : ''}
                            </td>
                            <td className="px-1.5 py-0.5 text-[#e5e5e5]">
                              {r.gps_east_m.toFixed(1)},{r.gps_north_m.toFixed(1)}
                            </td>
                            <td className="px-1.5 py-0.5 text-[#a3a3a3]">
                              {r.slam_east_m.toFixed(1)},{r.slam_north_m.toFixed(1)}
                            </td>
                            <td className="px-1.5 py-0.5 text-right text-[#ffffff]">
                              {r.error_2d_m.toFixed(2)}m
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              )}

              {savedReports.length > 0 && (
                <div className="space-y-1 border-t border-[#262626] pt-2">
                  <div className="text-[9px] text-[#858585]">
                    SAVED ON TRUENAS ({savedReports.length})
                  </div>
                  <div className="max-h-24 space-y-1 overflow-y-auto">
                    {savedReports.slice(0, 6).map((rep) => (
                      <a
                        key={rep.name}
                        href={rep.download_url}
                        download
                        className="flex items-center justify-between rounded-[3px] border border-[#262626] bg-[#181818] px-2 py-1 text-[9px] text-[#b5b5b5] hover:border-[#3f3f3f] hover:text-[#f5f5f5]"
                      >
                        <span className="truncate">{rep.name}</span>
                        <span className="ml-2 shrink-0 text-[#858585]">
                          {(rep.size_bytes / 1024).toFixed(1)} KB
                        </span>
                      </a>
                    ))}
                  </div>
                </div>
              )}
            </div>

            <div className="rounded-[4px] border border-[#262626] bg-[#090909] p-2.5 font-sans text-[11px] leading-relaxed text-[#858585]">
              Delayed ORB-SLAM3 worker (<code className="font-medium text-[#f5f5f5]">ara-proje-slam</code> Custom App) consumes lossless H.264
              chunks + JSONL sidecars keyed to original <code className="font-medium text-[#f5f5f5]">capture_ts_ns</code>.
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
