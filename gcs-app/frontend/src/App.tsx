import { useCallback, useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, Home, Pause } from 'lucide-react';
import {
  buildUiWsUrl,
  clearSessionAnomalies,
  fetchConfig,
  fetchSessionState,
  planMission,
  resetSlamOrigin,
  sendDroneCommand,
  setGpsCutoff,
  updateAnomalyConfig,
  updateGeofenceConfig,
  uploadMission,
} from './api';
import { AlertsPanel } from './components/AlertsPanel';
import { MissionMap } from './components/MissionMap';
import { TelemetryBar } from './components/TelemetryBar';
import { VideoPanel } from './components/VideoPanel';
import type {
  AnomalyConfig,
  AnomalyItem,
  CoveragePattern,
  DroneCommandAction,
  GeofenceConfig,
  LatLon,
  PlanMissionResponse,
  SlamOrigin,
  SlamPose,
  TelemetryPoint,
  WorkerStatus,
} from './types';

const DEFAULT_ANOMALY_CONFIG: AnomalyConfig = {
  enabled: true,
  min_people: 5,
  persist_s: 2.0,
  hold_s: 2.0,
  box_expand: 1.0,
  color_bgr: [235, 100, 30],
};

const DEFAULT_GEOFENCE_CONFIG: GeofenceConfig = {
  mode: 'drone',
  center_lat: 41.0255,
  center_lon: 28.8895,
  radius_m: 1500.0,
  max_altitude_m: 100.0,
};

// YTÜ Davutpaşa Orta Bahçe sample search polygon
const ORTA_BAHCE_PRESET: LatLon[] = [
  { lat: 41.02585, lon: 28.8891 },
  { lat: 41.02585, lon: 28.88995 },
  { lat: 41.0252, lon: 28.88995 },
  { lat: 41.0252, lon: 28.8891 },
];

export function App() {
  const [sessionId, setSessionId] = useState('demo-01');
  const [mapCenter, setMapCenter] = useState<[number, number]>([41.0255, 28.8895]);
  const [webrtcUrl, setWebrtcUrl] = useState('http://127.0.0.1:8889/drone/');
  const [wsConnected, setWsConnected] = useState(false);

  const [workerStatus, setWorkerStatus] = useState<WorkerStatus>({
    connected: false,
    worker: null,
  });
  const [telemetryTrail, setTelemetryTrail] = useState<TelemetryPoint[]>([]);
  const [slamTrail, setSlamTrail] = useState<SlamPose[]>([]);
  const [ateRmseM, setAteRmseM] = useState<number | null>(null);
  const [anomalies, setAnomalies] = useState<AnomalyItem[]>([]);
  const [chunksCount, setChunksCount] = useState(0);
  const [gpsCutoffTsNs, setGpsCutoffTsNs] = useState<number | null>(null);
  const [showGhostGps, setShowGhostGps] = useState(false);
  const [showAnomalies, setShowAnomalies] = useState(true);
  const [cutoffBusy, setCutoffBusy] = useState(false);
  const [slamOrigin, setSlamOrigin] = useState<SlamOrigin | null>(null);
  const [slamResetBusy, setSlamResetBusy] = useState(false);
  const [slamResetFeedback, setSlamResetFeedback] = useState<string | null>(null);

  const [drawMode, setDrawMode] = useState(false);
  const [focusTarget, setFocusTarget] = useState<LatLon | null>(null);
  const [polygon, setPolygon] = useState<LatLon[]>([]);
  const [pattern, setPattern] = useState<CoveragePattern>('boustrophedon');
  const [minAltitudeM, setMinAltitudeM] = useState(5);
  const [maxAltitudeM, setMaxAltitudeM] = useState(100);
  const [altitudeM, setAltitudeM] = useState(10.0);
  const [spacingMode, setSpacingMode] = useState<'manual' | 'auto'>('manual');
  const [lineSpacingM, setLineSpacingM] = useState(6.0);
  const [hfovDeg, setHfovDeg] = useState(78);
  const [overlapPct, setOverlapPct] = useState(30);
  const [showSwathBand, setShowSwathBand] = useState(true);
  const [plannedMission, setPlannedMission] = useState<PlanMissionResponse | null>(null);
  const [planningBusy, setPlanningBusy] = useState(false);
  const [uploadingBusy, setUploadingBusy] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState<string | null>(null);
  const [commandBusy, setCommandBusy] = useState(false);
  const [commandFeedback, setCommandFeedback] = useState<string | null>(null);
  const [anomalyConfig, setAnomalyConfig] = useState<AnomalyConfig>(DEFAULT_ANOMALY_CONFIG);
  const [anomalyConfigBusy, setAnomalyConfigBusy] = useState(false);
  const [anomalyConfigFeedback, setAnomalyConfigFeedback] = useState<string | null>(null);
  const [geofenceConfig, setGeofenceConfig] = useState<GeofenceConfig>(DEFAULT_GEOFENCE_CONFIG);
  const [geofenceConfigBusy, setGeofenceConfigBusy] = useState(false);
  const [geofenceConfigFeedback, setGeofenceConfigFeedback] = useState<string | null>(null);
  const slamQueueRef = useRef<SlamPose[]>([]);
  const displayedSlamMaxTsRef = useRef<number>(0);
  const trailClearTsNsRef = useRef<number | null>(null);
  const sessionIdRef = useRef(sessionId);
  sessionIdRef.current = sessionId;
  const planSeqRef = useRef(0);
  const hasPlannedRef = useRef(false);

  // Smoothly drain incoming SLAM poses at 25 Hz so the amber ORB-SLAM3 chevron glides continuously
  useEffect(() => {
    const timer = window.setInterval(() => {
      const q = slamQueueRef.current;
      if (q.length === 0) return;
      const step = q.length > 200 ? 4 : q.length > 80 ? 2 : 1;
      const batch = q.splice(0, step);
      const newestTs = batch[batch.length - 1].capture_ts_ns;
      if (newestTs > displayedSlamMaxTsRef.current) {
        displayedSlamMaxTsRef.current = newestTs;
      }
      setSlamTrail((prev) => [...prev.slice(-(4000 - batch.length)), ...batch]);
    }, 40);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetchConfig()
      .then((cfg) => {
        if (cancelled) return;
        setWebrtcUrl(cfg.mediamtxWebrtcUrl);
        setMapCenter(cfg.defaultCenter);
        setMinAltitudeM(cfg.minAltitudeM ?? 5);
        setMaxAltitudeM(cfg.maxAltitudeM ?? 100);
        setAltitudeM((prev) => Math.min(cfg.maxAltitudeM ?? 100, Math.max(cfg.minAltitudeM ?? 5, prev)));
        setSessionId(cfg.activeSession || 'demo-01');
        return fetchSessionState(cfg.activeSession || 'demo-01');
      })
      .then((state) => {
        if (cancelled || !state) return;
        setWorkerStatus(state.worker);
        if (state.worker.anomaly_config) {
          setAnomalyConfig(state.worker.anomaly_config);
        }
        if (state.worker.geofence_config) {
          setGeofenceConfig(state.worker.geofence_config);
        }
        setTelemetryTrail(state.telemetry);
        setAnomalies(state.anomalies);
        setSlamTrail(state.slam_poses);
        displayedSlamMaxTsRef.current =
          state.slam_poses.length > 0
            ? state.slam_poses[state.slam_poses.length - 1].capture_ts_ns
            : 0;
        setAteRmseM(state.ate_rmse_m);
        setChunksCount(state.chunks.length);
        setGpsCutoffTsNs(state.gps_cutoff_ts_ns ?? null);
        setSlamOrigin(state.slam_origin ?? null);
      })
      .catch(() => {
        // Initial load retries over WebSocket
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let closedByEffect = false;
    let reconnectTimer: number | undefined;
    let socket: WebSocket | null = null;

    const connect = () => {
      socket = new WebSocket(buildUiWsUrl());
      socket.onopen = () => setWsConnected(true);
      socket.onclose = () => {
        setWsConnected(false);
        if (!closedByEffect) {
          reconnectTimer = window.setTimeout(connect, 2000);
        }
      };
      socket.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === 'worker_status') {
            setWorkerStatus({
              connected: Boolean(msg.connected),
              worker: msg.worker || null,
              anomaly_config: msg.anomaly_config,
              geofence_config: msg.geofence_config,
            });
            if (msg.anomaly_config) {
              setAnomalyConfig(msg.anomaly_config as AnomalyConfig);
            }
            if (msg.geofence_config) {
              setGeofenceConfig(msg.geofence_config as GeofenceConfig);
            }
          } else if (msg.type === 'telemetry' && msg.data) {
            setTelemetryTrail((prev) => [...prev.slice(-299), msg.data as TelemetryPoint]);
          } else if (msg.type === 'anomaly' && msg.data) {
            const incoming = msg.data as AnomalyItem;
            setAnomalies((prev) => {
              const filtered = prev.filter((item) => item.id !== incoming.id);
              return [incoming, ...filtered].slice(0, 100);
            });
          } else if (msg.type === 'anomalies_cleared') {
            if (!msg.session_id || msg.session_id === sessionIdRef.current) {
              setAnomalies([]);
            }
          } else if (msg.type === 'slam_reset') {
            if (!msg.session_id || msg.session_id === sessionIdRef.current) {
              slamQueueRef.current = [];
              displayedSlamMaxTsRef.current = 0;
              trailClearTsNsRef.current = msg.slam_origin?.reset_ts_ns ?? Date.now() * 1_000_000;
              setSlamTrail([]);
              setAteRmseM(null);
              if (msg.slam_origin) {
                setSlamOrigin(msg.slam_origin as SlamOrigin);
              }
            }
          } else if (msg.type === 'slam_poses') {
            if (msg.session_id && msg.session_id !== sessionIdRef.current) {
              return;
            }
            if (Array.isArray(msg.poses)) {
              const clearTs = trailClearTsNsRef.current;
              const incoming =
                clearTs !== null
                  ? (msg.poses as SlamPose[]).filter((p) => p.capture_ts_ns > clearTs)
                  : (msg.poses as SlamPose[]);
              if (msg.replace === true) {
                const lastShownTs = displayedSlamMaxTsRef.current;
                if (lastShownTs > 0) {
                  const prefix = incoming.filter((p) => p.capture_ts_ns <= lastShownTs);
                  const fresh = incoming.filter((p) => p.capture_ts_ns > lastShownTs);
                  setSlamTrail(prefix);
                  slamQueueRef.current = fresh;
                } else if (incoming.length <= 120) {
                  setSlamTrail([]);
                  slamQueueRef.current = incoming;
                } else {
                  const head = incoming.slice(0, -60);
                  const tail = incoming.slice(-60);
                  setSlamTrail(head);
                  displayedSlamMaxTsRef.current = head[head.length - 1].capture_ts_ns;
                  slamQueueRef.current = tail;
                }
              } else if (incoming.length > 0) {
                slamQueueRef.current.push(...incoming);
                if (slamQueueRef.current.length > 1000) {
                  slamQueueRef.current = slamQueueRef.current.slice(-1000);
                }
              }
            }
            if (typeof msg.ate_rmse_m === 'number') {
              setAteRmseM(msg.ate_rmse_m);
            }
          } else if (msg.type === 'gps_cutoff') {
            if (!msg.session_id || msg.session_id === sessionIdRef.current) {
              setGpsCutoffTsNs(msg.gps_cutoff_ts_ns ?? null);
            }
          } else if (msg.type === 'chunk_received' && typeof msg.chunks_count === 'number') {
            setChunksCount(msg.chunks_count);
          } else if (msg.type === 'mission_status') {
            setUploadFeedback(
              `Mission ${msg.mission_id}: ${msg.status}${msg.reason ? ` (${msg.reason})` : ''}`
            );
          } else if (msg.type === 'drone_command_status') {
            const label = String(msg.action || '').toUpperCase();
            setCommandFeedback(
              `${label} ${msg.ok ? 'ACK' : msg.status}: ${msg.reason || ''}`.trim()
            );
          } else if (msg.type === 'anomaly_config_status') {
            if (msg.config) {
              setAnomalyConfig(msg.config as AnomalyConfig);
            }
            setAnomalyConfigFeedback(
              `${msg.ok ? 'ACK' : msg.status}: ${msg.reason || (msg.ok ? 'Updated' : 'rejected')}`
            );
          } else if (msg.type === 'geofence_config_status') {
            if (msg.config) {
              setGeofenceConfig(msg.config as GeofenceConfig);
            }
            setGeofenceConfigFeedback(
              `${msg.ok ? 'ACK' : msg.status}: ${msg.reason || (msg.ok ? 'Updated' : 'rejected')}`
            );
          }
        } catch {
          // Ignore malformed WS message
        }
      };
    };

    connect();
    return () => {
      closedByEffect = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      socket?.close();
    };
  }, []);

  const handleAddVertex = useCallback((pt: LatLon) => {
    setPolygon((prev) => [...prev, pt]);
    setPlannedMission(null);
  }, []);

  const runPlanRequest = useCallback(
    async (silent: boolean) => {
      if (polygon.length < 3) return;
      const reqId = ++planSeqRef.current;
      if (!silent) {
        setPlanningBusy(true);
        setUploadFeedback(null);
      }
      try {
        const plan = await planMission({
          polygon,
          pattern,
          altitude_m: altitudeM,
          overlap_pct: overlapPct,
          hfov_deg: hfovDeg,
          line_spacing_m: spacingMode === 'manual' ? lineSpacingM : null,
        });
        if (reqId !== planSeqRef.current) return;
        hasPlannedRef.current = true;
        setPlannedMission(plan);
        if (!silent) setDrawMode(false);
      } catch (err) {
        if (!silent && reqId === planSeqRef.current) {
          setUploadFeedback(`Plan failed: ${err instanceof Error ? err.message : String(err)}`);
        }
      } finally {
        if (!silent && reqId === planSeqRef.current) {
          setPlanningBusy(false);
        }
      }
    },
    [polygon, pattern, altitudeM, overlapPct, hfovDeg, spacingMode, lineSpacingM]
  );

  // Debounced live route preview after the first plan exists
  useEffect(() => {
    if (!hasPlannedRef.current || polygon.length < 3) return;
    const timer = window.setTimeout(() => {
      void runPlanRequest(true);
    }, 220);
    return () => window.clearTimeout(timer);
  }, [runPlanRequest, polygon.length]);

  const handlePlanMission = async () => {
    await runPlanRequest(false);
  };

  const handleToggleGpsCutoff = async () => {
    setCutoffBusy(true);
    try {
      const latestTs =
        telemetryTrail.length > 0 ? telemetryTrail[telemetryTrail.length - 1].capture_ts_ns : null;
      const enable = gpsCutoffTsNs === null;
      const res = await setGpsCutoff(sessionId, enable, latestTs);
      setGpsCutoffTsNs(res.gps_cutoff_ts_ns ?? null);
    } catch (err) {
      setCommandFeedback(
        `GPS cutoff error: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setCutoffBusy(false);
    }
  };

  const handleUploadMission = async () => {
    if (!plannedMission) return;
    setUploadingBusy(true);
    try {
      const res = await uploadMission(plannedMission.mission_id);
      setUploadFeedback(
        res.ok
          ? `Uploaded ${res.waypoint_count ?? plannedMission.waypoints.length} WPs (${res.reason || 'ACK'})`
          : `Upload ${res.status}: ${res.reason || res.error || 'rejected'}`
      );
    } catch (err) {
      setUploadFeedback(`Upload error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setUploadingBusy(false);
    }
  };

  const handleDroneCommand = async (action: DroneCommandAction) => {
    setCommandBusy(true);
    try {
      const res = await sendDroneCommand(action);
      const label = action.toUpperCase();
      setCommandFeedback(
        res.ok
          ? `${label}: ${res.reason || 'ACK'}`
          : `${label} ${res.status}: ${res.reason || res.error || 'rejected'}`
      );
    } catch (err) {
      setCommandFeedback(
        `${action.toUpperCase()} error: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setCommandBusy(false);
    }
  };

  const handleUpdateAnomalyConfig = async (patch: Partial<AnomalyConfig>) => {
    setAnomalyConfigBusy(true);
    try {
      const res = await updateAnomalyConfig(patch);
      if (res.config) {
        setAnomalyConfig(res.config);
      }
      setAnomalyConfigFeedback(
        res.ok
          ? res.reason || 'Updated anomaly config'
          : `${res.status}: ${res.reason || res.error || 'rejected'}`
      );
    } catch (err) {
      setAnomalyConfigFeedback(
        `Error: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setAnomalyConfigBusy(false);
    }
  };

  const handleUpdateGeofenceConfig = async (patch: Partial<GeofenceConfig>) => {
    setGeofenceConfigBusy(true);
    try {
      const res = await updateGeofenceConfig(patch);
      if (res.config) {
        setGeofenceConfig(res.config);
      }
      setGeofenceConfigFeedback(
        res.ok
          ? res.reason || 'Updated geofence config'
          : `${res.status}: ${res.reason || res.error || 'rejected'}`
      );
    } catch (err) {
      setGeofenceConfigFeedback(
        `Error: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setGeofenceConfigBusy(false);
    }
  };

  const handleClearTrails = useCallback(() => {
    slamQueueRef.current = [];
    const maxTelTs =
      telemetryTrail.length > 0 ? telemetryTrail[telemetryTrail.length - 1].capture_ts_ns : 0;
    const maxSlamTs = slamTrail.length > 0 ? slamTrail[slamTrail.length - 1].capture_ts_ns : 0;
    const cutoff = Math.max(maxTelTs, maxSlamTs);
    trailClearTsNsRef.current = cutoff > 0 ? cutoff : Date.now() * 1_000_000;
    displayedSlamMaxTsRef.current = 0;
    setTelemetryTrail((prev) => (prev.length > 0 ? [prev[prev.length - 1]] : []));
    setSlamTrail([]);
  }, [telemetryTrail, slamTrail]);

  const handleResetSlamOrigin = async () => {
    setSlamResetBusy(true);
    setSlamResetFeedback(null);
    try {
      const res = await resetSlamOrigin(sessionId);
      setSlamOrigin(res.slam_origin);
      slamQueueRef.current = [];
      displayedSlamMaxTsRef.current = 0;
      trailClearTsNsRef.current = res.slam_origin.reset_ts_ns;
      setSlamTrail([]);
      setAteRmseM(null);
      setSlamResetFeedback(
        `Origin locked: ${res.slam_origin.lat.toFixed(6)}, ${res.slam_origin.lon.toFixed(6)} @ ${res.slam_origin.alt_m.toFixed(1)}m`
      );
    } catch (err) {
      setSlamResetFeedback(
        `Reset error: ${err instanceof Error ? err.message : String(err)}`
      );
    } finally {
      setSlamResetBusy(false);
    }
  };

  const handleClearAnomalies = async () => {
    try {
      await clearSessionAnomalies(sessionId);
      setAnomalies([]);
    } catch (err) {
      setCommandFeedback(
        `Clear pins error: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  };

  const latestTelemetry =
    telemetryTrail.length > 0 ? telemetryTrail[telemetryTrail.length - 1] : null;

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#090909] text-[#f5f5f5]">
      <TelemetryBar
        wsConnected={wsConnected}
        workerStatus={workerStatus}
        latestTelemetry={latestTelemetry}
        ateRmseM={ateRmseM}
        chunksCount={chunksCount}
        sessionId={sessionId}
      />

      <main className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <div className="relative min-h-[360px] flex-1 bg-[#090909]">
          <MissionMap
            center={mapCenter}
            polygon={polygon}
            waypoints={plannedMission?.waypoints || []}
            telemetryTrail={telemetryTrail}
            slamTrail={slamTrail}
            anomalies={anomalies}
            drawMode={drawMode}
            focusTarget={focusTarget}
            gpsCutoffTsNs={gpsCutoffTsNs}
            showGhostGps={showGhostGps}
            showAnomalies={showAnomalies}
            cutoffBusy={cutoffBusy}
            slamResetBusy={slamResetBusy}
            swathWidthM={plannedMission?.swath_width_m ?? 0}
            showSwathBand={showSwathBand}
            onToggleDrawMode={() => setDrawMode((d) => !d)}
            onToggleGpsCutoff={handleToggleGpsCutoff}
            onToggleGhostGps={() => setShowGhostGps((v) => !v)}
            onToggleAnomalies={() => setShowAnomalies((v) => !v)}
            onAddVertex={handleAddVertex}
            onUndoVertex={() => {
              setPolygon((prev) => {
                const next = prev.slice(0, -1);
                if (next.length < 3) {
                  hasPlannedRef.current = false;
                  setPlannedMission(null);
                }
                return next;
              });
            }}
            onClearPolygon={() => {
              hasPlannedRef.current = false;
              setPolygon([]);
              setPlannedMission(null);
            }}
            onLoadPreset={() => {
              setPolygon(ORTA_BAHCE_PRESET);
              if (!hasPlannedRef.current) setPlannedMission(null);
            }}
            onClearTrails={handleClearTrails}
            onResetSlamOrigin={handleResetSlamOrigin}
          />
        </div>

        <aside className="flex min-h-0 w-full shrink-0 flex-col border-t border-[#262626] bg-[#111111] lg:w-[400px] lg:border-t-0 lg:border-l">
          <VideoPanel webrtcUrl={webrtcUrl} />

          {/* Flight Override Bar */}
          <div className="shrink-0 border-b border-[#262626] bg-[#111111] px-3 py-2.5">
            <div className="mb-1.5 flex items-center justify-between font-mono text-[9.5px]">
              <span className="tracking-[0.08em] text-[#858585]">FLIGHT OVERRIDE</span>
              <span className="text-[#b5b5b5]">{latestTelemetry ? latestTelemetry.mode : 'NO TELEM'}</span>
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <button
                type="button"
                disabled={commandBusy}
                onClick={() => handleDroneCommand('hold')}
                title="Hold current UAV position (LOITER)"
                className="inline-flex items-center justify-center gap-1.5 rounded-[4px] border border-[#262626] bg-[#181818] py-1.5 text-[11px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Pause className="h-3 w-3 text-[#b5b5b5]" /> HOLD
              </button>
              <button
                type="button"
                disabled={commandBusy}
                onClick={() => handleDroneCommand('rtl')}
                title="Abort route and Return To Launch (RTL)"
                className="inline-flex items-center justify-center gap-1.5 rounded-[4px] border border-[#262626] bg-[#181818] py-1.5 text-[11px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Home className="h-3 w-3 text-[#b5b5b5]" /> RTL
              </button>
              <button
                type="button"
                disabled={commandBusy}
                onClick={() => handleDroneCommand('land')}
                title="Abort route and land immediately"
                className="inline-flex items-center justify-center gap-1.5 rounded-[4px] border border-[#262626] bg-[#181818] py-1.5 text-[11px] font-medium text-[#f5f5f5] hover:border-[#3f3f3f] hover:bg-[#222222] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ArrowDownToLine className="h-3 w-3 text-[#b5b5b5]" /> LAND
              </button>
            </div>
            {commandFeedback && (
              <div className="mt-1.5 truncate rounded-[3px] border border-[#262626] bg-[#090909] px-2 py-1 font-mono text-[10px] text-[#f5f5f5]">
                {commandFeedback}
              </div>
            )}
          </div>

          <AlertsPanel
            sessionId={sessionId}
            polygonCount={polygon.length}
            pattern={pattern}
            minAltitudeM={minAltitudeM}
            maxAltitudeM={maxAltitudeM}
            altitudeM={altitudeM}
            spacingMode={spacingMode}
            lineSpacingM={lineSpacingM}
            hfovDeg={hfovDeg}
            overlapPct={overlapPct}
            showSwathBand={showSwathBand}
            plannedMission={plannedMission}
            uploadFeedback={uploadFeedback}
            planningBusy={planningBusy}
            uploadingBusy={uploadingBusy}
            anomalies={anomalies}
            anomalyConfig={anomalyConfig}
            anomalyConfigBusy={anomalyConfigBusy}
            anomalyConfigFeedback={anomalyConfigFeedback}
            geofenceConfig={geofenceConfig}
            geofenceConfigBusy={geofenceConfigBusy}
            geofenceConfigFeedback={geofenceConfigFeedback}
            workerConnected={workerStatus.connected}
            slamTrail={slamTrail}
            ateRmseM={ateRmseM}
            chunksCount={chunksCount}
            gpsCutoffTsNs={gpsCutoffTsNs}
            showGhostGps={showGhostGps}
            cutoffBusy={cutoffBusy}
            slamOrigin={slamOrigin}
            slamResetBusy={slamResetBusy}
            slamResetFeedback={slamResetFeedback}
            onPatternChange={setPattern}
            onAltitudeChange={setAltitudeM}
            onSpacingModeChange={setSpacingMode}
            onLineSpacingChange={setLineSpacingM}
            onHfovChange={setHfovDeg}
            onOverlapChange={setOverlapPct}
            onToggleSwathBand={() => setShowSwathBand((v) => !v)}
            onToggleGpsCutoff={handleToggleGpsCutoff}
            onToggleGhostGps={() => setShowGhostGps((v) => !v)}
            onPlanMission={handlePlanMission}
            onUploadMission={handleUploadMission}
            onUpdateAnomalyConfig={handleUpdateAnomalyConfig}
            onUpdateGeofenceConfig={handleUpdateGeofenceConfig}
            onResetSlamOrigin={handleResetSlamOrigin}
            onClearAnomalies={handleClearAnomalies}
            onSelectAnomaly={(pt) => {
              if (Math.abs(pt.lat) < 0.001 && Math.abs(pt.lon) < 0.001) return;
              setFocusTarget({ ...pt });
            }}
          />
        </aside>
      </main>
    </div>
  );
}

export default App;
