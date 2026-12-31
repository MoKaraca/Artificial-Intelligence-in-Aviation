import { useEffect, useRef } from 'react';
import L from 'leaflet';
import { Crosshair, Eraser, Eye, EyeOff, MapPin, Pencil, RotateCcw, Satellite, Trash2 } from 'lucide-react';
import type { AnomalyItem, LatLon, SlamPose, TelemetryPoint, Waypoint } from '../types';

interface MissionMapProps {
  center: [number, number];
  polygon: LatLon[];
  waypoints: Waypoint[];
  telemetryTrail: TelemetryPoint[];
  slamTrail: SlamPose[];
  anomalies: AnomalyItem[];
  drawMode: boolean;
  focusTarget: LatLon | null;
  gpsCutoffTsNs: number | null;
  showGhostGps: boolean;
  showAnomalies: boolean;
  cutoffBusy: boolean;
  slamResetBusy: boolean;
  swathWidthM: number;
  showSwathBand: boolean;
  onToggleDrawMode: () => void;
  onToggleGpsCutoff: () => void;
  onToggleGhostGps: () => void;
  onToggleAnomalies: () => void;
  onAddVertex: (pt: LatLon) => void;
  onUndoVertex: () => void;
  onClearPolygon: () => void;
  onLoadPreset: () => void;
  onClearTrails: () => void;
  onResetSlamOrigin: () => void;
}

const EARTH_RADIUS_M = 6_378_137.0;

function segmentSwathQuad(p1: LatLon, p2: LatLon, swathWidthM: number): [number, number][] | null {
  const refLat = (p1.lat + p2.lat) * 0.5;
  const refLon = (p1.lon + p2.lon) * 0.5;
  const cosLat = Math.max(1e-6, Math.cos((refLat * Math.PI) / 180));
  const toEnu = (p: LatLon): [number, number] => [
    ((p.lon - refLon) * Math.PI * EARTH_RADIUS_M * cosLat) / 180,
    ((p.lat - refLat) * Math.PI * EARTH_RADIUS_M) / 180,
  ];
  const toLatLon = (x: number, y: number): [number, number] => [
    refLat + (y / EARTH_RADIUS_M) * (180 / Math.PI),
    refLon + (x / (EARTH_RADIUS_M * cosLat)) * (180 / Math.PI),
  ];
  const [x1, y1] = toEnu(p1);
  const [x2, y2] = toEnu(p2);
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (len < 1e-3) return null;
  const half = swathWidthM * 0.5;
  const nx = (-(y2 - y1) / len) * half;
  const ny = ((x2 - x1) / len) * half;
  return [
    toLatLon(x1 + nx, y1 + ny),
    toLatLon(x2 + nx, y2 + ny),
    toLatLon(x2 - nx, y2 - ny),
    toLatLon(x1 - nx, y1 - ny),
  ];
}

function isValidGps(lat: number, lon: number): boolean {
  return Number.isFinite(lat) && Number.isFinite(lon) && (Math.abs(lat) > 0.001 || Math.abs(lon) > 0.001);
}

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function buildUavDivIcon(headingDeg: number): L.DivIcon {
  const svg = `
    <div style="transform: rotate(${headingDeg}deg); width: 28px; height: 28px; display: flex; align-items: center; justify-content: center;">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
        <polygon points="12,2 20,20 12,16 4,20" fill="#ffffff" stroke="#090909" stroke-width="1.8" stroke-linejoin="round"/>
      </svg>
    </div>
  `;
  return L.divIcon({
    html: svg,
    className: 'uav-chevron-icon',
    iconSize: [28, 28],
    iconAnchor: [14, 14],
  });
}

function buildSlamDivIcon(headingDeg: number): L.DivIcon {
  const svg = `
    <div style="transform: rotate(${headingDeg}deg); width: 26px; height: 26px; display: flex; align-items: center; justify-content: center;">
      <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
        <circle cx="12" cy="12" r="10.5" stroke="#a3a3a3" stroke-opacity="0.7" stroke-width="1.2" fill="none"/>
        <polygon points="12,3 19,19 12,15.5 5,19" fill="#d4d4d4" stroke="#090909" stroke-width="1.6" stroke-linejoin="round"/>
      </svg>
    </div>
  `;
  return L.divIcon({
    html: svg,
    className: 'slam-chevron-icon',
    iconSize: [26, 26],
    iconAnchor: [13, 13],
  });
}

function computeHeadingDeg(p1: LatLon, p2: LatLon): number {
  const cosLat = Math.cos((p1.lat * Math.PI) / 180);
  const dx = (p2.lon - p1.lon) * cosLat;
  const dy = p2.lat - p1.lat;
  if (Math.hypot(dx, dy) < 1e-9) return 0;
  return (Math.atan2(dx, dy) * (180 / Math.PI) + 360) % 360;
}

function approxEnuDistM(p1: LatLon, p2: LatLon): number {
  const cosLat = Math.cos((((p1.lat + p2.lat) * 0.5) * Math.PI) / 180);
  const dx = ((p2.lon - p1.lon) * Math.PI * EARTH_RADIUS_M * cosLat) / 180;
  const dy = ((p2.lat - p1.lat) * Math.PI * EARTH_RADIUS_M) / 180;
  return Math.hypot(dx, dy);
}

function smoothHeadingDeg(prevDeg: number, targetDeg: number, alpha = 0.22): number {
  const delta = ((targetDeg - prevDeg + 540) % 360) - 180;
  return (prevDeg + alpha * delta + 360) % 360;
}

export function MissionMap({
  center,
  polygon,
  waypoints,
  telemetryTrail,
  slamTrail,
  anomalies,
  drawMode,
  focusTarget,
  gpsCutoffTsNs,
  showGhostGps,
  showAnomalies,
  cutoffBusy,
  slamResetBusy,
  swathWidthM,
  showSwathBand,
  onToggleDrawMode,
  onToggleGpsCutoff,
  onToggleGhostGps,
  onToggleAnomalies,
  onAddVertex,
  onUndoVertex,
  onClearPolygon,
  onLoadPreset,
  onClearTrails,
  onResetSlamOrigin,
}: MissionMapProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const initialCenterRef = useRef<[number, number]>(center);
  const lastCenterRef = useRef<[number, number]>(center);
  const lastSlamHeadingRef = useRef<number | null>(null);
  const layersRef = useRef<{
    polygon: L.LayerGroup;
    waypoints: L.LayerGroup;
    gpsTrail: L.LayerGroup;
    slamTrail: L.LayerGroup;
    uav: L.LayerGroup;
    anomalies: L.LayerGroup;
  } | null>(null);

  const onAddRef = useRef(onAddVertex);
  onAddRef.current = onAddVertex;
  const onToggleRef = useRef(onToggleDrawMode);
  onToggleRef.current = onToggleDrawMode;
  const drawModeRef = useRef(drawMode);
  drawModeRef.current = drawMode;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const esriSat = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      { maxZoom: 20, attribution: 'Esri Imagery' }
    );
    const osm = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 20,
      attribution: 'OSM',
    });

    const map = L.map(containerRef.current, {
      center: initialCenterRef.current,
      zoom: 18,
      layers: [esriSat],
    });
    L.control
      .layers({ Satellite: esriSat, OpenStreetMap: osm }, undefined, { position: 'topright' })
      .addTo(map);

    layersRef.current = {
      polygon: L.layerGroup().addTo(map),
      anomalies: L.layerGroup().addTo(map),
      waypoints: L.layerGroup().addTo(map),
      gpsTrail: L.layerGroup().addTo(map),
      slamTrail: L.layerGroup().addTo(map),
      uav: L.layerGroup().addTo(map),
    };

    map.on('click', (e: L.LeafletMouseEvent) => {
      if (!drawModeRef.current) return;
      onAddRef.current({
        lat: Number(e.latlng.lat.toFixed(7)),
        lon: Number(e.latlng.lng.toFixed(7)),
      });
    });

    map.on('contextmenu', (e: L.LeafletMouseEvent) => {
      if (!drawModeRef.current) return;
      e.originalEvent.preventDefault();
      onToggleRef.current();
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      layersRef.current = null;
    };
  }, []);

  // Re-center without tearing down the Leaflet map instance when config loads
  useEffect(() => {
    const [lat, lon] = center;
    const [prevLat, prevLon] = lastCenterRef.current;
    if (mapRef.current && (lat !== prevLat || lon !== prevLon)) {
      lastCenterRef.current = [lat, lon];
      mapRef.current.panTo([lat, lon]);
    }
  }, [center[0], center[1]]);

  // Update cursor via inline style so React never overwrites Leaflet's .leaflet-container class
  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.style.cursor = drawMode ? 'crosshair' : '';
    }
  }, [drawMode]);

  // Smooth pan/zoom when clicking an anomaly in the right rail
  useEffect(() => {
    if (!focusTarget || !mapRef.current) return;
    mapRef.current.flyTo([focusTarget.lat, focusTarget.lon], 19, { duration: 0.5 });
  }, [focusTarget]);

  // Draw search boundary polygon + vertices
  useEffect(() => {
    const grp = layersRef.current?.polygon;
    if (!grp) return;
    grp.clearLayers();
    if (polygon.length === 0) return;

    const latlngs = polygon.map((p) => [p.lat, p.lon] as [number, number]);
    if (polygon.length >= 3) {
      L.polygon(latlngs, {
        color: '#ffffff',
        weight: 1.8,
        fillColor: '#ffffff',
        fillOpacity: 0.1,
      }).addTo(grp);
    } else if (polygon.length === 2) {
      L.polyline(latlngs, { color: '#ffffff', weight: 1.8, dashArray: '4 4' }).addTo(grp);
    }

    polygon.forEach((p, idx) => {
      L.circleMarker([p.lat, p.lon], {
        radius: 4.5,
        color: '#090909',
        fillColor: '#ffffff',
        fillOpacity: 1,
        weight: 1.5,
      })
        .bindTooltip(`V${idx + 1}`, { direction: 'top' })
        .addTo(grp);
    });
  }, [polygon]);

  // Draw generated CPP waypoints, optional physical-meter swath band, & tactical lime route
  useEffect(() => {
    const grp = layersRef.current?.waypoints;
    if (!grp) return;
    grp.clearLayers();
    if (waypoints.length === 0) return;

    if (showSwathBand && waypoints.length >= 2 && swathWidthM > 0) {
      for (let i = 0; i < waypoints.length - 1; i++) {
        const quad = segmentSwathQuad(waypoints[i], waypoints[i + 1], swathWidthM);
        if (quad) {
          L.polygon(quad, {
            color: '#ffffff',
            stroke: false,
            fillColor: '#ffffff',
            fillOpacity: 0.08,
            interactive: false,
          }).addTo(grp);
        }
      }
    }

    const coords = waypoints.map((w) => [w.lat, w.lon] as [number, number]);
    L.polyline(coords, {
      color: '#d4d4d4',
      weight: 2,
      dashArray: '5 4',
    }).addTo(grp);

    waypoints.forEach((w) => {
      L.circleMarker([w.lat, w.lon], {
        radius: 3.5,
        color: '#090909',
        fillColor: '#e5e5e5',
        fillOpacity: 0.95,
        weight: 1.2,
      })
        .bindTooltip(`WP${w.seq + 1} · ${w.alt_m}m`, { direction: 'top' })
        .addTo(grp);
    });
  }, [waypoints, swathWidthM, showSwathBand]);

  const computeStableSlamHeading = (okPoses: SlamPose[], fallbackDeg = 0): number => {
    if (okPoses.length >= 2) {
      const last = okPoses[okPoses.length - 1];
      const startIdx = Math.max(0, okPoses.length - 60);
      for (let i = okPoses.length - 2; i >= startIdx; i--) {
        const prev = okPoses[i];
        if (approxEnuDistM(prev, last) >= 0.8) {
          const targetDeg = computeHeadingDeg(prev, last);
          const next =
            lastSlamHeadingRef.current === null
              ? targetDeg
              : smoothHeadingDeg(lastSlamHeadingRef.current, targetDeg, 0.22);
          lastSlamHeadingRef.current = next;
          return next;
        }
      }
    }
    return lastSlamHeadingRef.current ?? fallbackDeg;
  };

  // Draw GPS trail & directional UAV chevron (falls back automatically to ORB-SLAM3 when no valid GPS exists)
  useEffect(() => {
    const trailGrp = layersRef.current?.gpsTrail;
    const uavGrp = layersRef.current?.uav;
    if (!trailGrp || !uavGrp) return;
    trailGrp.clearLayers();
    uavGrp.clearLayers();

    const validTelemetry = telemetryTrail.filter((t) => isValidGps(t.lat, t.lon));

    if (validTelemetry.length === 0) {
      const okSlam = slamTrail.filter((p) => p.tracking_state === 'OK');
      if (okSlam.length > 0) {
        const last = okSlam[okSlam.length - 1];
        const headingDeg = computeStableSlamHeading(okSlam, 0);
        L.marker([last.lat, last.lon], {
          icon: buildSlamDivIcon(headingDeg),
          zIndexOffset: 560,
        })
          .bindPopup(
            `<div style="font-size:11px;font-family:monospace"><b>ORB-SLAM3 FALLBACK (NO GPS)</b><br/>HDG: ${Math.round(headingDeg)}°<br/>POS: ${last.lat.toFixed(6)}, ${last.lon.toFixed(6)}</div>`
          )
          .addTo(uavGrp);
      } else {
        const startIcon = L.divIcon({
          html: `<div style="font-family:monospace;font-size:9px;font-weight:700;padding:1px 5px;border-radius:3px;background:#111111;color:#f5f5f5;border:1.5px solid #f5f5f5;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,0.75)">START</div>`,
          className: 'uav-start-icon',
          iconSize: [44, 16],
          iconAnchor: [22, 8],
        });
        L.marker(center, { icon: startIcon, zIndexOffset: 420 })
          .bindPopup(
            `<div style="font-size:11px;font-family:monospace"><b>START POINT (WAITING FOR GPS / SLAM)</b><br/>LAT: ${center[0].toFixed(6)}<br/>LON: ${center[1].toFixed(6)}</div>`
          )
          .addTo(uavGrp);
      }
      return;
    }

    if (gpsCutoffTsNs === null) {
      const coords = validTelemetry.map((t) => [t.lat, t.lon] as [number, number]);
      if (coords.length >= 2) {
        L.polyline(coords, { color: '#ffffff', weight: 2.2 }).addTo(trailGrp);
      }

      const last = validTelemetry[validTelemetry.length - 1];
      L.marker([last.lat, last.lon], {
        icon: buildUavDivIcon(last.heading_deg || 0),
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>UAV LIVE (GPS)</b><br/>ALT: ${last.baro_alt_m.toFixed(1)}m<br/>SPD: ${last.speed_mps.toFixed(1)}m/s<br/>HDG: ${Math.round(last.heading_deg)}°<br/>MODE: ${escapeHtml(last.mode)}</div>`
        )
        .addTo(uavGrp);
      return;
    }

    const preGps = validTelemetry.filter((t) => t.capture_ts_ns <= gpsCutoffTsNs);
    const postGps = validTelemetry.filter((t) => t.capture_ts_ns > gpsCutoffTsNs);
    const cutoffAnchor = preGps.length > 0 ? preGps[preGps.length - 1] : null;

    if (preGps.length >= 2) {
      L.polyline(
        preGps.map((t) => [t.lat, t.lon] as [number, number]),
        { color: '#ffffff', weight: 2.2 }
      ).addTo(trailGrp);
    }

    if (cutoffAnchor) {
      const cutoffIcon = L.divIcon({
        html: `<div style="font-family:monospace;font-size:9px;font-weight:700;padding:1px 5px;border-radius:3px;background:#111111;color:#f5f5f5;border:1.5px solid #f5f5f5;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,0.75)">GPS CUTOFF</div>`,
        className: 'gps-cutoff-icon',
        iconSize: [70, 16],
        iconAnchor: [35, 22],
      });
      L.marker([cutoffAnchor.lat, cutoffAnchor.lon], {
        icon: cutoffIcon,
        zIndexOffset: 480,
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>GPS CUTOFF POINT</b><br/>LAT: ${cutoffAnchor.lat.toFixed(6)}<br/>LON: ${cutoffAnchor.lon.toFixed(6)}<br/>Sim(3) locked strictly on pre-cutoff frames</div>`
        )
        .addTo(trailGrp);
    }

    if (showGhostGps && postGps.length > 0) {
      const ghostPts = cutoffAnchor ? [cutoffAnchor, ...postGps] : postGps;
      L.polyline(
        ghostPts.map((t) => [t.lat, t.lon] as [number, number]),
        { color: '#ffffff', weight: 1.6, opacity: 0.45, dashArray: '4 6' }
      ).addTo(trailGrp);
      const lastGhost = postGps[postGps.length - 1];
      L.circleMarker([lastGhost.lat, lastGhost.lon], {
        radius: 4.5,
        color: '#ffffff',
        fillColor: '#ffffff',
        fillOpacity: 0.35,
        weight: 1.2,
        opacity: 0.65,
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>GHOST GPS (TRUE REF)</b><br/>LAT: ${lastGhost.lat.toFixed(6)}<br/>LON: ${lastGhost.lon.toFixed(6)}</div>`
        )
        .addTo(trailGrp);
    }

    // Active UAV chevron switches strictly to post-cutoff ORB-SLAM3 dead-reckoning
    const postOkSlam = slamTrail.filter(
      (p) => p.tracking_state === 'OK' && p.capture_ts_ns >= gpsCutoffTsNs
    );
    if (postOkSlam.length > 0) {
      const last = postOkSlam[postOkSlam.length - 1];
      const headingDeg = computeStableSlamHeading(postOkSlam, cutoffAnchor?.heading_deg || 0);
      L.marker([last.lat, last.lon], {
        icon: buildSlamDivIcon(headingDeg),
        zIndexOffset: 560,
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>ORB-SLAM3 DEAD-RECKONING (GPS CUTOFF)</b><br/>HDG: ${Math.round(headingDeg)}°<br/>ATE: ${last.ate_m !== null ? last.ate_m.toFixed(2) + 'm' : '--'}<br/>POS: ${last.lat.toFixed(6)}, ${last.lon.toFixed(6)}</div>`
        )
        .addTo(uavGrp);
    } else if (cutoffAnchor) {
      L.marker([cutoffAnchor.lat, cutoffAnchor.lon], {
        icon: buildSlamDivIcon(cutoffAnchor.heading_deg || 0),
        zIndexOffset: 560,
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>WAITING FOR SLAM CHUNK...</b><br/>Holding at GPS cutoff anchor</div>`
        )
        .addTo(uavGrp);
    }
  }, [telemetryTrail, slamTrail, gpsCutoffTsNs, showGhostGps, center]);

  // Draw delayed ORB-SLAM3 aligned trail using OK-only contiguous segments (no LOST/INIT spikes)
  useEffect(() => {
    const grp = layersRef.current?.slamTrail;
    if (!grp) return;
    grp.clearLayers();
    if (slamTrail.length === 0) return;

    const okPoses = slamTrail.filter((p) => p.tracking_state === 'OK');
    if (okPoses.length === 0) return;

    if (gpsCutoffTsNs === null) {
      if (okPoses.length >= 2) {
        const pts = okPoses.map((p) => [p.lat, p.lon] as [number, number]);
        L.polyline(pts, { color: '#090909', weight: 5.0, opacity: 0.65, interactive: false }).addTo(grp);
        L.polyline(pts, { color: '#a3a3a3', weight: 2.8, dashArray: '4 4' }).addTo(grp);
      }
    } else {
      const preOk = okPoses.filter((p) => p.capture_ts_ns <= gpsCutoffTsNs);
      if (preOk.length >= 2) {
        L.polyline(
          preOk.map((p) => [p.lat, p.lon] as [number, number]),
          { color: '#a3a3a3', weight: 2.0, opacity: 0.55, dashArray: '3 5' }
        ).addTo(grp);
      }
      const postOk = okPoses.filter((p) => p.capture_ts_ns >= gpsCutoffTsNs);
      if (postOk.length >= 2) {
        const pts = postOk.map((p) => [p.lat, p.lon] as [number, number]);
        L.polyline(pts, { color: '#090909', weight: 5.8, opacity: 0.75, interactive: false }).addTo(grp);
        L.polyline(pts, { color: '#d4d4d4', weight: 3.4, opacity: 1.0 }).addTo(grp);
      }
    }

    const startPose = okPoses[0];
    const startIcon = L.divIcon({
      html: `<div style="font-family:monospace;font-size:9px;font-weight:700;padding:1px 4px;border-radius:3px;background:#111111;color:#f5f5f5;border:1.5px solid #a3a3a3;white-space:nowrap;box-shadow:0 1px 4px rgba(0,0,0,0.75)">START</div>`,
      className: 'slam-start-icon',
      iconSize: [40, 16],
      iconAnchor: [20, 8],
    });
    L.marker([startPose.lat, startPose.lon], {
      icon: startIcon,
      zIndexOffset: 450,
    })
      .bindPopup(
        `<div style="font-size:11px;font-family:monospace"><b>ORB-SLAM3 START</b><br/>LAT: ${startPose.lat.toFixed(6)}<br/>LON: ${startPose.lon.toFixed(6)}</div>`
      )
      .addTo(grp);

    if (gpsCutoffTsNs === null) {
      const last = okPoses[okPoses.length - 1];
      const headingDeg = computeStableSlamHeading(okPoses, 0);

      L.marker([last.lat, last.lon], {
        icon: buildSlamDivIcon(headingDeg),
        zIndexOffset: 500,
      })
        .bindPopup(
          `<div style="font-size:11px;font-family:monospace"><b>ORB-SLAM3 EST</b><br/>STATE: ${escapeHtml(last.tracking_state)}<br/>HDG: ${Math.round(headingDeg)}°<br/>ATE: ${last.ate_m !== null ? last.ate_m.toFixed(2) + 'm' : '--'}<br/>POS: ${last.lat.toFixed(6)}, ${last.lon.toFixed(6)}</div>`
        )
        .addTo(grp);
    }
  }, [slamTrail, gpsCutoffTsNs]);

  // Draw geo-tagged crowd anomaly pins (rendered underneath GPS/SLAM trails so paths stay clear)
  useEffect(() => {
    const grp = layersRef.current?.anomalies;
    if (!grp) return;
    grp.clearLayers();
    if (!showAnomalies) return;

    anomalies.forEach((a) => {
      if (Math.abs(a.lat) < 0.001 && Math.abs(a.lon) < 0.001) return;
      const isHigh = a.risk_level.toLowerCase() === 'high' || /crowd|stampede/i.test(a.classification);
      const borderCol = isHigh ? '#ffffff' : '#a3a3a3';
      const bgCol = isHigh ? '#111111' : '#181818';
      const labelText =
        a.group_id != null
          ? `G#${a.group_id} · ${a.person_count}p`
          : `ANOM · ${a.person_count}p`;
      const metaParts = [
        a.group_id != null ? `G#${a.group_id}` : null,
        `${a.person_count} pax`,
        a.duration_s != null ? `${a.duration_s.toFixed(1)}s` : null,
        `AR ${a.aspect_ratio.toFixed(2)}`,
        `${a.density.toFixed(2)}/m²`,
      ].filter(Boolean);
      const imgHtml = a.snapshot_url
        ? `<img src="${escapeHtml(a.snapshot_url)}" onerror="this.style.display='none'" style="margin-top:6px;max-width:180px;border-radius:3px;border:1px solid #262626" />`
        : '';

      const pinIcon = L.divIcon({
        html: `<div style="display:flex;flex-direction:column;align-items:center;pointer-events:auto;transform:translate(-50%,-100%)">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:9px;font-weight:600;line-height:1.1;padding:2px 5px;border-radius:3px;background:${bgCol};color:#f5f5f5;border:1.5px solid ${borderCol};white-space:nowrap;box-shadow:0 2px 6px rgba(0,0,0,0.8)">${escapeHtml(labelText)}</div>
          <div style="width:1.5px;height:6px;background:${borderCol}"></div>
          <div style="width:6px;height:6px;border-radius:9999px;background:${borderCol};border:1.5px solid #090909"></div>
        </div>`,
        className: 'anomaly-pin-icon',
        iconSize: [0, 0],
        iconAnchor: [0, 0],
      });

      L.marker([a.lat, a.lon], {
        icon: pinIcon,
        zIndexOffset: 410,
      })
        .bindPopup(
          `<div style="font-size:11px;color:#f5f5f5"><b>${escapeHtml(a.classification)}</b><br/><span style="font-family:monospace;color:#b5b5b5">${escapeHtml(metaParts.join(' · '))}</span>${imgHtml}</div>`
        )
        .addTo(grp);
    });
  }, [anomalies, showAnomalies]);

  const handleRecenter = () => {
    if (!mapRef.current) return;
    const latest = telemetryTrail[telemetryTrail.length - 1];
    const target: [number, number] = latest ? [latest.lat, latest.lon] : center;
    mapRef.current.flyTo(target, 18, { duration: 0.45 });
  };

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#090909]">
      <div ref={containerRef} className="h-full w-full" />

      {/* Top-left floating monochrome instrument toolbar */}
      <div className="pointer-events-auto absolute top-2.5 left-12 right-14 z-[1000] flex w-fit flex-wrap items-center gap-0.5 rounded-[4px] border border-[#262626] bg-[#111111]/95 p-1 text-[11px] text-[#f5f5f5] shadow-lg backdrop-blur-sm">
        <button
          type="button"
          onClick={onToggleDrawMode}
          className={`inline-flex items-center gap-1.5 rounded-[3px] px-2.5 py-1 font-medium ${
            drawMode
              ? 'bg-[#f5f5f5] text-[#090909]'
              : 'text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff]'
          }`}
        >
          <Pencil className="h-3 w-3" />
          {drawMode ? `Drawing (${polygon.length})` : 'Draw Boundary'}
        </button>

        <div className="mx-0.5 h-4 w-px bg-[#262626]" />

        <button
          type="button"
          onClick={onLoadPreset}
          title="Load sample YTÜ Orta Bahçe search polygon"
          className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff]"
        >
          <MapPin className="h-3 w-3 text-[#858585]" /> Preset Box
        </button>
        <button
          type="button"
          onClick={onUndoVertex}
          disabled={polygon.length === 0}
          className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff] disabled:opacity-30"
        >
          <RotateCcw className="h-3 w-3" /> Undo
        </button>
        <button
          type="button"
          onClick={onClearPolygon}
          disabled={polygon.length === 0 && waypoints.length === 0}
          title="Clear drawn boundary and planned CPP route"
          className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff] disabled:opacity-30"
        >
          <Trash2 className="h-3 w-3" /> Clear
        </button>
        <button
          type="button"
          onClick={onClearTrails}
          disabled={telemetryTrail.length <= 1 && slamTrail.length === 0}
          title="Clear displayed GPS and ORB-SLAM3 flight trails"
          className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff] disabled:opacity-30"
        >
          <Eraser className="h-3 w-3" /> Clear Trails
        </button>
        <button
          type="button"
          onClick={onToggleAnomalies}
          title="Show or hide anomaly pins on the map"
          className={`inline-flex items-center gap-1 rounded-[3px] px-2 py-1 font-medium ${
            showAnomalies
              ? 'text-[#f5f5f5] hover:bg-[#222222]'
              : 'text-[#858585] hover:bg-[#222222] hover:text-[#f5f5f5]'
          }`}
        >
          {showAnomalies ? <Eye className="h-3 w-3 text-[#f5f5f5]" /> : <EyeOff className="h-3 w-3" />}
          Pins
        </button>

        <button
          type="button"
          onClick={handleRecenter}
          title="Recenter map"
          aria-label="Recenter map"
          className="inline-flex items-center rounded-[3px] px-1.5 py-1 text-[#858585] hover:bg-[#222222] hover:text-[#ffffff]"
        >
          <Crosshair className="h-3.5 w-3.5" />
        </button>

        <div className="mx-0.5 h-4 w-px bg-[#262626]" />

        <button
          type="button"
          disabled={slamResetBusy}
          onClick={onResetSlamOrigin}
          title="Reset ORB-SLAM3 starting origin to current live drone GPS position and clear old SLAM trail"
          className="inline-flex items-center gap-1 rounded-[3px] px-2 py-1 text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff] disabled:opacity-40"
        >
          <RotateCcw className="h-3 w-3" />
          {slamResetBusy ? 'Resetting...' : 'Reset SLAM'}
        </button>

        <button
          type="button"
          disabled={cutoffBusy}
          onClick={onToggleGpsCutoff}
          title={
            gpsCutoffTsNs !== null
              ? 'Restore normal GPS path tracking'
              : 'Freeze Sim(3) on pre-cutoff frames and switch map path to ORB-SLAM3 dead-reckoning'
          }
          className={`inline-flex items-center gap-1 rounded-[3px] px-2 py-1 font-medium disabled:opacity-40 ${
            gpsCutoffTsNs !== null
              ? 'bg-[#f5f5f5] text-[#090909] hover:bg-white'
              : 'text-[#b5b5b5] hover:bg-[#222222] hover:text-[#ffffff]'
          }`}
        >
          <Satellite className="h-3 w-3" />
          {gpsCutoffTsNs !== null ? 'Restore GPS' : 'Cut GPS'}
        </button>

        {gpsCutoffTsNs !== null && (
          <button
            type="button"
            onClick={onToggleGhostGps}
            title="Show or hide post-cutoff true GPS as a faint dashed reference line"
            className={`inline-flex items-center gap-1 rounded-[3px] px-2 py-1 font-medium ${
              showGhostGps
                ? 'border border-[#525252] bg-[#222222] text-[#ffffff]'
                : 'text-[#858585] hover:bg-[#222222] hover:text-[#f5f5f5]'
            }`}
          >
            {showGhostGps ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
            Ghost GPS
          </button>
        )}
      </div>

      {/* Draw mode hint pill */}
      {drawMode && (
        <div className="pointer-events-none absolute bottom-3 right-3 z-[1000] rounded-[4px] border border-[#262626] bg-[#111111]/95 px-2.5 py-1 font-mono text-[10px] text-[#f5f5f5] shadow-md backdrop-blur-sm">
          DRAW MODE · Click map to place vertices · Right-click to finish
        </div>
      )}

      {/* Bottom-left compact track legend */}
      <div className="pointer-events-none absolute bottom-3 left-3 z-[1000] flex items-center gap-3.5 rounded-[4px] border border-[#262626] bg-[#111111]/95 px-2.5 py-1.5 font-mono text-[9.5px] tracking-wider text-[#b5b5b5] shadow-md backdrop-blur-sm">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3 bg-[#ffffff]" /> GPS
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3 border-t border-dashed border-[#a3a3a3]" /> ORB-SLAM3
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-0.5 w-3 bg-[#737373]" /> CPP
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="h-1.5 w-1.5 rounded-full bg-[#ffffff]" /> ANOMALY
        </span>
      </div>
    </div>
  );
}
