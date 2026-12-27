import type { TelemetryPoint, WorkerStatus } from '../types';

interface TelemetryBarProps {
  wsConnected: boolean;
  workerStatus: WorkerStatus;
  latestTelemetry: TelemetryPoint | null;
  ateRmseM: number | null;
  chunksCount: number;
  sessionId: string;
}

export function TelemetryBar({
  wsConnected,
  workerStatus,
  latestTelemetry,
  ateRmseM,
  chunksCount,
  sessionId,
}: TelemetryBarProps) {
  const alt = latestTelemetry?.baro_alt_m ?? null;
  const altBreach = alt !== null && alt > 10.0;

  return (
    <header className="flex h-[44px] shrink-0 items-center justify-between gap-2 overflow-hidden border-b border-[#262626] bg-[#111111] px-3 text-[11px]">
      {/* Left: Brand Identity & Link State */}
      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex shrink-0 items-center gap-2 border-r border-[#262626] pr-2.5">
          <svg width="14" height="14" viewBox="0 0 16 16" fill="none" className="shrink-0">
            <rect x="1.5" y="1.5" width="13" height="13" rx="2" stroke="#f5f5f5" strokeWidth="1.4" />
            <polygon points="8,4 11.5,11.5 8,9.8 4.5,11.5" fill="#f5f5f5" />
          </svg>
          <span className="whitespace-nowrap font-semibold tracking-[0.05em] text-[#f5f5f5]">
            BLM3010 GCS
          </span>
          <span className="whitespace-nowrap rounded-[3px] border border-[#262626] bg-[#181818] px-1.5 py-0.5 font-mono text-[10px] text-[#b5b5b5]">
            {sessionId}
          </span>
        </div>

        <div className="flex min-w-0 items-center gap-2.5 font-mono text-[10px] tabular-nums">
          <span className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap text-[#b5b5b5]">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                wsConnected ? 'bg-[#ffffff]' : 'bg-[#404040]'
              }`}
            />
            {wsConnected ? 'WS LIVE' : 'WS RETRY'}
          </span>

          <span className="inline-flex min-w-0 items-center gap-1.5 whitespace-nowrap text-[#b5b5b5]">
            <span
              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                workerStatus.connected ? 'bg-[#ffffff]' : 'bg-[#404040]'
              }`}
            />
            <span className="truncate">
              {workerStatus.connected && workerStatus.worker
                ? `${workerStatus.worker.worker_id.toUpperCase()} · ${workerStatus.worker.fps.toFixed(1)} FPS`
                : 'NODE OFFLINE'}
            </span>
          </span>
        </div>
      </div>

      {/* Center: Precision Instrument Readouts */}
      <div className="hidden shrink-0 items-center font-mono text-[10.5px] tabular-nums text-[#f5f5f5] lg:flex">
        <div className="hidden whitespace-nowrap border-l border-[#262626] px-2.5 xl:block">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">POS</span>
          <span>
            {latestTelemetry
              ? `${latestTelemetry.lat.toFixed(6)}, ${latestTelemetry.lon.toFixed(6)}`
              : '--.------, --.------'}
          </span>
        </div>

        <div
          className={`whitespace-nowrap border-l border-[#262626] px-2.5 ${
            altBreach ? 'font-semibold text-white underline decoration-white/60' : ''
          }`}
        >
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">ALT</span>
          <span>{alt !== null ? `${alt.toFixed(1)}m` : '--'}</span>
        </div>

        <div className="whitespace-nowrap border-l border-[#262626] px-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">HDG</span>
          <span>
            {latestTelemetry ? `${Math.round(latestTelemetry.heading_deg).toString().padStart(3, '0')}°` : '---°'}
          </span>
        </div>

        <div className="whitespace-nowrap border-l border-[#262626] px-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">SPD</span>
          <span>{latestTelemetry ? `${latestTelemetry.speed_mps.toFixed(1)} m/s` : '--'}</span>
        </div>

        <div className="whitespace-nowrap border-l border-[#262626] px-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">BAT</span>
          <span>{latestTelemetry ? `${latestTelemetry.battery_pct.toFixed(0)}%` : '--'}</span>
        </div>

        <div className="whitespace-nowrap border-l border-[#262626] px-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">MODE</span>
          <span className="font-semibold text-[#ffffff]">{latestTelemetry ? latestTelemetry.mode : '--'}</span>
        </div>
      </div>

      {/* Right: SLAM & Chunks */}
      <div className="flex shrink-0 items-center font-mono text-[10.5px] tabular-nums">
        <div className="whitespace-nowrap border-l border-[#262626] px-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">ATE</span>
          <span className={ateRmseM !== null ? 'font-semibold text-[#ffffff]' : 'text-[#858585]'}>
            {ateRmseM !== null ? `${ateRmseM.toFixed(2)}m` : 'WAIT'}
          </span>
        </div>
        <div className="whitespace-nowrap border-l border-[#262626] pl-2.5">
          <span className="mr-1.5 text-[9.5px] tracking-wider text-[#858585]">CHUNKS</span>
          <span className="text-[#f5f5f5]">{chunksCount}</span>
        </div>
      </div>
    </header>
  );
}
