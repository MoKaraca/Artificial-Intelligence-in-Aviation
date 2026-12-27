import { useState } from 'react';
import { ExternalLink, RefreshCw } from 'lucide-react';

interface VideoPanelProps {
  webrtcUrl: string;
}

export function VideoPanel({ webrtcUrl }: VideoPanelProps) {
  const [reloadKey, setReloadKey] = useState(0);

  return (
    <section className="shrink-0 border-b border-[#262626] bg-[#111111]">
      <div className="flex h-7 items-center justify-between border-b border-[#262626] px-3 font-mono text-[9.5px]">
        <div className="flex items-center gap-2 text-[#858585]">
          <span className="h-1.5 w-1.5 rounded-full bg-[#f5f5f5]" />
          <span className="tracking-[0.08em]">DOWNLINK · WEBRTC /drone</span>
        </div>
        <div className="flex items-center gap-0.5">
          <button
            type="button"
            onClick={() => setReloadKey((k) => k + 1)}
            title="Reload stream"
            aria-label="Reload stream"
            className="rounded-[3px] p-1 text-[#858585] hover:bg-[#222222] hover:text-[#ffffff]"
          >
            <RefreshCw className="h-3 w-3" />
          </button>
          <a
            href={webrtcUrl}
            target="_blank"
            rel="noreferrer"
            title="Open stream in new tab"
            aria-label="Open stream in new tab"
            className="rounded-[3px] p-1 text-[#858585] hover:bg-[#222222] hover:text-[#ffffff]"
          >
            <ExternalLink className="h-3 w-3" />
          </a>
        </div>
      </div>

      <div className="aspect-video w-full bg-[#000000]">
        <iframe
          key={reloadKey}
          src={webrtcUrl}
          title="MediaMTX WebRTC Feed"
          allow="autoplay; fullscreen"
          className="h-full w-full border-0"
        />
      </div>
    </section>
  );
}
