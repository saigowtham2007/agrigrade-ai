import React, { useState } from "react";
import { MoveHorizontal } from "lucide-react";

export default function BeforeAfterSlider({
  originalSrc,
  annotatedSrc,
  originalLabel = "Original",
  annotatedLabel = "AI Defect Overlay",
}) {
  const [splitPct, setSplitPct] = useState(55);

  return (
    <div className="relative mx-auto aspect-[4/3] max-h-72 w-full select-none overflow-hidden rounded-xl bg-[#151c17]">
      {/* Base Layer: Original Image */}
      <img
        src={originalSrc}
        alt={originalLabel}
        draggable={false}
        className="pointer-events-none absolute inset-0 h-full w-full object-contain"
      />

      {/* Clipped Layer: AI Defect-Highlighted Image */}
      <div
        className="pointer-events-none absolute inset-0 overflow-hidden"
        style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
      >
        <img
          src={annotatedSrc}
          alt={annotatedLabel}
          draggable={false}
          className="h-full w-full object-contain"
        />
      </div>

      {/* Divider Line + Handle */}
      <div
        className="pointer-events-none absolute top-0 bottom-0 z-10 w-0.5 bg-white shadow-[0_0_8px_rgba(0,0,0,0.6)]"
        style={{ left: `${splitPct}%` }}
      >
        <div className="absolute top-1/2 left-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-emerald-200 bg-white/95 text-emerald-800 shadow-md">
          <MoveHorizontal className="h-4 w-4" />
        </div>
      </div>

      {/* Corner Badges */}
      <span className="pointer-events-none absolute top-2.5 left-2.5 z-10 rounded-md bg-emerald-900/80 px-2 py-0.5 text-[10px] font-semibold text-emerald-100 backdrop-blur-xs">
        {annotatedLabel}
      </span>
      <span className="pointer-events-none absolute top-2.5 right-2.5 z-10 rounded-md bg-black/65 px-2 py-0.5 text-[10px] font-semibold text-white/90 backdrop-blur-xs">
        {originalLabel}
      </span>

      {/* Accessible Full-Area Range Input for Touch, Mouse & Keyboard */}
      <input
        type="range"
        min={0}
        max={100}
        value={splitPct}
        aria-label="Compare original and AI defect overlay slider"
        onChange={(e) => setSplitPct(Number(e.target.value))}
        className="absolute inset-0 z-20 h-full w-full cursor-ew-resize opacity-0"
      />
    </div>
  );
}
