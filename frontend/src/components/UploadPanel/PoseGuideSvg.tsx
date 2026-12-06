import React from "react";
import type { SlotName } from "../../types";

interface Props {
  slot: SlotName;
}

export const PoseGuideSvg: React.FC<Props> = ({ slot }) => {
  if (slot === "front") {
    return (
      <svg viewBox="0 0 64 64" className="w-11 h-11 text-[var(--color-primary-bright)] opacity-85" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
        <ellipse cx="32" cy="31" rx="16" ry="21" />
        <path d="M24 27h4M36 27h4M32 27v10l-2 2h4" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M26 45c2 1.8 10 1.8 12 0" strokeLinecap="round" />
        <path d="M32 6v4M32 54v4" strokeDasharray="2 2" opacity="0.5" />
      </svg>
    );
  }
  if (slot === "right_45" || slot === "left_45") {
    const flip = slot === "left_45" ? "scale(-1, 1) translate(-64, 0)" : undefined;
    return (
      <svg viewBox="0 0 64 64" className="w-11 h-11 text-[var(--color-primary-bright)] opacity-85" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
        <g transform={flip}>
          <path d="M20 20c2-8 10-12 18-10 7 2 10 9 10 17l3 7-3 2c0 6-3 12-9 14-8 2-17-4-19-14-1-5-1-11 0-16z" strokeLinejoin="round" />
          <path d="M40 26h4M38 42c3 0 6-1 8-2" strokeLinecap="round" />
          <path d="M49 14l5 5m0-5v5h-5" strokeLinecap="round" strokeLinejoin="round" opacity="0.65" />
        </g>
      </svg>
    );
  }
  if (slot === "right_90" || slot === "left_90") {
    const flip = slot === "left_90" ? "scale(-1, 1) translate(-64, 0)" : undefined;
    return (
      <svg viewBox="0 0 64 64" className="w-11 h-11 text-[var(--color-primary-bright)] opacity-85" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
        <g transform={flip}>
          <path d="M18 32c0-13 8-22 20-21 7 1 11 6 11 13l5 10-5 2v4l-2 2v5c0 4-3 7-8 7-11 0-21-9-21-22z" strokeLinejoin="round" />
          <circle cx="42" cy="26" r="1.4" fill="currentColor" />
        </g>
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 64 64" className="w-11 h-11 text-[var(--color-accent-bright)] opacity-90" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
      <rect x="8" y="14" width="48" height="36" rx="6" />
      <polygon points="27,25 27,39 41,32" fill="currentColor" opacity="0.8" />
      <path d="M14 55h36" strokeDasharray="3 3" opacity="0.6" />
    </svg>
  );
};
