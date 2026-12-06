import React from "react";
import { Ruler } from "lucide-react";
import { useAppStore } from "../../stores/useAppStore";
import type { AnatomicalMetrics, MeasurementsComparison } from "../../types";
import { validCustomIpd } from "../../utils/measurements";
import { t } from "../../utils/i18n";

interface Props {
  measurements: MeasurementsComparison;
}

const ROWS: Array<{ key: keyof AnatomicalMetrics; labelKey: string; unit: string }> = [
  { key: "nasofrontal_angle_deg", labelKey: "m_nasofrontal", unit: "°" },
  { key: "nasolabial_angle_deg", labelKey: "m_nasolabial", unit: "°" },
  { key: "nose_length_mm", labelKey: "m_length", unit: "mm" },
  { key: "tip_projection_mm", labelKey: "m_projection", unit: "mm" },
  { key: "tip_width_mm", labelKey: "m_tip_width", unit: "mm" },
  { key: "alar_base_width_mm", labelKey: "m_alar_width", unit: "mm" },
  { key: "bridge_width_mm", labelKey: "m_bridge_width", unit: "mm" },
  { key: "max_displacement_mm", labelKey: "m_max_disp", unit: "mm" },
];

export const Measurements: React.FC<Props> = ({ measurements }) => {
  const { language, customIpdMm, setCustomIpdMm, meshPayload } = useAppStore();

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-xs font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
          <Ruler className="w-4 h-4 text-[var(--color-primary-bright)]" />
          {t(language, "measurementsTitle")}
        </h3>
      </div>

      <div className="rounded-xl border border-[var(--border-subtle)] overflow-hidden bg-[var(--bg-elevated)]/40">
        <table className="w-full text-[11px]">
          <thead className="bg-[var(--bg-canvas)] text-[var(--text-secondary)]">
            <tr>
              <th className="text-left px-2.5 py-2 font-medium">{t(language, "metric")}</th>
              <th className="text-right px-2 py-2 font-medium">{t(language, "original")}</th>
              <th className="text-right px-2 py-2 font-medium">{t(language, "modified")}</th>
              <th className="text-right px-2.5 py-2 font-medium">{t(language, "delta")}</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-subtle)]/60 font-mono-tabular">
            {ROWS.map((row) => {
              const o = measurements.original[row.key];
              const m = measurements.modified[row.key];
              const d = measurements.delta[row.key];
              return (
                <tr key={row.key} className="hover:bg-[var(--bg-elevated)]/60">
                  <td className="px-2.5 py-1.5 font-sans text-[var(--text-primary)]">
                    {t(language, row.labelKey)}
                  </td>
                  <td className="text-right px-2 py-1.5 text-[var(--text-secondary)]">
                    {o.toFixed(1)}
                    {row.unit}
                  </td>
                  <td className="text-right px-2 py-1.5 text-[var(--text-primary)] font-semibold">
                    {m.toFixed(1)}
                    {row.unit}
                  </td>
                  <td
                    className={`text-right px-2.5 py-1.5 font-semibold ${
                      Math.abs(d) < 0.05
                        ? "text-[var(--text-secondary)]"
                        : d > 0
                          ? "text-emerald-400"
                          : "text-cyan-400"
                    }`}
                  >
                    {d > 0 ? `+${d.toFixed(1)}` : d.toFixed(1)}
                    {row.unit}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-2.5 text-[11px] space-y-2">
        <p className="text-[var(--text-secondary)]">
          {meshPayload?.calibrated || validCustomIpd(customIpdMm) !== null
            ? t(language, "scaleCalibrated")
            : t(language, "scaleNote")}
        </p>
        <div className="flex items-center justify-between gap-2">
          <label htmlFor="ipd-cal" className="text-[var(--text-secondary)]">
            {language === "tr" ? "Özel IPD Kalibrasyonu (mm):" : "Custom IPD Calibration (mm):"}
          </label>
          <input
            id="ipd-cal"
            type="number"
            min={45}
            max={80}
            step={0.5}
            placeholder="63.0"
            value={customIpdMm ?? ""}
            onChange={(e) => {
              const v = e.target.value;
              setCustomIpdMm(v === "" ? null : Number(v));
            }}
            className="w-20 rounded border border-[var(--border-subtle)] bg-[var(--bg-canvas)] px-2 py-1 text-right font-mono-tabular text-[var(--text-primary)]"
          />
        </div>
      </div>
    </div>
  );
};
