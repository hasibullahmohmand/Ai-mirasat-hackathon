import type { AnatomicalMetrics, MeasurementsComparison, MeshPayload, WeightsPayload } from "../types";
import { applyNoseDeformationClient } from "./noseDeformation";

type Vec3 = [number, number, number];

function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function sagAngleDeg(a: Vec3, vertex: Vec3, b: Vec3): number {
  const va: Vec3 = [0, a[1] - vertex[1], a[2] - vertex[2]];
  const vb: Vec3 = [0, b[1] - vertex[1], b[2] - vertex[2]];
  const na = Math.hypot(va[1], va[2]);
  const nb = Math.hypot(vb[1], vb[2]);
  if (na < 1e-5 || nb < 1e-5) return 0;
  const dot = (va[1] * vb[1] + va[2] * vb[2]) / (na * nb);
  return Number(((Math.acos(Math.max(-1, Math.min(1, dot))) * 180) / Math.PI).toFixed(1));
}

function findNearestVertexIndex(positions: Float32Array, target: number[] | undefined, fallback: Vec3): number {
  const tx = target?.[0] ?? fallback[0];
  const ty = target?.[1] ?? fallback[1];
  const tz = target?.[2] ?? fallback[2];
  const n = Math.floor(positions.length / 3);
  let bestIdx = 0;
  let bestD2 = Infinity;
  for (let i = 0; i < n; i++) {
    const idx = i * 3;
    const dx = positions[idx] - tx;
    const dy = positions[idx + 1] - ty;
    const dz = positions[idx + 2] - tz;
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      bestIdx = i;
    }
  }
  return bestIdx;
}

export interface LandmarkIndexMap {
  glabella: number;
  nasion: number;
  dorsum_mid: number;
  nose_tip: number;
  columella_mid: number;
  subnasale: number;
  upper_lip: number;
  alar_right: number;
  alar_left: number;
  nostril_right: number;
  nostril_left: number;
  bridge_right: number;
  bridge_left: number;
}

export function buildLandmarkIndexMap(mesh: MeshPayload, basePositions: Float32Array): LandmarkIndexMap {
  const lm = mesh.landmarks_3d;
  const indexFor = (name: string, fallback: Vec3) =>
    mesh.landmark_indices?.[name] ?? findNearestVertexIndex(basePositions, lm[name], fallback);
  return {
    glabella: indexFor("glabella", [0, 34, 96]),
    nasion: indexFor("nasion", [0, 23, 95]),
    dorsum_mid: indexFor("dorsum_mid", [0, 2, 108]),
    nose_tip: indexFor("nose_tip", [0, -11.5, 116]),
    columella_mid: indexFor("columella_mid", [0, -17, 107]),
    subnasale: indexFor("subnasale", [0, -21.5, 100]),
    upper_lip: indexFor("upper_lip", [0, -36.5, 95]),
    alar_right: indexFor("alar_right", [-16, -15.5, 99]),
    alar_left: indexFor("alar_left", [16, -15.5, 99]),
    nostril_right: indexFor("nostril_right", [-9, -18, 101]),
    nostril_left: indexFor("nostril_left", [9, -18, 101]),
    bridge_right: indexFor("bridge_right", [-9, 6, 98]),
    bridge_left: indexFor("bridge_left", [9, 6, 98]),
  };
}

function vertexAt(pos: Float32Array, idx: number): Vec3 {
  const k = idx * 3;
  return [pos[k], pos[k + 1], pos[k + 2]];
}

function extractMetrics(pos: Float32Array, map: LandmarkIndexMap, maxDisp: number): AnatomicalMetrics {
  const glabella = vertexAt(pos, map.glabella);
  const nasion = vertexAt(pos, map.nasion);
  const dorsum = vertexAt(pos, map.dorsum_mid);
  const tip = vertexAt(pos, map.nose_tip);
  const columella = vertexAt(pos, map.columella_mid);
  const subnasale = vertexAt(pos, map.subnasale);
  const upperLip = vertexAt(pos, map.upper_lip);
  const alarR = vertexAt(pos, map.alar_right);
  const alarL = vertexAt(pos, map.alar_left);
  const nosR = vertexAt(pos, map.nostril_right);
  const nosL = vertexAt(pos, map.nostril_left);
  const bridgeR = vertexAt(pos, map.bridge_right);
  const bridgeL = vertexAt(pos, map.bridge_left);

  const alarZ = 0.5 * (alarR[2] + alarL[2]);

  return {
    nasofrontal_angle_deg: sagAngleDeg(glabella, nasion, dorsum),
    nasolabial_angle_deg: sagAngleDeg(columella, subnasale, upperLip),
    nose_length_mm: Number(dist3(tip, nasion).toFixed(1)),
    tip_projection_mm: Number(Math.max(0, tip[2] - alarZ).toFixed(1)),
    tip_width_mm: Number(dist3(nosL, nosR).toFixed(1)),
    alar_base_width_mm: Number(dist3(alarL, alarR).toFixed(1)),
    bridge_width_mm: Number(dist3(bridgeL, bridgeR).toFixed(1)),
    max_displacement_mm: maxDisp,
  };
}

export function validCustomIpd(value: number | null): number | null {
  return value !== null && value >= 45 && value <= 80 ? value : null;
}

export function scaleNoseWeights(weights: WeightsPayload, factor: number): WeightsPayload {
  if (factor === 1) return weights;
  const anchors = Object.fromEntries(Object.entries(weights.anchors).map(([name, coords]) => [
    name, name === "nose_len_dir" ? coords : coords.map((coord) => coord * factor),
  ]));
  return {
    ...weights,
    anchors,
    midline_deviation_x: weights.midline_deviation_x.map((offset) => offset * factor),
  };
}

export function computeLiveMeasurements(
  basePositions: Float32Array,
  editedPositions: Float32Array,
  map: LandmarkIndexMap,
  maxDisp: number
): MeasurementsComparison {
  const oS = extractMetrics(basePositions, map, 0);
  const mS = extractMetrics(editedPositions, map, maxDisp);

  return {
    original: oS,
    modified: mS,
    delta: {
      nasofrontal_angle_deg: Number((mS.nasofrontal_angle_deg - oS.nasofrontal_angle_deg).toFixed(1)),
      nasolabial_angle_deg: Number((mS.nasolabial_angle_deg - oS.nasolabial_angle_deg).toFixed(1)),
      nose_length_mm: Number((mS.nose_length_mm - oS.nose_length_mm).toFixed(1)),
      tip_projection_mm: Number((mS.tip_projection_mm - oS.tip_projection_mm).toFixed(1)),
      tip_width_mm: Number((mS.tip_width_mm - oS.tip_width_mm).toFixed(1)),
      alar_base_width_mm: Number((mS.alar_base_width_mm - oS.alar_base_width_mm).toFixed(1)),
      bridge_width_mm: Number((mS.bridge_width_mm - oS.bridge_width_mm).toFixed(1)),
      max_displacement_mm: Number((mS.max_displacement_mm - oS.max_displacement_mm).toFixed(2)),
    },
  };
}

export function mapHeatmapColor(mm: number, maxRangeMm: number, palette: "turbo" | "viridis"): [number, number, number] {
  const t = Math.max(0, Math.min(1, mm / Math.max(0.5, maxRangeMm)));
  if (palette === "viridis") {
    // Colorblind-safe Viridis ramp: #440154 -> #31688e -> #35b779 -> #fde725
    const r = t < 0.5 ? 0.27 - 0.14 * t : -0.15 + 1.15 * t;
    const g = t < 0.35 ? 0.05 + 1.1 * t : 0.35 + 0.58 * t;
    const b = t < 0.5 ? 0.33 + 0.45 * t : 0.72 - 0.62 * t;
    return [Math.max(0, Math.min(1, r)), Math.max(0, Math.min(1, g)), Math.max(0, Math.min(1, b))];
  }
  // Clinical displacement ramp: neutral skin/slate cool blue -> cyan -> green -> amber -> crimson
  if (t < 0.03) return [0.72, 0.74, 0.78];
  if (t < 0.33) {
    const k = t / 0.33;
    return [0.15 * (1 - k) + 0.05 * k, 0.55 * (1 - k) + 0.82 * k, 0.85];
  }
  if (t < 0.66) {
    const k = (t - 0.33) / 0.33;
    return [0.05 * (1 - k) + 0.96 * k, 0.82 * (1 - k) + 0.72 * k, 0.85 * (1 - k) + 0.08 * k];
  }
  const k = (t - 0.66) / 0.34;
  return [0.96, 0.72 * (1 - k) + 0.14 * k, 0.08 * (1 - k) + 0.14 * k];
}

export { applyNoseDeformationClient };
