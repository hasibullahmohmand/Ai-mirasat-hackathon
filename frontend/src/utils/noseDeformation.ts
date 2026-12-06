import type { NoseToolSpec, WeightsPayload } from "../types";

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export interface DeformationOutput {
  positions: Float32Array;
  displacementsMm: Float32Array;
  maxDisplacementMm: number;
  meanActiveDisplacementMm: number;
  warnings: string[];
}

/**
 * Exact client-side mirror of `backend/deformation/morph_targets.py`.
 * Runs directly on immutable Float32Array baseline vertices in < 1 ms for 60 FPS interaction.
 */
export function applyNoseDeformationClient(
  basePositions: Float32Array,
  weightsPayload: WeightsPayload,
  changes: Record<string, number>
): DeformationOutput {
  const nVerts = Math.floor(basePositions.length / 3);
  const out = new Float32Array(basePositions.length);
  const disps = new Float32Array(nVerts);

  const weights = weightsPayload.weights;
  const anchors = weightsPayload.anchors;
  const toolsById: Record<string, NoseToolSpec> = {};
  for (const spec of weightsPayload.tools) {
    toolsById[spec.id] = spec;
  }

  const val = (id: string): number => {
    const spec = toolsById[id];
    const raw = changes[id] ?? 0;
    return spec ? clamp(raw, spec.min, spec.max) : raw;
  };

  const sDorsal = val("dorsal_hump");
  const sTipProj = val("tip_projection");
  const sTipRot = val("tip_rotation");
  const sTipWidth = val("tip_width");
  const sAlarBase = val("alar_base_width");
  const sBridgeWidth = val("bridge_width");
  const sRadix = val("radix_height");
  const sLength = val("nose_length");
  const sColumella = val("columella");
  const sFlare = val("nostril_flare");
  const sCrooked = val("crooked_nose_correction");
  const sSupratip = val("supratip_break");

  const midX = (anchors.facial_mid_x?.[0] ?? 0.0);
  const pivot = anchors.tip_pivot ?? [0, -16, 102];
  const pxPivot = pivot[0];
  const pyPivot = pivot[1];
  const pzPivot = pivot[2];

  const lenDir = anchors.nose_len_dir ?? [0, -0.82, 0.57];
  const lx = lenDir[0];
  const ly = lenDir[1];
  const lz = lenDir[2];

  const wDorsal = weights.dorsal_hump;
  const wTipProj = weights.tip_projection;
  const wTipRot = weights.tip_rotation;
  const wTipWidth = weights.tip_width;
  const wAlarBase = weights.alar_base_width;
  const wBridgeWidth = weights.bridge_width;
  const wRadix = weights.radix_height;
  const wLength = weights.nose_length;
  const wColumella = weights.columella;
  const wFlare = weights.nostril_flare;
  const wCrooked = weights.crooked_nose_correction;
  const wSupratip = weights.supratip_break;

  const rotRad = (-sTipRot * Math.PI) / 180.0;
  const hasRot = Math.abs(sTipRot) > 1e-5;

  let maxDisp = 0;
  let activeSum = 0;
  let activeCount = 0;

  for (let i = 0; i < nVerts; i++) {
    const idx = i * 3;
    const x0 = basePositions[idx];
    const y0 = basePositions[idx + 1];
    const z0 = basePositions[idx + 2];

    const sx = Math.tanh((x0 - midX) / 1.8);

    let dx = 0;
    let dy = 0;
    let dz = 0;

    if (sDorsal !== 0 && wDorsal) {
      const w = wDorsal[i];
      if (w > 0) {
        dy += w * sDorsal * 0.55;
        dz += w * sDorsal * 0.835;
      }
    }
    if (sTipProj !== 0 && wTipProj) {
      dz += wTipProj[i] * sTipProj;
    }
    if (sTipWidth !== 0 && wTipWidth) {
      dx += wTipWidth[i] * sx * (0.5 * sTipWidth);
    }
    if (sAlarBase !== 0 && wAlarBase) {
      dx += wAlarBase[i] * sx * (0.5 * sAlarBase);
    }
    if (sBridgeWidth !== 0 && wBridgeWidth) {
      dx += wBridgeWidth[i] * sx * (0.5 * sBridgeWidth);
    }
    if (sRadix !== 0 && wRadix) {
      dz += wRadix[i] * sRadix;
    }
    if (sLength !== 0 && wLength) {
      const w = wLength[i];
      if (w > 0) {
        dx += w * sLength * lx;
        dy += w * sLength * ly;
        dz += w * sLength * lz;
      }
    }
    if (sColumella !== 0 && wColumella) {
      const w = wColumella[i];
      if (w > 0) {
        dy += w * sColumella * -0.75;
        dz += w * sColumella * 0.6614;
      }
    }
    if (sFlare !== 0 && wFlare) {
      const w = wFlare[i];
      if (w > 0) {
        dx += w * sx * (0.5 * sFlare);
        dz += w * (0.18 * sFlare);
      }
    }
    if (sCrooked !== 0 && wCrooked) {
      dx += wCrooked[i] * sCrooked;
    }
    if (sSupratip !== 0 && wSupratip) {
      dz += wSupratip[i] * sSupratip;
    }

    let x1 = x0 + dx;
    let y1 = y0 + dy;
    let z1 = z0 + dz;

    if (hasRot && wTipRot) {
      const w = wTipRot[i];
      if (w > 0) {
        const theta = rotRad * w;
        const c = Math.cos(theta);
        const s = Math.sin(theta);
        const ry = y1 - pyPivot;
        const rz = z1 - pzPivot;
        y1 = pyPivot + ry * c - rz * s;
        z1 = pzPivot + ry * s + rz * c;
      }
    }

    out[idx] = x1;
    out[idx + 1] = y1;
    out[idx + 2] = z1;

    const d = Math.hypot(x1 - x0, y1 - y0, z1 - z0);
    disps[i] = d;
    if (d > maxDisp) maxDisp = d;
    if (d > 0.02) {
      activeSum += d;
      activeCount++;
    }
  }

  const warnings: string[] = [];
  if (maxDisp > 11.5) {
    warnings.push(
      `Combined nasal displacement (${maxDisp.toFixed(1)} mm) is high; verify profile and bottom views.`
    );
  }

  return {
    positions: out,
    displacementsMm: disps,
    maxDisplacementMm: Number(maxDisp.toFixed(2)),
    meanActiveDisplacementMm: activeCount > 0 ? Number((activeSum / activeCount).toFixed(2)) : 0,
    warnings,
  };
}
