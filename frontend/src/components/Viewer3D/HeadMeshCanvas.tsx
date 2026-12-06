import React, { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { CameraPresetId, HeatmapPalette, MeshPayload, WeightsPayload } from "../../types";
import { type LandmarkIndexMap, mapHeatmapColor } from "../../utils/measurements";
import { CAMERA_PRESET_VECTORS, cameraSyncBus } from "./cameraSync";

/**
 * Smooth vertex normals across vertices that share a position. The mesh duplicates vertices along UV
 * seams and for triangles given their own texels; per-index normals would shade those as facets.
 * The duplicate map is built once per geometry (duplicates move together under every deformation).
 */
function recomputeNormals(geometry: THREE.BufferGeometry): void {
  geometry.computeVertexNormals();
  const pos = geometry.getAttribute("position").array as Float32Array;
  const nAttr = geometry.getAttribute("normal") as THREE.BufferAttribute;
  const nrm = nAttr.array as Float32Array;
  const count = pos.length / 3;
  let rep = geometry.userData.weldRep as Int32Array | undefined;
  if (!rep || rep.length !== count) {
    rep = new Int32Array(count);
    const seen = new Map<string, number>();
    for (let i = 0; i < count; i++) {
      const key = `${pos[3 * i]},${pos[3 * i + 1]},${pos[3 * i + 2]}`;
      const first = seen.get(key);
      if (first === undefined) {
        seen.set(key, i);
        rep[i] = i;
      } else {
        rep[i] = first;
      }
    }
    geometry.userData.weldRep = rep;
  }
  const acc = new Float32Array(nrm.length);
  for (let i = 0; i < count; i++) {
    const r = 3 * rep[i];
    acc[r] += nrm[3 * i];
    acc[r + 1] += nrm[3 * i + 1];
    acc[r + 2] += nrm[3 * i + 2];
  }
  for (let i = 0; i < count; i++) {
    const r = 3 * rep[i];
    const len = Math.hypot(acc[r], acc[r + 1], acc[r + 2]) || 1;
    nrm[3 * i] = acc[r] / len;
    nrm[3 * i + 1] = acc[r + 1] / len;
    nrm[3 * i + 2] = acc[r + 2] / len;
  }
  nAttr.needsUpdate = true;
}

THREE.ColorManagement.enabled = true;

export type MeshRenderVariant = "modified" | "original" | "heatmap" | "overlay";

export interface CaptureHooks {
  capturePresets?: (presets: CameraPresetId[]) => Promise<Record<string, string>>;
  captureBeforeAfterPresets?: (presets: CameraPresetId[]) => Promise<Record<string, string>>;
}

interface HeadMeshCanvasProps {
  viewerId: string;
  mesh: MeshPayload;
  weights: WeightsPayload;
  landmarkMap?: LandmarkIndexMap | null;
  editedPositions: Float32Array;
  basePositions: Float32Array;
  displacementsMm: Float32Array;
  variant: MeshRenderVariant;
  activeToolId: string | null;
  cameraPreset: CameraPresetId;
  cameraRequestNonce: number;
  showTexture: boolean;
  showWireframe: boolean;
  showLandmarks: boolean;
  showMaskOverlay: boolean;
  showCalipers: boolean;
  overlayOpacity: number;
  heatmapPalette: HeatmapPalette;
  heatmapRangeMm: number;
  syncGroup?: boolean;
  canvasRefOut?: React.MutableRefObject<HTMLCanvasElement | null>;
  captureHooksRef?: React.MutableRefObject<CaptureHooks | null>;
}

const CameraRig: React.FC<{
  viewerId: string;
  cameraPreset: CameraPresetId;
  cameraRequestNonce: number;
  syncGroup: boolean;
  geometry: THREE.BufferGeometry;
  basePositions: Float32Array;
  activePositions: Float32Array;
  captureHooksRef?: React.MutableRefObject<CaptureHooks | null>;
}> = ({
  viewerId,
  cameraPreset,
  cameraRequestNonce,
  syncGroup,
  geometry,
  basePositions,
  activePositions,
  captureHooksRef,
}) => {
  const { camera, gl, scene } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const animatingRef = useRef(false);
  const targetPosRef = useRef(new THREE.Vector3(...CAMERA_PRESET_VECTORS.front.pos));
  const targetLookRef = useRef(new THREE.Vector3(...CAMERA_PRESET_VECTORS.front.target));
  const isRemoteSyncRef = useRef(false);

  const reducedMotion = useMemo(
    () => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
    []
  );

  // Move to preset whenever cameraPreset or nonce explicitly requested
  useEffect(() => {
    const preset = CAMERA_PRESET_VECTORS[cameraPreset] ?? CAMERA_PRESET_VECTORS.front;
    targetPosRef.current.set(...preset.pos);
    targetLookRef.current.set(...preset.target);

    if (reducedMotion || cameraRequestNonce === 0) {
      camera.position.copy(targetPosRef.current);
      if (controlsRef.current) {
        controlsRef.current.target.copy(targetLookRef.current);
        controlsRef.current.update();
      }
      animatingRef.current = false;
    } else {
      animatingRef.current = true;
    }
  }, [cameraPreset, cameraRequestNonce, camera, reducedMotion]);

  // Listen to peer camera broadcasts when side-by-side or wipe mode is active
  useEffect(() => {
    if (!syncGroup) return;
    return cameraSyncBus.subscribe(viewerId, (pos, look) => {
      isRemoteSyncRef.current = true;
      animatingRef.current = false;
      camera.position.copy(pos);
      if (controlsRef.current) {
        controlsRef.current.target.copy(look);
        controlsRef.current.update();
      }
      isRemoteSyncRef.current = false;
    });
  }, [syncGroup, viewerId, camera]);

  // Expose synchronous WebGL 6-view snapshot capture for comparison sheet export
  useEffect(() => {
    if (!captureHooksRef) return;
    const renderPresets = (presets: CameraPresetId[], suffix = "") => {
      const shots: Record<string, string> = {};
      for (const p of presets) {
        const cfg = CAMERA_PRESET_VECTORS[p];
        camera.position.set(...cfg.pos);
        if (controlsRef.current) {
          controlsRef.current.target.set(...cfg.target);
          controlsRef.current.update();
        } else {
          camera.lookAt(...cfg.target);
        }
        gl.render(scene, camera);
        shots[`${p}${suffix}`] = gl.domElement.toDataURL("image/png");
      }
      return shots;
    };

    captureHooksRef.current = {
      capturePresets: async (presets: CameraPresetId[]) => {
        const savedPos = camera.position.clone();
        const savedTarget = controlsRef.current
          ? controlsRef.current.target.clone()
          : new THREE.Vector3(0, 4, 20);
        const shots = renderPresets(presets);
        camera.position.copy(savedPos);
        if (controlsRef.current) {
          controlsRef.current.target.copy(savedTarget);
          controlsRef.current.update();
        }
        gl.render(scene, camera);
        return shots;
      },
      captureBeforeAfterPresets: async (presets: CameraPresetId[]) => {
        const savedPos = camera.position.clone();
        const savedTarget = controlsRef.current
          ? controlsRef.current.target.clone()
          : new THREE.Vector3(0, 4, 20);

        const posAttr = geometry.getAttribute("position") as THREE.BufferAttribute;
        const arr = posAttr.array as Float32Array;

        arr.set(basePositions);
        posAttr.needsUpdate = true;
        recomputeNormals(geometry);
        const beforeShots = renderPresets(presets, "_before");

        arr.set(activePositions);
        posAttr.needsUpdate = true;
        recomputeNormals(geometry);
        const afterShots = renderPresets(presets, "_after");

        camera.position.copy(savedPos);
        if (controlsRef.current) {
          controlsRef.current.target.copy(savedTarget);
          controlsRef.current.update();
        }
        gl.render(scene, camera);
        return { ...beforeShots, ...afterShots };
      },
    };
    return () => {
      if (captureHooksRef) captureHooksRef.current = null;
    };
  }, [captureHooksRef, camera, gl, scene, geometry, basePositions, activePositions]);

  useFrame((_, delta) => {
    if (!animatingRef.current || !controlsRef.current) return;
    const alpha = 1 - Math.exp(-10 * delta);
    camera.position.lerp(targetPosRef.current, alpha);
    controlsRef.current.target.lerp(targetLookRef.current, alpha);
    controlsRef.current.update();
    if (
      camera.position.distanceTo(targetPosRef.current) < 0.6 &&
      controlsRef.current.target.distanceTo(targetLookRef.current) < 0.4
    ) {
      camera.position.copy(targetPosRef.current);
      controlsRef.current.target.copy(targetLookRef.current);
      controlsRef.current.update();
      animatingRef.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={160}
      maxDistance={720}
      onStart={() => {
        // User always retains immediate control — stop preset animation on drag/wheel
        animatingRef.current = false;
      }}
      onChange={() => {
        if (syncGroup && !isRemoteSyncRef.current && controlsRef.current) {
          cameraSyncBus.broadcast(viewerId, camera.position, controlsRef.current.target);
        }
      }}
    />
  );
};

const DeformableHeadScene: React.FC<HeadMeshCanvasProps> = (props) => {
  const {
    mesh,
    weights,
    landmarkMap,
    editedPositions,
    basePositions,
    displacementsMm,
    variant,
    activeToolId,
    showTexture,
    showWireframe,
    showLandmarks,
    showMaskOverlay,
    showCalipers,
    overlayOpacity,
    heatmapPalette,
    heatmapRangeMm,
  } = props;

  const { gl } = useThree();
  useEffect(() => {
    if (props.canvasRefOut) {
      props.canvasRefOut.current = gl.domElement;
    }
  }, [gl, props.canvasRefOut]);

  const activePositions = variant === "original" ? basePositions : editedPositions;

  // Build base BufferGeometry once per loaded mesh and dispose cleanly on unmount
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(new Float32Array(activePositions), 3);
    const normAttr = new THREE.BufferAttribute(new Float32Array(mesh.normals), 3);
    const uvAttr = new THREE.BufferAttribute(new Float32Array(mesh.uvs), 2);
    const colArr = new Float32Array(mesh.vertex_count * 3);
    colArr.fill(1);
    const colAttr = new THREE.BufferAttribute(colArr, 3);

    g.setAttribute("position", posAttr);
    g.setAttribute("normal", normAttr);
    g.setAttribute("uv", uvAttr);
    g.setAttribute("color", colAttr);
    g.setIndex(mesh.indices);
    recomputeNormals(g);
    g.computeBoundingSphere();
    return g;
  }, [mesh]);

  useEffect(() => {
    return () => {
      geometry.dispose();
    };
  }, [geometry]);

  // Baseline wireframe geometry for Ghost Overlay comparison mode
  const baseOverlayGeo = useMemo(() => {
    if (variant !== "overlay") return null;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(basePositions), 3));
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(mesh.normals), 3));
    g.setIndex(mesh.indices);
    return g;
  }, [variant, basePositions, mesh]);

  useEffect(() => {
    return () => {
      baseOverlayGeo?.dispose();
    };
  }, [baseOverlayGeo]);

  // Load photographic skin texture with sRGB color space
  const skinTexture = useMemo(() => {
    if (!mesh.texture_url) return null;
    const loader = new THREE.TextureLoader();
    const tex = loader.load(mesh.texture_url);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    return tex;
  }, [mesh.texture_url]);

  useEffect(() => {
    return () => {
      skinTexture?.dispose();
    };
  }, [skinTexture]);

  // Update vertex positions & heatmap/mask vertex colors imperatively on slider changes (zero allocation!)
  useEffect(() => {
    const posAttr = geometry.getAttribute("position") as THREE.BufferAttribute;
    const arr = posAttr.array as Float32Array;
    arr.set(activePositions);
    posAttr.needsUpdate = true;
    recomputeNormals(geometry);

    const colAttr = geometry.getAttribute("color") as THREE.BufferAttribute;
    const colArr = colAttr.array as Float32Array;
    const nVerts = mesh.vertex_count;

    if (variant === "heatmap") {
      for (let i = 0; i < nVerts; i++) {
        const [r, g, b] = mapHeatmapColor(displacementsMm[i], heatmapRangeMm, heatmapPalette);
        colArr[i * 3] = r;
        colArr[i * 3 + 1] = g;
        colArr[i * 3 + 2] = b;
      }
    } else if (showMaskOverlay && activeToolId && weights.weights[activeToolId]) {
      const wArr = weights.weights[activeToolId];
      for (let i = 0; i < nVerts; i++) {
        const w = wArr[i];
        // Blend cyan clinical mask tint cleanly onto nasal region
        colArr[i * 3] = 1.0 - 0.72 * w;
        colArr[i * 3 + 1] = 1.0 - 0.12 * w;
        colArr[i * 3 + 2] = 1.0;
      }
    } else {
      colArr.fill(1.0);
    }
    colAttr.needsUpdate = true;
  }, [
    geometry,
    activePositions,
    displacementsMm,
    variant,
    showMaskOverlay,
    activeToolId,
    weights,
    heatmapPalette,
    heatmapRangeMm,
    mesh.vertex_count,
  ]);

  const useTex = showTexture && variant !== "heatmap" && skinTexture !== null;

  // Live landmark dots & 3D caliper line points tracking activePositions in real time
  const landmarksList = useMemo(() => {
    if (!showLandmarks) return [];
    if (landmarkMap) {
      return Object.entries(landmarkMap).map(([name, idx]) => {
        const k = idx * 3;
        return [name, [activePositions[k], activePositions[k + 1], activePositions[k + 2]]] as const;
      });
    }
    return Object.entries(mesh.landmarks_3d);
  }, [showLandmarks, landmarkMap, activePositions, mesh.landmarks_3d]);

  const caliperLines = useMemo(() => {
    if (!showCalipers) return [];
    const get = (k: keyof LandmarkIndexMap): [number, number, number] | null => {
      if (landmarkMap && k in landmarkMap) {
        const idx = landmarkMap[k] * 3;
        return [activePositions[idx], activePositions[idx + 1], activePositions[idx + 2]];
      }
      const p = mesh.landmarks_3d[k];
      return p && p.length >= 3 ? [p[0], p[1], p[2]] : null;
    };
    const pairs: Array<{ pts: [number, number, number][]; color: string }> = [];
    const g = get("glabella");
    const n = get("nasion");
    const d = get("dorsum_mid");
    const t = get("nose_tip");
    const c = get("columella_mid");
    const s = get("subnasale");
    const ul = get("upper_lip");
    const ar = get("alar_right");
    const al = get("alar_left");
    const br = get("bridge_right");
    const bl = get("bridge_left");

    if (g && n && d) pairs.push({ pts: [g, n, d], color: "#22d3ee" });
    if (c && s && ul) pairs.push({ pts: [c, s, ul], color: "#22c55e" });
    if (n && t) pairs.push({ pts: [n, t], color: "#f59e0b" });
    if (ar && al) pairs.push({ pts: [ar, al], color: "#38bdf8" });
    if (br && bl) pairs.push({ pts: [br, bl], color: "#a7f3d0" });
    return pairs;
  }, [showCalipers, landmarkMap, activePositions, mesh.landmarks_3d]);

  return (
    <>
      <CameraRig
        viewerId={props.viewerId}
        cameraPreset={props.cameraPreset}
        cameraRequestNonce={props.cameraRequestNonce}
        syncGroup={Boolean(props.syncGroup)}
        geometry={geometry}
        basePositions={basePositions}
        activePositions={activePositions}
        captureHooksRef={props.captureHooksRef}
      />

      {/* Balanced neutral 3-point clinical studio lighting */}
      <ambientLight intensity={0.78} color="#fff9f5" />
      <directionalLight position={[180, 220, 340]} intensity={1.05} color="#ffffff" />
      <directionalLight position={[-220, 120, 240]} intensity={0.65} color="#f1f5f9" />
      <directionalLight position={[0, -180, 180]} intensity={0.45} color="#f8fafc" />
      <directionalLight position={[0, 120, -280]} intensity={0.35} color="#cbd5e1" />

      <mesh geometry={geometry}>
        <meshStandardMaterial
          // three.js compiles map/vertexColors into the shader; toggling them needs a new material,
          // otherwise the old (untextured) program renders the white base colour.
          key={`${useTex && !showWireframe ? "tex" : "plain"}-${variant === "heatmap" || showMaskOverlay ? "vc" : "novc"}`}
          map={useTex && !showWireframe ? skinTexture : null}
          color={useTex ? "#ffffff" : variant === "heatmap" ? "#ffffff" : "#dfb9a5"}
          vertexColors={variant === "heatmap" || showMaskOverlay}
          roughness={0.72}
          metalness={0.02}
          polygonOffset={showWireframe}
          polygonOffsetFactor={1}
          polygonOffsetUnits={1}
        />
      </mesh>

      {showWireframe && (
        <mesh geometry={geometry}>
          <meshBasicMaterial color="#33586a" wireframe depthWrite={false} />
        </mesh>
      )}

      {variant === "overlay" && baseOverlayGeo && (
        <mesh geometry={baseOverlayGeo}>
          <meshBasicMaterial
            color="#22d3ee"
            transparent
            opacity={overlayOpacity}
            wireframe
            depthWrite={false}
          />
        </mesh>
      )}

      {showLandmarks &&
        landmarksList.map(([name, pt]) => (
          <mesh key={name} position={[pt[0], pt[1], pt[2]]}>
            <sphereGeometry args={[1.45, 12, 12]} />
            <meshBasicMaterial color={name.includes("nose") || name.includes("alar") || name === "nasion" || name === "supratip" ? "#22d3ee" : "#f59e0b"} />
          </mesh>
        ))}

      {showCalipers &&
        caliperLines.map((line, i) => (
          <Line
            key={i}
            points={line.pts.map(([x, y, z]) => [x, y, z + 1.2] as [number, number, number])}
            color={line.color}
            lineWidth={2.2}
          />
        ))}
    </>
  );
};

export const HeadMeshCanvas: React.FC<HeadMeshCanvasProps> = (props) => {
  return (
    <Canvas
      className="w-full h-full"
      dpr={[1, 2]}
      camera={{ fov: 32, near: 10, far: 2500, position: CAMERA_PRESET_VECTORS.front.pos }}
      gl={{
        antialias: true,
        preserveDrawingBuffer: true,
        toneMapping: THREE.ACESFilmicToneMapping,
        toneMappingExposure: 1.0,
        outputColorSpace: THREE.SRGBColorSpace,
      }}
    >
      <DeformableHeadScene {...props} />
    </Canvas>
  );
};
