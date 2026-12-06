import * as THREE from "three";
import type { CameraPresetId } from "../../types";

export const CAMERA_PRESET_VECTORS: Record<
  CameraPresetId,
  { pos: [number, number, number]; target: [number, number, number] }
> = {
  front: { pos: [0, 8, 410], target: [0, 4, 20] },
  right_diagonal: { pos: [-275, 10, 295], target: [0, 4, 20] },
  right_profile: { pos: [-405, 8, 22], target: [0, 4, 20] },
  left_diagonal: { pos: [275, 10, 295], target: [0, 4, 20] },
  left_profile: { pos: [405, 8, 22], target: [0, 4, 20] },
  bottom: { pos: [0, -355, 185], target: [0, -8, 65] },
};

type SyncListener = (pos: THREE.Vector3, target: THREE.Vector3) => void;

class CameraSyncBus {
  private listeners = new Map<string, SyncListener>();

  subscribe(id: string, fn: SyncListener): () => void {
    this.listeners.set(id, fn);
    return () => {
      this.listeners.delete(id);
    };
  }

  broadcast(sourceId: string, pos: THREE.Vector3, target: THREE.Vector3): void {
    for (const [id, fn] of this.listeners.entries()) {
      if (id !== sourceId) {
        fn(pos, target);
      }
    }
  }
}

export const cameraSyncBus = new CameraSyncBus();
