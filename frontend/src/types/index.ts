export type Language = "tr" | "en";
export type ThemeMode = "dark" | "light";
export type ActiveStage = "upload" | "processing" | "studio";

export type CameraPresetId =
  | "front"
  | "right_diagonal"
  | "right_profile"
  | "left_diagonal"
  | "left_profile"
  | "bottom";

export type ComparisonMode =
  | "modified"
  | "original"
  | "side_by_side"
  | "wipe"
  | "overlay"
  | "heatmap";

export type HeatmapPalette = "turbo" | "viridis";

export interface HealthStatus {
  status: "ok";
  cuda_available: boolean;
  gpu_name: string | null;
  gpu_vram_total_mb: number | null;
  gpu_vram_free_mb: number | null;
  cuda_version: string | null;
  torch_version: string;
  device_selected: string;
  precision_selected: string;
  model_root: string;
  model_root_configured: string;
  model_root_using_fallback: boolean;
  model_root_hint: string | null;
  disk_free_gb: number;
  ready_workflows: number;
  total_workflows: number;
}

export interface CheckpointStatus {
  filename: string;
  path: string;
  resolved_path: string;
  exists: boolean;
  valid: boolean;
  size_mb: number | null;
  actual_size_mb: number | null;
  url: string | null;
  download_page: string | null;
  required: boolean;
  auto_downloadable: boolean;
  requires_auth: boolean;
  requires_manual: boolean;
  status: string;
  message: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  provider: string;
  type: string;
  repository: string | null;
  third_party_dir: string | null;
  device: string;
  min_vram_mb: number;
  license: string;
  commercial_use: boolean;
  notes: string | null;
  dependencies: string[];
  requires_native_sdk: string | null;
  status: {
    model_id: string;
    available: boolean;
    status: string;
    hardware_compatible: boolean;
    hardware_message: string | null;
    missing_dependencies: string[];
    checkpoints: CheckpointStatus[];
    instructions: string | null;
  };
}

export interface WorkflowInfo {
  id: string;
  order: number;
  name: string;
  provider: string;
  category: "direct" | "geometry" | "hybrid";
  priority: "S" | "A";
  experimental: boolean;
  backbone_id: string | null;
  fitting_id: string | null;
  purpose_en: string;
  purpose_tr: string;
  dependencies: string[];
  supported_inputs: string[];
  estimated_time_sec: number;
  estimated_vram_mb: number;
  topology_id: string;
  ready: boolean;
  auto_downloadable: boolean;
  missing_models: string[];
  status_summary: string;
  last_measured_time_sec: number | null;
  last_measured_vram_mb: number | null;
  settings: WorkflowSettingSpec[];
}

/** A tunable parameter of a workflow, declared in backend/reconstruction/workflow_settings.py. */
export interface WorkflowSettingSpec {
  key: string;
  type: "float" | "int" | "bool";
  default: number | boolean;
  scope: "geometry" | "model";
  group: "full_head" | "model";
  label_en: string;
  label_tr: string;
  help_en: string;
  help_tr: string;
  min: number | null;
  max: number | null;
  step: number | null;
}

export type WorkflowSettingValues = Record<string, number | boolean>;

export interface ExperimentalOptions {
  backbones: Array<{ id: string; label: string }>;
  fittings: Array<{ id: string; label: string }>;
}

export interface LocalizedMessage {
  code: string;
  severity: "info" | "warning" | "error";
  en: string;
  tr: string;
}

export const MAX_UPLOAD_PHOTOS = 10;

export type SlotName = "front" | "right_45" | "left_45" | "right_90" | "left_90" | "video";

export interface ImageValidationResult {
  slot: string;
  filename: string;
  valid: boolean;
  face_detected: boolean;
  landmark_source?: string | null;
  width: number;
  height: number;
  blur_score: number;
  brightness: number;
  face_coverage: number;
  pose: { yaw: number; pitch: number; roll: number } | null;
  messages: LocalizedMessage[];
  preview_url: string | null;
}

export interface VideoValidationResult {
  filename: string;
  valid: boolean;
  duration_sec: number;
  fps: number;
  total_frames: number;
  extracted_candidates: number;
  selected_frames: number;
  covered_yaw_angles: number[];
  messages: LocalizedMessage[];
}

export interface UploadValidationResponse {
  upload_id: string;
  valid_for_reconstruction: boolean;
  mandatory_complete: boolean;
  has_video: boolean;
  total_usable_views: number;
  images: ImageValidationResult[];
  video: VideoValidationResult | null;
  messages: LocalizedMessage[];
}

export interface JobProgressEvent {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  stage_label_en: string;
  stage_label_tr: string;
  progress: number;
  elapsed_sec: number;
  estimated_remaining_sec: number | null;
  peak_gpu_memory_mb: number;
  error: string | null;
  missing_dependencies: Array<Record<string, string>>;
}

export interface JobSummary {
  job_id: string;
  upload_id: string | null;
  workflow_id: string;
  workflow_name: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  stage: string;
  progress: number;
  elapsed_sec: number;
  inference_time_sec: number | null;
  total_processing_time_sec: number | null;
  peak_gpu_memory_mb: number;
  error: string | null;
  missing_dependencies: Array<Record<string, string>>;
  mesh_available: boolean;
  weights_available: boolean;
  texture_available: boolean;
}

export interface MeshPayload {
  job_id: string;
  topology_id: string;
  vertex_count: number;
  triangle_count: number;
  scale_to_mm: number;
  calibrated: boolean;
  positions: number[];
  normals: number[];
  uvs: number[];
  indices: number[];
  landmarks_3d: Record<string, number[]>;
  landmark_indices?: Record<string, number>;
  texture_url: string | null;
  observed_mask_url: string | null;
  metadata: {
    workflow_id?: string;
    workflow_name?: string;
    model_name?: string;
    input_views?: number;
    scale?: { ipd_assumed_mm?: number };
    has_video?: boolean;
    texture_resolution?: number;
    texture_coverage_ratio?: number;
    inference_time_sec?: number;
    mean_reprojection_error_px?: number;
    mesh_stats?: {
      vertex_count: number;
      triangle_count: number;
      invalid_triangles: number;
      completeness_score: number;
      watertight: boolean;
    };
    licenses?: Array<{
      id: string;
      name: string;
      license: string;
      commercial_use: boolean;
    }>;
  };
}

export interface NoseToolSpec {
  id: string;
  order: number;
  name_en: string;
  name_tr: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  default: number;
  priority: "mandatory" | "additional";
  reference_view: CameraPresetId;
  secondary_view: CameraPresetId | null;
  symmetric: boolean;
  description_en: string;
  description_tr: string;
}

export interface WeightsPayload {
  job_id: string;
  topology_id: string;
  vertex_count: number;
  tools: NoseToolSpec[];
  weights: Record<string, number[]>;
  anchors: Record<string, number[]>;
  midline_deviation_x: number[];
}

export interface AnatomicalMetrics {
  nasofrontal_angle_deg: number;
  nasolabial_angle_deg: number;
  nose_length_mm: number;
  tip_projection_mm: number;
  tip_width_mm: number;
  alar_base_width_mm: number;
  bridge_width_mm: number;
  max_displacement_mm: number;
}

export interface MeasurementsComparison {
  original: AnatomicalMetrics;
  modified: AnatomicalMetrics;
  delta: AnatomicalMetrics;
}

export interface ExportResponse {
  job_id: string;
  export_id: string;
  files: Array<{
    name: string;
    label_en: string;
    label_tr: string;
    size_bytes: number;
    download_url: string;
  }>;
  bundle_zip_url: string | null;
  measurements: Record<string, unknown>;
}
