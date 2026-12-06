import { create } from "zustand";
import type {
  ActiveStage,
  CameraPresetId,
  ComparisonMode,
  ExperimentalOptions,
  HealthStatus,
  HeatmapPalette,
  JobProgressEvent,
  Language,
  MeshPayload,
  ModelInfo,
  ThemeMode,
  UploadValidationResponse,
  WeightsPayload,
  WorkflowInfo,
  WorkflowSettingValues,
} from "../types";

export type SliderMap = Record<string, number>;

const EMPTY_SLIDERS: SliderMap = {
  dorsal_hump: 0,
  tip_projection: 0,
  tip_rotation: 0,
  tip_width: 0,
  alar_base_width: 0,
  bridge_width: 0,
  radix_height: 0,
  nose_length: 0,
  columella: 0,
  nostril_flare: 0,
  crooked_nose_correction: 0,
  supratip_break: 0,
};

interface AppState {
  language: Language;
  theme: ThemeMode;
  activeStage: ActiveStage;
  health: HealthStatus | null;
  models: ModelInfo[];
  workflows: WorkflowInfo[];
  experimentalOptions: ExperimentalOptions;
  modelManagerOpen: boolean;
  licensesModalOpen: boolean;

  // Upload & workflow selection
  uploadSession: UploadValidationResponse | null;
  uploading: boolean;
  uploadError: string | null;

  selectedWorkflowId: string;
  customBackboneId: string;
  customFittingId: string;
  textureResolution: number;
  allowBaselineFallback: boolean;
  /** Per-workflow overrides of tunable parameters (only values that differ from the default). */
  workflowSettings: Record<string, WorkflowSettingValues>;

  // Active reconstruction job
  activeJobId: string | null;
  jobProgress: JobProgressEvent | null;
  meshPayload: MeshPayload | null;
  weightsPayload: WeightsPayload | null;

  // Studio & Rhinoplasty controls
  sliders: SliderMap;
  history: SliderMap[];
  historyIndex: number;
  activeToolId: string | null;
  cameraPreset: CameraPresetId;
  cameraRequestNonce: number;

  comparisonMode: ComparisonMode;
  wipePercent: number;
  overlayOpacity: number;
  heatmapPalette: HeatmapPalette;
  heatmapRangeMm: number;

  showTexture: boolean;
  showWireframe: boolean;
  showLandmarks: boolean;
  showMaskOverlay: boolean;
  showCalipers: boolean;
  isFullscreen: boolean;
  customIpdMm: number | null;

  // Actions
  setLanguage: (lang: Language) => void;
  setTheme: (theme: ThemeMode) => void;
  setActiveStage: (stage: ActiveStage) => void;
  setHealth: (health: HealthStatus) => void;
  setModels: (models: ModelInfo[]) => void;
  setWorkflowsData: (workflows: WorkflowInfo[], opts: ExperimentalOptions) => void;
  setModelManagerOpen: (open: boolean) => void;
  setLicensesModalOpen: (open: boolean) => void;

  setUploadSession: (res: UploadValidationResponse | null) => void;
  setUploading: (flag: boolean) => void;
  setUploadError: (err: string | null) => void;

  setSelectedWorkflowId: (id: string) => void;
  setCustomBackboneId: (id: string) => void;
  setCustomFittingId: (id: string) => void;
  setTextureResolution: (res: number) => void;
  setAllowBaselineFallback: (allow: boolean) => void;
  setWorkflowSetting: (workflowId: string, key: string, value: number | boolean, defaultValue: number | boolean) => void;
  resetWorkflowSettings: (workflowId: string) => void;

  setActiveJobId: (id: string | null) => void;
  setJobProgress: (evt: JobProgressEvent | null) => void;
  setStudioData: (mesh: MeshPayload, weights: WeightsPayload) => void;
  clearSubjectData: () => void;

  setSliderValue: (toolId: string, value: number, commitHistory?: boolean) => void;
  commitHistorySnapshot: () => void;
  undo: () => void;
  redo: () => void;
  resetSliders: () => void;

  selectToolAndCamera: (toolId: string, refView: CameraPresetId) => void;
  setCameraPreset: (preset: CameraPresetId) => void;
  setComparisonMode: (mode: ComparisonMode) => void;
  setWipePercent: (pct: number) => void;
  setOverlayOpacity: (op: number) => void;
  setHeatmapPalette: (pal: HeatmapPalette) => void;
  setHeatmapRangeMm: (mm: number) => void;

  toggleFlag: (
    flag: "showTexture" | "showWireframe" | "showLandmarks" | "showMaskOverlay" | "showCalipers" | "isFullscreen"
  ) => void;
  setCustomIpdMm: (mm: number | null) => void;
}

const WORKFLOW_SETTINGS_KEY = "noselab.workflowSettings.v1";

function loadWorkflowSettings(): Record<string, WorkflowSettingValues> {
  try {
    const raw = window.localStorage.getItem(WORKFLOW_SETTINGS_KEY);
    const parsed = raw ? JSON.parse(raw) : {};
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function saveWorkflowSettings(value: Record<string, WorkflowSettingValues>): void {
  try {
    window.localStorage.setItem(WORKFLOW_SETTINGS_KEY, JSON.stringify(value));
  } catch {
    /* storage full or disabled: settings still apply for this session */
  }
}

export const useAppStore = create<AppState>((set, get) => ({
  language: "tr",
  theme: "dark",
  activeStage: "upload",
  health: null,
  models: [],
  workflows: [],
  experimentalOptions: { backbones: [], fittings: [] },
  modelManagerOpen: false,
  licensesModalOpen: false,

  uploadSession: null,
  uploading: false,
  uploadError: null,

  selectedWorkflowId: "mediapipe_mv_fusion",
  customBackboneId: "mediapipe_mv",
  customFittingId: "canonical_nose_rbf",
  textureResolution: 2048,
  allowBaselineFallback: true,
  workflowSettings: loadWorkflowSettings(),

  activeJobId: null,
  jobProgress: null,
  meshPayload: null,
  weightsPayload: null,

  sliders: { ...EMPTY_SLIDERS },
  history: [{ ...EMPTY_SLIDERS }],
  historyIndex: 0,
  activeToolId: "dorsal_hump",
  cameraPreset: "front",
  cameraRequestNonce: 0,

  comparisonMode: "modified",
  wipePercent: 50,
  overlayOpacity: 0.45,
  heatmapPalette: "turbo",
  heatmapRangeMm: 4.5,

  showTexture: true,
  showWireframe: false,
  showLandmarks: false,
  showMaskOverlay: false,
  showCalipers: false,
  isFullscreen: false,
  customIpdMm: null,

  setLanguage: (language) => set({ language }),
  setTheme: (theme) => {
    document.documentElement.setAttribute("data-theme", theme);
    set({ theme });
  },
  setActiveStage: (activeStage) => set({ activeStage }),
  setHealth: (health) => set({ health }),
  setModels: (models) => set({ models }),
  setWorkflowsData: (workflows, experimentalOptions) => set({ workflows, experimentalOptions }),
  setModelManagerOpen: (modelManagerOpen) => set({ modelManagerOpen }),
  setLicensesModalOpen: (licensesModalOpen) => set({ licensesModalOpen }),

  setUploadSession: (uploadSession) => set({ uploadSession }),
  setUploading: (uploading) => set({ uploading }),
  setUploadError: (uploadError) => set({ uploadError }),

  setSelectedWorkflowId: (selectedWorkflowId) => set({ selectedWorkflowId }),
  setCustomBackboneId: (customBackboneId) => set({ customBackboneId }),
  setCustomFittingId: (customFittingId) => set({ customFittingId }),
  setTextureResolution: (textureResolution) => set({ textureResolution }),
  setAllowBaselineFallback: (allowBaselineFallback) => set({ allowBaselineFallback }),
  setWorkflowSetting: (workflowId, key, value, defaultValue) =>
    set((state) => {
      const current = { ...(state.workflowSettings[workflowId] ?? {}) };
      if (value === defaultValue) delete current[key];
      else current[key] = value;
      const workflowSettings = { ...state.workflowSettings, [workflowId]: current };
      saveWorkflowSettings(workflowSettings);
      return { workflowSettings };
    }),
  resetWorkflowSettings: (workflowId) =>
    set((state) => {
      const workflowSettings = { ...state.workflowSettings };
      delete workflowSettings[workflowId];
      saveWorkflowSettings(workflowSettings);
      return { workflowSettings };
    }),

  setActiveJobId: (activeJobId) => set({ activeJobId }),
  setJobProgress: (jobProgress) => set({ jobProgress }),
  setStudioData: (meshPayload, weightsPayload) =>
    set({
      meshPayload,
      weightsPayload,
      customIpdMm: null,
      sliders: { ...EMPTY_SLIDERS },
      history: [{ ...EMPTY_SLIDERS }],
      historyIndex: 0,
      activeStage: "studio",
      cameraPreset: "front",
      cameraRequestNonce: get().cameraRequestNonce + 1,
    }),

  clearSubjectData: () => {
    set({
      uploadSession: null,
      activeJobId: null,
      jobProgress: null,
      meshPayload: null,
      weightsPayload: null,
      customIpdMm: null,
      sliders: { ...EMPTY_SLIDERS },
      history: [{ ...EMPTY_SLIDERS }],
      historyIndex: 0,
      activeStage: "upload",
    });
  },

  setSliderValue: (toolId, value, commitHistory = false) =>
    set((s) => {
      const next = { ...s.sliders, [toolId]: value };
      if (!commitHistory) {
        return { sliders: next };
      }
      const sliced = s.history.slice(0, s.historyIndex + 1);
      const last = sliced[sliced.length - 1];
      if (last && last[toolId] === value) {
        return { sliders: next };
      }
      const nextHist = [...sliced, next].slice(-50);
      return { sliders: next, history: nextHist, historyIndex: nextHist.length - 1 };
    }),

  commitHistorySnapshot: () =>
    set((s) => {
      const sliced = s.history.slice(0, s.historyIndex + 1);
      const last = sliced[sliced.length - 1];
      const changed = !last || Object.keys(s.sliders).some((k) => s.sliders[k] !== last[k]);
      if (!changed) return {};
      const nextHist = [...sliced, { ...s.sliders }].slice(-50);
      return { history: nextHist, historyIndex: nextHist.length - 1 };
    }),

  undo: () =>
    set((s) => {
      if (s.historyIndex <= 0) return {};
      const idx = s.historyIndex - 1;
      return { historyIndex: idx, sliders: { ...s.history[idx] } };
    }),

  redo: () =>
    set((s) => {
      if (s.historyIndex >= s.history.length - 1) return {};
      const idx = s.historyIndex + 1;
      return { historyIndex: idx, sliders: { ...s.history[idx] } };
    }),

  resetSliders: () =>
    set((s) => {
      const next = { ...EMPTY_SLIDERS };
      const sliced = s.history.slice(0, s.historyIndex + 1);
      const nextHist = [...sliced, next].slice(-50);
      return { sliders: next, history: nextHist, historyIndex: nextHist.length - 1 };
    }),

  selectToolAndCamera: (toolId, refView) =>
    set((s) => ({
      activeToolId: toolId,
      cameraPreset: refView,
      cameraRequestNonce: s.cameraRequestNonce + 1,
    })),

  setCameraPreset: (preset) =>
    set((s) => ({
      cameraPreset: preset,
      cameraRequestNonce: s.cameraRequestNonce + 1,
    })),

  setComparisonMode: (comparisonMode) => set({ comparisonMode }),
  setWipePercent: (pct) => set({ wipePercent: Math.max(5, Math.min(95, pct)) }),
  setOverlayOpacity: (overlayOpacity) => set({ overlayOpacity }),
  setHeatmapPalette: (heatmapPalette) => set({ heatmapPalette }),
  setHeatmapRangeMm: (heatmapRangeMm) => set({ heatmapRangeMm }),

  toggleFlag: (flag) => set((s) => ({ [flag]: !s[flag] } as Partial<AppState>)),
  setCustomIpdMm: (customIpdMm) => set({ customIpdMm }),
}));
