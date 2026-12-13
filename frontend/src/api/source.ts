import { useMemo } from "react";
import type { ActivationVector, ProbeView, PredictResult, Readout, SteerResult, TrainConfig, TrainSnapshot, Annotation, AnnotationCreate, AnnotationUpdate, ConditionKey, Dataset, Geometry, Page, Sample } from "../types/api";
import { useSettings } from "../stores/settingsStore";
import { staticSource } from "./staticSource";
import { ApiSource } from "./apiSource";

/** Everything the screens need from data, in either mode. */
export interface DataSource {
  readonly label: "static" | "api";
  listDatasets(): Promise<Dataset[]>;
  listSamples(datasetId: string, page: Page): Promise<Sample[]>;
  getSample(id: string): Promise<Sample>;
  fileUrl(sample: Sample, condition: ConditionKey): string;
  listAnnotations(sampleId: string): Promise<Annotation[]>;
  createAnnotation(a: AnnotationCreate): Promise<Annotation>;
  updateAnnotation(id: string, patch: AnnotationUpdate): Promise<Annotation>;
  deleteAnnotation(id: string): Promise<void>;
  exportAnnotations(): Promise<Annotation[]>;
  importAnnotations(list: Annotation[]): Promise<number>;
  /** Ask the vision model what a box contains; the answer comes back as a `model` annotation. */
  describeRegion(sampleId: string, geometry: Geometry): Promise<Annotation>;
  /** The region's activation: tokens under the box mean-pooled at hidden_states[layer] (21 = the read-out layer). */
  getActivations(sampleId: string, geometry: Geometry, layer: number): Promise<ActivationVector>;
  /** HW2: classify a drawn region with the trained MLP (needs the backend and the GPU model server). */
  predictRegion(sampleId: string, geometry: Geometry): Promise<PredictResult>;
  /** Every stage of the probe for one region: input vector, hidden activations, output. */
  probeRegion(sampleId: string, geometry: Geometry): Promise<ProbeView>;
  /** HW4: the two probes and the NLA (MapNLA and unaligned) on one drawn region (needs the backend and the GPU model server). */
  readoutRegion(sampleId: string, geometry: Geometry, condition?: ConditionKey): Promise<Readout>;
  /** HW4: steer the VLM along the edit of an explanation and ask it about the red box again. */
  steerRegion(sampleId: string, geometry: Geometry, explanation: string, edited: string, alpha: number, condition?: ConditionKey): Promise<SteerResult>;
  /** HW2 optional: train a classifier in the backend with chosen settings and watch it live. */
  startTraining(cfg: TrainConfig): Promise<TrainSnapshot>;
  getTraining(id: string): Promise<TrainSnapshot>;
  cancelTraining(id: string): Promise<TrainSnapshot>;
  useTrainedModel(id: string): Promise<{ in_use: string | null }>;
  resetModel(): Promise<{ in_use: string | null }>;
}

export function useDataSource(): DataSource {
  const mode = useSettings((s) => s.mode);
  const apiBase = useSettings((s) => s.apiBase);
  return useMemo(() => (mode === "api" ? new ApiSource(apiBase) : staticSource), [mode, apiBase]);
}

/** Part of every query key, so switching mode or backend refetches. */
export function useSourceKey(): string {
  const mode = useSettings((s) => s.mode);
  const apiBase = useSettings((s) => s.apiBase);
  return `${mode}:${apiBase}`;
}

export function newId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) return crypto.randomUUID();
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}
