// Mirrors backend/app/schemas.py and the manifest written by scripts/export_sample.py.
export type ConditionKey = "orig" | "content_swap" | "context_swap" | "box_blank";

export interface Condition { key: ConditionKey; label: string; note?: string }
export interface Arm { key: string; label: string; short: string; colour: string; note?: string }
export interface Verdict { mention: "yes" | "no"; evidence: string }
export interface DonorInfo { key?: number; image_id?: number; phrase?: string; head?: string; box?: number[] }

export interface Sample {
  id: string;
  index: number;
  key: number;
  image_id: number;
  phrase: string;
  head: string;
  box: number[]; // [x, y, w, h] in image pixels
  image_size: number[] | null; // [w, h]
  n_tokens: number | null;
  donor: DonorInfo;
  context_image_id: number | null;
  images: Partial<Record<ConditionKey, string>>;
  gold: string | null;
  donor_gold: string | null;
  readouts: Record<string, Partial<Record<ConditionKey, string>>>;
  judge: Record<string, Partial<Record<ConditionKey, { orig: Verdict | null; donor: Verdict | null }>>>;
}

export interface Dataset {
  id: string;
  name: string;
  kind: string;
  description: string;
  conditions: Condition[];
  arms: Arm[];
  n_samples: number;
}

export interface Manifest {
  version: number;
  datasets: (Omit<Dataset, "n_samples"> & { samples: Sample[] })[];
}

export type Geometry =
  | { type: "bbox"; x: number; y: number; w: number; h: number } // normalised 0..1
  | { type: "point"; x: number; y: number }
  | { type: "tag"; arm: string; condition: ConditionKey; value: "yes" | "no" };

export type AnnotationSource = "human" | "model";

export interface Annotation {
  id: string;
  sample_id: string;
  label: string;
  note?: string;
  geometry: Geometry;
  source: AnnotationSource;
  created_at: string;
}

export interface AnnotationCreate {
  id?: string;
  sample_id: string;
  label: string;
  note?: string;
  geometry: Geometry;
  source?: AnnotationSource;
  created_at?: string;
}

export interface AnnotationUpdate {
  label?: string;
  note?: string;
}

export interface ActivationVector {
  layer: number;
  dim: number; // size of the full pooled vector (3584 for Qwen2.5-VL-7B)
  reduced: number[]; // the pooled vector projected onto 64 principal components
  explained: number[]; // variance ratio each component explains
  basis: string; // how the components were fitted
  norm: number; // L2 norm of the full pooled vector
  top: { dim: number; value: number }[]; // the 8 largest full dimensions
  region_tokens: number[]; // flat indices (row-major on rows x cols) of the tokens that were pooled
  rows: number;
  cols: number;
  pooling?: string | null;
  model?: string | null;
}

export interface Health {
  status: string;
  datasets: number;
  samples: number;
  data_dir: string;
  model_url?: string | null;
  model_ready?: boolean;
  model_name?: string | null;
}
export interface DescribeResult { label: string; description: string; model: string; annotation: Annotation }
export interface Page { offset: number; limit: number; q?: string }

// ---- HW2: the region classifier ----
export interface TopClass { label: string; prob: number }
export interface PredictResult {
  top: TopClass[];
  model: { name: string; hidden: number[]; activation: string; dropout: number; test_acc?: number | null };
  n_tokens: number;
}
export interface DefaultPrediction { top: TopClass[]; head: string | null; true_class: string | null }
export interface SplitMetrics { loss?: number; acc: number; top5?: number; macro_f1?: number; recall_per_class?: number[] }
export interface EpochRow { epoch: number; train_loss: number; val_loss: number; train_acc: number; val_acc: number }
export interface ModelReport {
  classes: string[];
  n: { train: number; val: number; test: number };
  majority_class: string;
  majority: { train: SplitMetrics; val: SplitMetrics; test: SplitMetrics };
  models: Record<string, {
    config: { hidden: number[]; activation: string; dropout: number; lr: number; weight_decay: number; batch_size: number; epochs: number; patience: number };
    params: number;
    train: SplitMetrics; val: SplitMetrics; test: SplitMetrics;
    history: EpochRow[];
    grid: { config: { hidden: number[]; dropout: number; lr: number; weight_decay: number }; val_acc: number; val_loss: number; epochs: number }[];
  }>;
  test_gap_mlp_minus_softmax: { mean: number; ci95: [number, number]; n: number };
}

// ---- HW2 optional: interactive training ----
export interface TrainConfig {
  lr: number; epochs: number; hidden: number[]; activation: string; dropout: number;
  weight_decay: number; batch_size: number; n_train: number; patience: number;
}
export interface TrainSnapshot {
  id: string;
  status: "queued" | "running" | "done" | "cancelled" | "error";
  config: TrainConfig;
  rows: EpochRow[];
  result: null | {
    metrics: Record<"train" | "val" | "test", SplitMetrics>;
    examples: { phrase: string | null; true: string; pred: string; prob: number }[];
    n_train: number; params: number; epochs_run: number;
  };
  error: string | null;
  elapsed: number;
  in_use: boolean;
  stopping?: boolean;
}

// ---- "Visualize the probe": every stage for one region ----
export interface ProbeView {
  input: { dim: number; norm: number; chunk: number; preview: number[] };
  layers: { name: string; size: number; activation: string; values: number[]; active: number }[];
  sizes: number[];
  activation: string;
  dropout: number;
  output: { label: string; logit: number; prob: number }[];
  model: string;
  n_tokens: number;
  layer: number;
}

/** HW4: one region's layer-20 activation, as the two probes and the NLA read it. A probe entry is a string when it failed. */
export interface Readout {
  mapnla: string;
  unaligned: string;
  probes: { hw2: TopClass[] | string; hw3: TopClass[] | string };
  n_tokens: number | null;
  seconds?: number | null;
  model?: string;
  stages?: NlaView | null;
}
/** HW4 "Visualize the NLA": the region activation before and after MapNLA's AV-map (unit length, chunk means). */
export interface NlaView {
  input: { dim: number; norm: number; chunk: number; preview: number[] };
  mapped: { dim: number; norm: number; cosine: number; preview: number[] };
}
/** HW4: the VLM's answer about the red box without steering, along the edit's direction, and along a random direction. */
export interface SteerResult { before: string; after: string; control: string; alpha: number; question: string; seconds?: number }
/** HW4: precomputed read-outs of the default regions, shipped with the static site (data/readouts.json). */
export interface DefaultReadout extends Readout { true_class: string | null }
