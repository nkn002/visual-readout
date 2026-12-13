import { useEffect, useRef, useState } from "react";
import { useDataSource } from "../api/source";
import { useDefaultPredictions, useDefaultReadouts, useDescribeRegion, useImportAnnotations, usePredictRegion, useUpdateAnnotation } from "../api/hooks";
import { ReadoutPanel } from "./ReadoutPanel";
import { TopClasses } from "./TopClasses";
import { ProbeViewPanel } from "./ProbeViewPanel";
import { NlaViewPanel } from "./NlaViewPanel";
import { MentionTags } from "../features/annotate/MentionTags";
import type { Annotation, AnnotationCreate, Arm, ConditionKey, Dataset, Geometry, PredictResult, ProbeView, Sample, Verdict, Readout } from "../types/api";

interface Props {
  sample: Sample | null;
  dataset: Dataset | undefined;
  condition: ConditionKey;
  annotations: Annotation[];
  onCreate(a: AnnotationCreate): void;
  onDelete(id: string): void;
  draftLabel: string;
  setDraftLabel(s: string): void;
  showRegion: boolean;
  heatRegionId: string | null;
  heatLoading: boolean;
  setHeatRegion(id: string | null): void;
}

/** HW1 shows one arm: the released verbalizer with nothing trained. The other arms stay in the data for later homeworks. */
export function primaryArm(dataset: Dataset): Arm | undefined {
  return dataset.arms.find((a) => a.key === "affine-identity") ?? dataset.arms[0];
}

function Badge({ v }: { v: Verdict | null | undefined }) {
  if (!v) return null;
  return (
    <span className={`badge ${v.mention}`} title={v.evidence ? `Judge evidence: ${v.evidence}` : "Judge verdict"}>
      judge: {v.mention === "yes" ? "names it" : "misses it"}
    </span>
  );
}

/** The label as text; click to edit, Enter or blur saves, Escape cancels. */
function EditableLabel({ value, onSave }: { value: string; onSave(label: string): void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(value);
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => setDraft(value), [value]);
  useEffect(() => {
    if (editing) ref.current?.select();
  }, [editing]);
  const commit = () => {
    setEditing(false);
    const next = draft.trim();
    if (next && next !== value) onSave(next);
    else setDraft(value);
  };
  if (!editing)
    return (
      <button type="button" className="editable" title="Click to rename" onClick={() => setEditing(true)}>
        {value || "(no label)"}
      </button>
    );
  return (
    <input
      ref={ref}
      className="editing"
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") commit();
        if (e.key === "Escape") {
          setDraft(value);
          setEditing(false);
        }
      }}
      aria-label="Region label"
    />
  );
}

function describeGeometry(a: Annotation, size: number[] | null): string {
  const g = a.geometry;
  const [w, h] = size ?? [1, 1];
  if (g.type === "bbox") return `x ${Math.round(g.x * w)}, y ${Math.round(g.y * h)}, ${Math.round(g.w * w)}×${Math.round(g.h * h)} px`;
  if (g.type === "point") return `x ${Math.round(g.x * w)}, y ${Math.round(g.y * h)} px`;
  return "verdict on the default region's read-out";
}

export function Inspector(p: Props) {
  const { sample, dataset, condition, annotations, showRegion } = p;
  const src = useDataSource();
  const importMut = useImportAnnotations();
  const describe = useDescribeRegion(sample?.id);
  const update = useUpdateAnnotation(sample?.id);
  const predictMut = usePredictRegion(sample?.id);
  const defaults = useDefaultPredictions();
  const defaultReads = useDefaultReadouts();
  const [reads, setReads] = useState<Record<string, Readout | { error: string } | "loading">>({});
  const readOut = async (r: Annotation) => {
    setReads((m) => ({ ...m, [r.id]: "loading" }));
    try {
      const res = await src.readoutRegion(sample!.id, r.geometry, condition);
      setReads((m) => ({ ...m, [r.id]: res }));
    } catch (e) {
      setReads((m) => ({ ...m, [r.id]: { error: (e as Error).message } }));
    }
  };
  type Bbox = Extract<Geometry, { type: "bbox" }>;
  const [nla, setNla] = useState<{ label: string; box: Bbox; state: "loading" | "ready" | "error"; data?: Readout; error?: string } | null>(null);
  const showNla = async (label: string, box: Bbox, regionId?: string) => {
    setNla({ label, box, state: "loading" });
    try {
      const data = await src.readoutRegion(sample!.id, box, condition);
      setNla({ label, box, state: "ready", data });
      if (regionId) setReads((m) => ({ ...m, [regionId]: data }));
    } catch (e) {
      setNla({ label, box, state: "error", error: (e as Error).message });
    }
  };
  const [preds, setPreds] = useState<Record<string, PredictResult | { error: string } | "loading">>({});
  const [probe, setProbe] = useState<{ ann: Annotation; state: "loading" | "ready" | "error"; data?: ProbeView; error?: string } | null>(null);
  const showProbe = async (r: Annotation) => {
    setProbe({ ann: r, state: "loading" });
    try {
      const data = await src.probeRegion(sample!.id, r.geometry);
      setProbe({ ann: r, state: "ready", data });
    } catch (e) {
      setProbe({ ann: r, state: "error", error: (e as Error).message });
    }
  };
  const predict = async (r: Annotation) => {
    setPreds((m) => ({ ...m, [r.id]: "loading" }));
    try {
      const res = await predictMut.mutateAsync(r.geometry);
      setPreds((m) => ({ ...m, [r.id]: res }));
    } catch (e) {
      setPreds((m) => ({ ...m, [r.id]: { error: (e as Error).message } }));
    }
  };
  const fileRef = useRef<HTMLInputElement>(null);
  const [status, setStatus] = useState<string>("");
  const [asking, setAsking] = useState<string | null>(null);
  const [askError, setAskError] = useState<{ id: string; message: string } | null>(null);

  if (!sample || !dataset) return <aside className="inspector" />;
  const arm = primaryArm(dataset);
  const text = arm ? sample.readouts[arm.key]?.[condition] : undefined;
  const verdict = arm ? sample.judge[arm.key]?.[condition]?.orig : undefined;
  const regions = annotations.filter((a) => a.geometry.type !== "tag" && a.source === "human");
  const tags = annotations.filter((a) => a.geometry.type === "tag");
  const sameBox = (a: Geometry, b: Geometry) =>
    a.type === "bbox" && b.type === "bbox" && ["x", "y", "w", "h"].every((k) => Math.abs((a as never as Record<string, number>)[k] - (b as never as Record<string, number>)[k]) < 1e-6);
  const answersFor = (r: Annotation) => annotations.filter((a) => a.source === "model" && sameBox(a.geometry, r.geometry));
  const ask = async (r: Annotation) => {
    setAsking(r.id);
    setAskError(null);
    try {
      await describe.mutateAsync(r.geometry);
    } catch (e) {
      setAskError({ id: r.id, message: (e as Error).message });
    } finally {
      setAsking(null);
    }
  };

  const exportJson = async () => {
    const all = await src.exportAnnotations();
    const blob = new Blob([JSON.stringify(all, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `visual-readout-annotations-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    setStatus(`Exported ${all.length} annotations.`);
  };
  const importJson = async (file: File) => {
    try {
      const list = JSON.parse(await file.text()) as Annotation[];
      const n = await importMut.mutateAsync(list);
      setStatus(`Imported ${n} of ${list.length} annotations.`);
    } catch (e) {
      setStatus(`Import failed: ${(e as Error).message}`);
    }
  };

  return (
    <aside className="inspector">
      {probe && probe.ann.geometry.type === "bbox" && (
        <ProbeViewPanel
          label={probe.ann.label}
          sample={sample}
          box={probe.ann.geometry}
          imageUrl={src.fileUrl(sample, condition)}
          state={probe.state}
          data={probe.data}
          error={probe.error}
          onClose={() => setProbe(null)}
        />
      )}
      {nla && (
        <NlaViewPanel
          label={nla.label}
          sample={sample}
          box={nla.box}
          imageUrl={src.fileUrl(sample, condition)}
          state={nla.state}
          data={nla.data}
          error={nla.error}
          onClose={() => setNla(null)}
        />
      )}
      <section>
        <h2>Image</h2>
        <dl className="kv">
          <dt>Source</dt>
          <dd>Visual Genome {sample.image_id}</dd>
          <dt>Size</dt>
          <dd>{sample.image_size?.join(" × ")} px</dd>
        </dl>
      </section>

      <section>
        <h2>Your regions</h2>
        <input id="draft-label" type="text" placeholder="Label for the next region you draw" value={p.draftLabel} onChange={(e) => p.setDraftLabel(e.target.value)} />
        {regions.length > 0 && (
          <div className="toolrow">
            <button
              type="button"
              className="clear"
              onClick={() => {
                if (window.confirm(`Remove all ${regions.length} region${regions.length === 1 ? "" : "s"} on this image, including the model's answers?`))
                  for (const a of annotations.filter((x) => x.geometry.type !== "tag")) p.onDelete(a.id);
              }}
              title="Delete every box on this image"
            >
              Clear all regions
            </button>
          </div>
        )}
        <ul className="annlist">
          {regions.length === 0 && <li className="muted">None yet. Drag on the image to draw one.</li>}
          {regions.map((a) => (
            <li key={a.id} className="region">
              <div className="row">
                <span className={`kind ${a.geometry.type}`}>{a.geometry.type}</span>
                <span className="lbl">
                  <EditableLabel value={a.label} onSave={(label) => update.mutate({ id: a.id, patch: { label } })} />
                  <small>{describeGeometry(a, sample.image_size)}</small>
                </span>
                <button type="button" className="ask" disabled={asking !== null} onClick={() => void ask(a)} title="Send this region to Qwen2.5-VL and ask what it is">
                  {asking === a.id ? "Asking…" : "Ask Qwen2.5-VL"}
                </button>
                <button type="button" className="ask predict" disabled={preds[a.id] === "loading"} onClick={() => void predict(a)} title="Classify this region with the trained MLP (20 categories)">
                  {preds[a.id] === "loading" ? "Predicting…" : "Predict"}
                </button>
                <button type="button" className="ask readout-btn" disabled={reads[a.id] === "loading"} onClick={() => void readOut(a)} title="HW4: read this region's layer-20 activation with the HW2 and HW3 probes and with the NLA (MapNLA and unaligned)">
                  {reads[a.id] === "loading" ? "Reading out…" : "Read out (HW4)"}
                </button>
                <button type="button" className="ask predict" onClick={() => void showProbe(a)} title="Show the input, the probe's layers and the output for this region">
                  Visualize the probe
                </button>
                {a.geometry.type === "bbox" && (
                  <button type="button" className="ask readout-btn" onClick={() => void showNla(a.label, a.geometry as Bbox, a.id)} title="HW4: show the input, MapNLA's linear map, the frozen decoder and the explanation for this region">
                    Visualize the NLA
                  </button>
                )}
                <button
                  type="button"
                  className={`ask heat ${p.heatRegionId === a.id ? "on" : ""}`}
                  aria-pressed={p.heatRegionId === a.id}
                  onClick={() => p.setHeatRegion(p.heatRegionId === a.id ? null : a.id)}
                  title="Mean-pool this region's tokens at the read-out layer (hidden state 21) and colour every image token by its similarity to that vector"
                >
                  {p.heatRegionId === a.id && p.heatLoading ? "Computing…" : "Activation heatmap"}
                </button>
                <button type="button" className="del" onClick={() => p.onDelete(a.id)} title="Delete">
                  ×
                </button>
              </div>
              {askError?.id === a.id && <p className="err small">{askError.message}</p>}
              {(() => {
                const pr = preds[a.id];
                if (!pr || pr === "loading") return null;
                if ("error" in pr) return <p className="err small">{pr.error}</p>;
                return (
                  <div className="prediction">
                    <span className="muted small">MLP prediction from {pr.n_tokens} pooled tokens</span>
                    <TopClasses top={pr.top} />
                  </div>
                );
              })()}
              {(() => {
                const rd = reads[a.id];
                if (!rd || rd === "loading") return null;
                if ("error" in rd) return <p className="err small">{rd.error}</p>;
                return <ReadoutPanel readout={rd} sampleId={sample.id} geometry={a.geometry} condition={condition} canSteer={src.label === "api"} />;
              })()}
              {answersFor(a).map((m) => (
                <div key={m.id} className="answer">
                  <span className="swatch model" />
                  <span>
                    <strong>{m.label}</strong>
                    {m.note && <> — {m.note}</>}
                  </span>
                  <button type="button" className="del" onClick={() => p.onDelete(m.id)} title="Delete this answer">
                    ×
                  </button>
                </div>
              ))}
            </li>
          ))}
        </ul>
        <p className="muted small">Ask Qwen2.5-VL, the same vision-language model the research reads activations from, what a region you drew contains. It answers from the image directly.</p>
      </section>

      <section>
        <h2>Default region</h2>
        {!showRegion ? (
          <p className="muted">Click <strong>Default region</strong> above the image to reveal the region this dataset defined, and the read-out the verbalizer produced for it.</p>
        ) : (
          <>
            <p className="phrase">“{sample.phrase}”</p>
            <dl className="kv">
              <dt>Head noun</dt>
              <dd>{sample.head}</dd>
              <dt>Box (px)</dt>
              <dd>
                x {sample.box[0]}, y {sample.box[1]}, {sample.box[2]}×{sample.box[3]}
              </dd>
            </dl>
            {arm && (
              <article className="readout" style={{ ["--arm" as string]: arm.colour }}>
                <header>
                  <span className="swatch" />
                  <strong>{arm.label}</strong>
                  <span className="badges">
                    <Badge v={verdict} />
                  </span>
                </header>
                {text ? <p className="text">{text}</p> : <p className="muted">No read-out for this region.</p>}
                <MentionTags sampleId={sample.id} arm={arm.key} condition={condition} annotations={tags} onCreate={p.onCreate} onDelete={p.onDelete} />
              </article>
            )}
            {arm?.note && <p className="muted small">{arm.note}.</p>}
            {defaults.data?.[sample.id] && (
              <div className="prediction">
                <span className="muted small">
                  MLP prediction for this region.{" "}
                  {defaults.data[sample.id].true_class
                    ? `Label from the phrase: ${defaults.data[sample.id].true_class}.`
                    : `The phrase's head noun "${defaults.data[sample.id].head}" is not one of the 20 classes.`}
                </span>
                <TopClasses top={defaults.data[sample.id].top} truth={defaults.data[sample.id].true_class} />
              </div>
            )}
            {defaultReads.data?.[sample.id]?.[condition] && sample.image_size && (
              <>
                <h2>
                  HW4 read-out <em>of this region, {condition.replace("_", " ")} image</em>
                </h2>
                <ReadoutPanel
                  readout={defaultReads.data[sample.id][condition]}
                  truth={defaultReads.data[sample.id][condition].true_class}
                  sampleId={sample.id}
                  geometry={{ type: "bbox", x: sample.box[0] / sample.image_size[0], y: sample.box[1] / sample.image_size[1], w: sample.box[2] / sample.image_size[0], h: sample.box[3] / sample.image_size[1] }}
                  condition={condition}
                  canSteer={src.label === "api"}
                />
                {src.label === "api" && (
                  <button
                    type="button"
                    className="ask readout-btn"
                    onClick={() => void showNla(sample.phrase, { type: "bbox", x: sample.box[0] / sample.image_size![0], y: sample.box[1] / sample.image_size![1], w: sample.box[2] / sample.image_size![0], h: sample.box[3] / sample.image_size![1] })}
                    title="HW4: show the input, MapNLA's linear map, the frozen decoder and the explanation for this region"
                  >
                    Visualize the NLA
                  </button>
                )}
              </>
            )}
          </>
        )}
      </section>

      <section>
        <h2>Save</h2>
        <div className="io">
          <button type="button" onClick={exportJson}>
            Export JSON
          </button>
          <button type="button" onClick={() => fileRef.current?.click()}>
            Import JSON
          </button>
          <input
            ref={fileRef}
            id="import-file"
            type="file"
            accept="application/json"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void importJson(f);
              e.target.value = "";
            }}
          />
          <span className="muted">{status || (src.label === "static" ? "Stored in this browser." : "Stored in SQLite via the backend.")}</span>
        </div>
      </section>
    </aside>
  );
}
