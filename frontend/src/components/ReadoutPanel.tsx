import { useState } from "react";
import type { ConditionKey, Geometry, Readout, SteerResult, TopClass } from "../types/api";
import { useDataSource } from "../api/source";
import { TopClasses } from "./TopClasses";

/** The explanation with its quoted phrases marked: the NLA puts the activation's content inside quotes. */
export function Quoted({ text }: { text: string }) {
  const parts = text.split(/("[^"]+"|“[^”]+”)/g);
  return (
    <p className="text">
      {parts.map((s, i) => (i % 2 === 1 ? <mark key={i}>{s}</mark> : <span key={i}>{s}</span>))}
    </p>
  );
}

function Probe({ title, top, truth }: { title: string; top: TopClass[] | string; truth?: string | null }) {
  return (
    <div className="probe-col">
      <span className="muted small">{title}</span>
      {typeof top === "string" ? <p className="err small">{top}</p> : <TopClasses top={top} truth={truth} />}
    </div>
  );
}

/** Edit the MapNLA explanation; the backend turns the edit into a layer-20 direction and asks the VLM again. */
function Steer({ sampleId, geometry, explanation, condition }: { sampleId: string; geometry: Geometry; explanation: string; condition: ConditionKey }) {
  const src = useDataSource();
  const [edited, setEdited] = useState(explanation);
  const [alpha, setAlpha] = useState(1);
  const [state, setState] = useState<{ busy: boolean; res?: SteerResult; error?: string }>({ busy: false });
  const unchanged = edited.trim() === explanation.trim();
  const run = async () => {
    setState({ busy: true });
    try {
      setState({ busy: false, res: await src.steerRegion(sampleId, geometry, explanation, edited, alpha, condition) });
    } catch (e) {
      setState({ busy: false, error: (e as Error).message });
    }
  };
  return (
    <details className="steer">
      <summary>Edit the explanation and steer the VLM</summary>
      <p className="muted small">
        Replace the object's name (for example "dog" with "cat"). The NLA's reconstructor reads both texts, MapNLA's AR-map takes them back to
        layer 20, and their difference steers every image token. The VLM then answers what is inside the red box.
      </p>
      <textarea value={edited} rows={5} onChange={(e) => setEdited(e.target.value)} aria-label="Edited explanation" />
      <div className="toolrow">
        <label className="small">
          strength α{" "}
          <select value={alpha} onChange={(e) => setAlpha(Number(e.target.value))}>
            {[0.5, 1, 2].map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
        </label>
        <button type="button" className="ask predict" disabled={state.busy || unchanged || !edited.trim()} onClick={() => void run()}>
          {state.busy ? "Steering…" : "Steer"}
        </button>
        <button type="button" className="ask" disabled={state.busy || unchanged} onClick={() => setEdited(explanation)}>
          Reset text
        </button>
      </div>
      {unchanged && <p className="muted small">Change the text first.</p>}
      {state.error && <p className="err small">{state.error}</p>}
      {state.res && (
        <dl className="kv steer-res">
          <dt>Question</dt>
          <dd>{state.res.question}</dd>
          <dt>No steering</dt>
          <dd>{state.res.before}</dd>
          <dt>Steered, α {state.res.alpha}</dt>
          <dd>
            <strong>{state.res.after}</strong>
          </dd>
          <dt>Random direction</dt>
          <dd>{state.res.control}</dd>
        </dl>
      )}
    </details>
  );
}

/** HW4: four read-outs of one layer-20 activation: two probes (a class) and the NLA (words), with and without MapNLA. */
export function ReadoutPanel(p: { readout: Readout; truth?: string | null; sampleId?: string; geometry?: Geometry; condition: ConditionKey; canSteer: boolean }) {
  const r = p.readout;
  return (
    <div className="readout4">
      <p className="muted small">
        All four read the same layer-20 activation of Qwen2.5-VL-7B{r.n_tokens ? `, pooled from ${r.n_tokens} image tokens under the box` : ""}.
        {r.seconds ? ` ${r.seconds.toFixed(1)} s on the GPU.` : ""}
      </p>
      <div className="probe-row">
        <Probe title="HW2 MLP probe" top={r.probes.hw2} truth={p.truth} />
        <Probe title="HW3 attention probe (1 head)" top={r.probes.hw3} truth={p.truth} />
      </div>
      <article className="readout nla">
        <header>
          <strong>MapNLA explanation</strong>
          <span className="muted small">frozen NLA after the AV-map</span>
        </header>
        <Quoted text={r.mapnla} />
      </article>
      <details className="baseline">
        <summary>Unaligned NLA (baseline: the same vector, no map)</summary>
        <Quoted text={r.unaligned} />
      </details>
      {p.canSteer && p.sampleId && p.geometry && <Steer key={r.mapnla} sampleId={p.sampleId} geometry={p.geometry} explanation={r.mapnla} condition={p.condition} />}
    </div>
  );
}
