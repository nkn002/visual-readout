import type { Readout, Sample } from "../types/api";
import { diverging, symmetricRange } from "../features/viewer/heat";
import { Quoted } from "./ReadoutPanel";
import { TopClasses } from "./TopClasses";

interface Props {
  label: string;
  sample: Sample;
  box: { x: number; y: number; w: number; h: number };
  imageUrl: string;
  state: "loading" | "ready" | "error";
  error?: string;
  data?: Readout;
  onClose(): void;
}

/** HW4: input -> MapNLA (a linear map, then a frozen decoder) -> explanation for one region, with the real values at every stage. */
export function NlaViewPanel({ label, box, imageUrl, state, error, data, onClose }: Props) {
  const crop = {
    backgroundImage: `url(${imageUrl})`,
    backgroundSize: `${100 / box.w}% ${100 / box.h}%`,
    backgroundPosition: `${box.w < 1 ? (box.x / (1 - box.w)) * 100 : 0}% ${box.h < 1 ? (box.y / (1 - box.h)) * 100 : 0}%`,
    aspectRatio: `${box.w} / ${box.h}`,
  };
  const st = data?.stages;
  // one colour scale for both grids, so the map's change is visible
  const range = st ? symmetricRange([...st.input.preview, ...st.mapped.preview]) : 1;
  const hw3 = data?.probes.hw3;
  return (
    <div className="scrim" onClick={onClose}>
      <div className="panel wide" role="dialog" aria-labelledby="nla-title" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="close" onClick={onClose} aria-label="Close">×</button>
        <h2 id="nla-title">MapNLA on “{label}”</h2>
        {state === "loading" && <p className="muted">Running Qwen2.5-VL on the image, then the map and the decoder (about 15 s)…</p>}
        {state === "error" && <p className="err">{error}</p>}
        {state === "ready" && data && !st && <p className="err">The backend did not return the map's stages (is hw4/maps/av_L20.npz present?).</p>}
        {state === "ready" && data && st && (
          <div className="pipeline">
            <section className="stage-col">
              <h3>1 · Input</h3>
              <div className="crop" style={crop} />
              <p className="small">
                Qwen2.5-VL reads the whole image. Its hidden state 21 (output of layer 20) is averaged over the{" "}
                <strong>{data.n_tokens} image tokens</strong> under the box: one vector of <strong>{st.input.dim.toLocaleString()} numbers</strong> (norm {st.input.norm.toFixed(0)}).
                The probes read this same vector.
              </p>
              <Grid values={st.input.preview} cols={16} range={range} />
              <p className="small muted">The vector at unit length, each cell the mean of {st.input.chunk} consecutive numbers. Blue below 0, red above.</p>
            </section>
            <div className="arrow" aria-hidden>→</div>
            <section className="stage-col">
              <h3>2 · MapNLA: a linear map, then a frozen decoder</h3>
              <ol className="layers">
                <li><span className="lname">Unit length</span><span className="muted">h / ‖h‖</span></li>
                <li className="block">
                  <span className="lname">AV-map: Linear {st.input.dim.toLocaleString()} → {st.mapped.dim.toLocaleString()}</span>
                  <Grid values={st.mapped.preview} cols={32} range={range} />
                  <span className="muted small">
                    The activation in the decoder's space, on the same colour scale. Cosine to the input: {st.mapped.cosine.toFixed(2)}. This map is the only fitted part
                    (ridge regression on 12,534 region descriptions).
                  </span>
                </li>
                <li><span className="lname">Rescale and inject</span><span className="muted">the vector replaces one token embedding in the decoder's prompt</span></li>
                <li><span className="lname">Frozen decoder</span><span className="muted">the NLA of Qwen2.5-7B (7B parameters), greedy decoding, 170 tokens</span></li>
              </ol>
            </section>
            <div className="arrow" aria-hidden>→</div>
            <section className="stage-col nla-out">
              <h3>3 · Output: an explanation in words</h3>
              <Quoted text={data.mapnla} />
              <p className="small muted">The quoted phrases are marked: the NLA puts the activation's content inside quotes.</p>
              {Array.isArray(hw3) && (
                <>
                  <h3>For comparison: the HW3 probe on the same activation</h3>
                  <TopClasses top={hw3} />
                  <p className="small muted">A probe ends in a classification head, so it outputs one of 20 classes.</p>
                </>
              )}
            </section>
          </div>
        )}
      </div>
    </div>
  );
}

function Grid({ values, cols, range }: { values: number[]; cols: number; range: number }) {
  return (
    <div className="vgrid" style={{ gridTemplateColumns: `repeat(${cols}, 1fr)` }}>
      {values.map((v, i) => (
        <span key={i} style={{ background: diverging(v / range) }} title={v.toFixed(5)} />
      ))}
    </div>
  );
}
