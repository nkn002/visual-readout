# visual-readout: reading a VLM's region activation in words

DS7400 Deep Learning, final application (Homework 4) · Khai-Nguyen Nguyen

**The app reads one image region's activation in words, not only as a class.** HW2 and HW3 trained probes that map Qwen2.5-VL-7B's layer-20 activation of a region to one of 20 classes. HW4 adds MapNLA: one linear map moves the same activation into the space of a frozen language decoder, and the decoder writes an explanation.

**MapNLA names the class less often than the probes, but it says more about the region.** On 1,000 held-out regions, MapNLA names the right class 51.9% of the time, against 73.1% for the HW3 probe. In 83.0% of regions, it also states a true claim beyond the class, such as a color or a finer object name.

![MapNLA's explanations of six test regions](hw4/figures/qualitative.png)

The report is [hw4/report.pdf](hw4/report.pdf). Earlier homeworks: [README_HW1HW2.md](README_HW1HW2.md) (the region viewer and the HW2 probe) and [hw3/README.md](hw3/README.md) (the HW3 probe). This page is also at [hw4/README.md](hw4/README.md).

## Install and run

Pick one of three ways. Each adds to the one before.

**1. Open the live site. It needs no install.** https://nkn002.github.io/visual-readout/ shows 12 Visual Genome images with precomputed read-outs.

**2. Run the app on your machine. It needs no GPU.** Install Python 3.11+ and Node 22 first.

```bash
git clone https://github.com/nkn002/visual-readout && cd visual-readout
python3 backend/app/services/scan.py --data data/sample --out frontend/public/data   # stage the 12 samples
python3 -m venv backend/.venv
backend/.venv/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/pip install -e "backend[dev]"
(cd backend && .venv/bin/uvicorn app.main:app --port 8000) &                          # the API and both probes
(cd frontend && npm ci && npm run dev)                                                # open http://localhost:5173
```

In the app, open **Settings** and choose **Backend**. The backend tests run with `cd backend && .venv/bin/python -m pytest -q` (15 tests).

**3. Start the GPU server. Drawn boxes and steering need it.** Use a second environment with Python 3.10 and CUDA, on a machine that shares the repository folder with the backend.

```bash
pip install -r hw4/requirements.txt                              # install torch for your CUDA first
python scripts/model_server.py                                   # one 48 GB GPU
python scripts/model_server.py --devices cuda:0,cuda:1,cpu       # or two 24 GB GPUs, the reconstructor on the CPU
```

- **Weights:** the server downloads Qwen2.5-VL-7B and the two NLA checkpoints (about 42 GB) from the Hugging Face Hub on its first start. The maps and both probes are in the repository, so nothing needs training.
- **Connection:** the server writes its address to `data/db/model_server.url`, and the backend reads that file on every request.
- **Speed:** on two RTX 3090s, one read-out took 12 s and one steering request 50 to 65 s.
- **Slurm:** `scripts/model_server.sbatch` wraps the same command. Edit its account, partition and Python path first.

## Use the app

1. **Pick an image** from the 12 Visual Genome images.
2. **Click "Default region".** The panel shows four read-outs: the HW2 and HW3 probes' top 3 classes, MapNLA's explanation, and the explanation of the NLA without the map.
3. **Draw your own box and click "Read out (HW4)"** to get the same four read-outs for any region.
4. **Click "Visualize the NLA"** to see every stage for that region: the pooled activation, the AV-map's output, the frozen decoder and the explanation, next to the HW3 probe's classes.
5. **Steer.** Open "Edit the explanation and steer the VLM", replace a word (for example "dog" with "cat"), pick α and click **Steer**. The panel shows the VLM's answer without steering, with steering, and with a random direction.

The app reports errors in place, such as a missing GPU server or a box that is too small.

## How MapNLA works

1. **Encode.** Qwen2.5-VL-7B reads the image once. Every read-out uses the layer-20 tokens under the box.
2. **Map.** The AV-map, a 3584 × 3584 ridge regression, moves the mean of these tokens into the decoder's space. We fitted it on 12,534 Visual Genome region descriptions that both models read as text.
3. **Decode.** The frozen NLA of Qwen2.5-7B (`kitft/nla-qwen2.5-7b-L20-av`) writes 170 tokens with greedy decoding.
4. **Steer.** The NLA's reconstructor and the AR-map turn an edited explanation back into a direction at the VLM's layer 20.

| Path | What it holds |
|---|---|
| [`hw4/mapnla/`](hw4/mapnla/) | the two maps, the frozen NLA and steering; `nla_inference.py` comes from the NLA release (Apache-2.0, [LICENSE](hw4/mapnla/LICENSE-nla_inference)) |
| [`hw4/maps/`](hw4/maps/) | `av_L20.npz` and `ar_L20.npz` (float16, 25.7 MB each) |
| [`scripts/model_server.py`](scripts/model_server.py) | the GPU server |
| [`backend/app/routers/readout.py`](backend/app/routers/readout.py) | the read-out and steering routes; the backend runs both probes |
| [`frontend/src/components/ReadoutPanel.tsx`](frontend/src/components/ReadoutPanel.tsx) | the read-out panel and the steering form |
| [`hw4/eval/`](hw4/eval/), [`hw4/results/`](hw4/results/) | the evaluation scripts and every output |

## Results

We test on 1,000 regions from the HW2 and HW3 test split, after dropping the 618 images whose descriptions fitted the maps. A Claude Haiku 5.5 judge maps each explanation to one of the 20 classes. A second judge sees the photo and marks each claim beyond the class as true in the box, true elsewhere, false or unsure. Brackets show 95% bootstrap intervals.

| Read-out | 20-way accuracy (%) | Regions with a true beyond-class claim (%) |
|---|---|---|
| HW2 probe (MLP) | 71.3 [68.5, 74.1] | none (class only) |
| HW3 probe (attention pooling) | **73.1** [70.3, 75.9] | none (class only) |
| NLA without the map | 46.9 [43.8, 50.0] | 74.9 [72.2, 77.6] |
| MapNLA | 51.9 [48.8, 55.0] | **83.0** [80.7, 85.3] |

- **MapNLA names the class 21.2 points less often than the HW3 probe** [−24.5, −17.9]. The probes trained on these 20 labels, and MapNLA never saw one.
- **MapNLA wins on whole objects and loses on object parts.** It reaches 93.6% on wild animal against the probe's 78.7%, and 6.4% on head and face against 59.6%. In card (f), the box covers a giraffe's ear, and MapNLA names the giraffe.
- **39.2% of MapNLA's 5,075 beyond-class claims are false.** Another 12.9% are true only elsewhere in the photo, 32.8% are true in the box, and 15.1% are unsure.
- **The judge is strict.** We read six regions by hand and would overturn about four verdicts, all in MapNLA's favor. Six regions are too few to estimate its error rate.

## Reproduce the numbers

`analyze.py` recomputes every number above from the files in `hw4/results/`. It needs only numpy.

```bash
python hw4/eval/analyze.py
```

The steps below regenerate those files. They need a GPU, the Visual Genome images, the HW2 data and HW3's token store, and their default paths point to our cluster, so pass your own.

```bash
python hw4/eval/select_test.py                   # the 1,000 test regions
python hw4/eval/explain_test.py                  # 2,000 explanations, 4.5 min on one RTX 3090
python hw4/eval/probe_preds.py                   # both probes' predictions
python hw4/eval/judge.py --task class && python hw4/eval/judge.py --task claims    # needs ANTHROPIC_API_KEY
```

## Limitations and next step

- **Hallucination is the main limitation.** A user must check each claim against the photo.
- **An LLM judge produced every MapNLA number,** and we checked only six regions by hand.
- **The scope is one VLM at one layer.** The app offers steering without evaluating it and accepts no uploaded images.

The next step is to reduce hallucination in MapNLA's explanations.
