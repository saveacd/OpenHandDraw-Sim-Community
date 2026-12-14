# OpenHandDraw-Sim

**Learn from an artist’s process, then put that knowledge to work on a new drawing with AI planning and local stroke execution.**

[简体中文](README.md) · [Artist distillation](#learning-from-an-artist) · [Long recording](#a-real-drawing-session) · [Architecture](#drawing-architecture) · [Try it offline](#offline-experiments)

One artist draws the eyelids first and fits the iris between them. Another places the gaze first and draws the lids around it. **Could you tell who started where from the finished drawing alone?**

![Left, eyelids first. Right, iris first. Both synthetic recordings finish on the same canvas.](assets/process.gif)

*The final input frames are pixel-identical before video encoding. [Reproduce the experiment](examples/artist_process.py) to see the shortest tracked stroke move from fourth to second.*

OpenHandDraw-Sim is an open-source research system for **distilling drawing knowledge from artists and simulating how they draw**. It extracts working habits, techniques and clues about decisions from authorized recordings, stores them alongside principles from drawing books and makes them available for new work.

**The recording supplies a way of drawing. The new reference supplies the subject.** A different face changes the position of each eye and the path of each contour. What might transfer is when to establish the structure, where to return for emphasis and how to pace a group of strokes. The geometry of the new reference determines where the pencil lands.

## Learning from an artist

### Reading a recording at three time scales

The [deep distillation pipeline](tools/v2_deep_distiller_v3_1.py) looks for evidence at three scales.

| Scale | Analysis | Output |
| --- | --- | --- |
| Between frames | The [parser](src/distillation/deep_video_parser.py) distinguishes pans, zooms, cuts, drawing and possible erasures. | An event timeline and active segments |
| Between strokes | [Tip tracking](src/distillation/deep_motion_inverter.py) links candidates at source frame rate in active segments and records occlusion and retracing. | Estimated trajectories, lengths, direction, visible width and darkness |
| Between stages | The [workflow graph](src/distillation/deep_workflow_distiller.py) uses darkness, width, coverage and erasure ratios to estimate drafting, line work, shading and correction. | Region switches, stage transitions and possible correction loops |

### Asking why the artist returned to the eye

Did the artist notice a proportion error after drawing the hair, or decide to shift the focal point? A path tells us where the artist returned. Inferring a motive requires more evidence.

Optional [multimodal analysis](src/distillation/deep_cognitive_distiller.py) samples events across stages, regions and event types. It uses storyboards, frame sequences and optional commentary subtitles. Each group goes through **observation, technique analysis, cognitive inference, counterexample review and compilation**. The model can revisit visual sequences during inference and inspect corrections for evidence against its first explanation. Cross-group synthesis produces conditional knowledge cards (K-C).

A researcher can revisit the evidence and challenge an interpretation. Explicit commentary, visible events and model inferences carry different levels of certainty. The recording alone cannot establish an artist’s thoughts.

### Making style measurable and replaceable

An artist may search for a shape with many light strokes and finish an eyelid in a single tapered arc. Averaging the entire session hides that distinction. The [conditional style model](src/distillation/deep_style_modeler.py) records artist provenance for execution knowledge (K-E) and groups observations by **subject, drawing stage and tool action**. It summarizes direction, arc length, retracing, width and darkness, and estimates taper or speed relationships where evidence permits.

This makes a precise experiment possible. **Keep the face, contour and brush fixed. What changes at the corner of the eye if we swap only the taper parameters?** Sample counts, scope and uncertainty constrain model selection. Unreliable timing limits speed statistics. Ordinary footage does not expose raw stylus pressure or tilt. Pressure at execution time is a synthesized control signal.

## A real drawing session

The project previously processed **2 hours, 27 minutes and 54 seconds of an artist drawing at 30 FPS**. These aggregate counts come from a historical run report and a knowledge graph with matching source hashes.

| Stage | Recorded result | Interpretation |
| --- | --- | --- |
| Scan | 266,221 frames decoded, 2,240 active segments | Local decoding and model exposure are counted separately. |
| Motion | 31,574 tip tracks | Tracking may split or merge real strokes. |
| Multimodal analysis | 186 of 188 planned groups completed, 9,683 distinct visual frames reported | Two planned groups remained incomplete. |
| Cognitive knowledge | 408 K-C cards in the graph, 349 marked `PROMOTED` | Promotion reflects internal selection criteria. |
| Artist techniques | 20 K-E models, 17 marked `PROMOTED` | Their effects on actions and drawing quality require separate tests. |

This run demonstrates processing a long recording into indexed knowledge and technique models. The source footage, artist data and detailed logs are restricted, so this historical run cannot be independently reproduced from the public repository. **Consistent transfer of a particular artist’s style to unfamiliar subjects remains an open question for blinded, controlled comparisons across artists and works.**

## What the architecture makes possible

- **Vary the principle, the artist or the subject independently.** Books supply general guidance, recordings supply artist-specific evidence and references define structure. Hold two fixed and study the third.
- **Spend model calls on decisions.** A multimodal model can interpret selected events and plan regions. Local CPU algorithms sample curves, synthesize pressure, draw batches and handle local feedback without a model call per point. Frozen plans support repeatable comparisons.
- **Trace a decision to pixels.** Follow provenance, compiled tasks, retained actions and the canvas. If a change leaves no visible mark, investigate retrieval, constraint arbitration and brush response separately.

## Knowledge distillation

[![Books and recordings feed two knowledge channels. The Drawing Knowledge Hub serves planning and execution.](assets/distillation-en.svg)](assets/distillation-en.svg)

Distillation here means extracting **searchable experience and executable parameters**. You can version a new rule or replace a set of motion parameters without retraining an image model.

| Channel | What it captures | Example from an eye drawing |
| --- | --- | --- |
| **K-C · Cognitive knowledge** | When a principle applies, the suggested action, rationale, counterexamples and evidence | Where the upper lid overlaps the iris, emphasize the arc above the pupil. Preserve the highlight and avoid outlining the entire lower lid equally heavily. |
| **K-E · Execution knowledge** | Paths, rhythm, line width, motion parameters and their scope | Vary speed and pressure along the arc. Lift near the corner and inspect the resulting taper. |

The channels describe how knowledge is used. A single recording may inform both stroke order and motion estimates. The [video pipeline](src/distillation) registers the canvas to reduce the effects of zoom and pan, then looks for changes between frames. Ink changes are visible. True stylus pressure and artist intent require additional evidence.

The [Drawing Knowledge Hub](src/v2/dkh.py) stores cards, rules and numerical models in Markdown, JSON and NPZ with a rebuildable SQLite / FTS5 index. Evidence references and versions help trace the origin of a suggestion and identify which release a run used.

## Drawing architecture

[![V2.0 R2 design showing reference geometry, visual anchoring, planning, compilation, motor execution, feedback and evaluation.](assets/architecture-en.svg)](assets/architecture-en.svg)

Both figures are redraws of the original project diagrams. V2.0 R2 identifies the architecture design. Automatic case promotion remains a research goal. Follow the upper eyelid through the system.

1. **Locate the line.** M1/M2 decompose the reference and extract [stroke geometry](src/m2_vectorizer.cpp). [VAM](src/v2/vam.py) associates strokes with regions such as an eye and can retain unassigned geometry. Label accuracy needs separate evaluation.
2. **L1 chooses what to draw and when.** With knowledge enabled, the [planner](src/v2/llm_planner.py) can retrieve K-C cards and combine them with reference regions to prioritize tasks, such as establishing an outline before adding emphasis.
3. **L2 checks feasibility.** The [PDL compiler and HDA arbiter](src/v2/pdl_compiler.py) check dependencies, regions and operator constraints. A hard fidelity constraint takes precedence over a request for a heavier line. A required action that is also forbidden can halt execution and trigger escalation.
4. **L3 generates strokes.** The [motor and technique operators](src/v2/bionic_motor.py) cover motion, technique and bounded variation, labelled MFE, HTE and HVM in the figure. Bound K-E models can affect speed, pressure and taper. The [execution loop](src/v2/v2_production_runner.py) dispatches batches.
5. **M4 reads the canvas and M5 checks evidence.** The [adapter](src/arch_v2/canvas_adapter.py) returns pixels for local adjustments. With online rescue enabled and budget remaining, a failed task can return to L1. The [independent evaluator](src/arch_v2/m5_v2_evaluator.py) provides geometric, temporal and pixel checks.

## Offline experiments

On Linux, install Python 3.11 or later, its development headers and a C++17 compiler. Tested with Python 3.12 and GCC. After package installation all three examples run offline without a GPU, API key, Krita or external dataset.

```bash
git clone https://github.com/saveacd/OpenHandDraw-Sim-Community.git
cd OpenHandDraw-Sim-Community
python3 -m venv .venv
source .venv/bin/activate
CC=gcc CXX=g++ python -m pip install -e '.[dev]'
```

### 1 · Can we recover the order from two sessions with identical final drawings?

```bash
python -m examples.artist_process
```

The script generates the two ten-second synthetic recordings above, runs offline distillation on each, checks the final input frames before encoding and writes `outputs/artist-process/comparison.json`. Each run tracked four strokes. Here are their estimated lengths in time order, rounded to pixels.

| Recording | Stroke 1 | Stroke 2 | Stroke 3 | Stroke 4 |
| --- | ---: | ---: | ---: | ---: |
| Left · lids first | 305 px | 278 px | 279 px | **117 px** |
| Right · iris first | 281 px | **117 px** | 305 px | 273 px |

The shortest path, the pupil outline, moved from fourth to second. The stroke sequences preserve this difference even though both workflow labels were `head:lineart`. Tracking and higher-level interpretation need separate evaluation. Neither tiny sample produced a promoted model.

<details>
<summary>Use an artist recording you have permission to process</summary>

Replace `session.mp4` with your file. The default scans every frame. Add `--max-scan-frames 600` for a short trial. Use separate output folders and release IDs for different experiments.

```bash
python -m tools.v2_deep_distiller_v3_1 --video session.mp4 \
  --artist-id studio_a --release-id study_01 \
  --knowledge-root outputs/study-01/knowledge \
  --checkpoint-dir outputs/study-01/cache \
  --report-out outputs/study-01/report.json
```

This command runs offline and reports `SKIPPED_OFFLINE` for five-round cognitive analysis. To send selected visuals and commentary to a model, check permissions, provider settings and cost limits first. Enable `--use-vlm` and consider `--subtitle`, `--max-api-requests` and `--max-total-tokens`. Online analysis may incur charges.

</details>

### 2 · Extract a principle and search the knowledge hub

[This original note](examples/eyelid.md) describes line weight around the eye. Retrieve the concept, its applicable objects and a counterexample.

```bash
python -m tools.v2_book_distiller --book examples/eyelid.md \
  --knowledge-root outputs/eye-lab --release-id eye_demo \
  --report-out outputs/eye-lab/report.json

python - <<'PY'
from src.v2.dkh import DrawingKnowledgeHub
hub = DrawingKnowledgeHub("outputs/eye-lab")
card = hub.search("eyelid", release_id="eye_demo")[0]["card"]
print(card["concept"], card["applicable_objects"], card["counter_examples"])
PY
```

The offline rules produced **one K-C card and zero K-E rules**. This tests ingestion and retrieval. Testing whether the card changes a plan requires explicitly selecting this knowledge release in a drawing run.

### 3 · Inspect stroke execution

![A procedural jellyfish and its recorded CPU strokes](assets/jellyfish.gif)

This separate geometry example disables both knowledge channels. The replay samples every four actions across 213 recorded actions.

```bash
python -m examples.demo
```

Open `outputs/jellyfish/rendered_final.png`. To export the animation or draw your own image, run the following from the repository root.

```bash
# Requires DejaVu Sans. Writes outputs/jellyfish/replay.gif
python -m examples.replay

# Try dark lines on a white background, around 400 px on the short side
python -m examples.demo --image sketch.png --out outputs/my-sketch
```

Use a fresh output directory for each drawing. The demo freezes a local geometry-only plan with knowledge retrieval and online rescue disabled. The export condenses time and checks that the final replay frame matches the original CPU render pixel for pixel before GIF encoding.

## Read a stroke

In `outputs/jellyfish/`, open these files in order.

| Question | File | Inspect |
| --- | --- | --- |
| Where does drawing start? | `plan.json` | Strategy and region priorities |
| How does the pencil move? | `actions.json` | x, y, pressure and t_ms in each action’s points |
| Why did it stop? | `v2_execution_report.json` | Match task_id to completion criteria and feedback |
| How did it do? | `v2_run_summary.json` | Terminal status, reference metrics and request count |

**The recorded run ended with `PARTIAL_WITH_FAILURES`.** Nine line tasks completed, eight shading tasks failed and one shading task was skipped. The run used zero model requests. Close line overlap alone cannot establish that shading succeeded or that the process resembles a human artist.

## Testing a skill

A retrieved model may be inapplicable, fail compilation or leave no trace in the retained strokes. Inspect `ke_model_runtime_telemetry` in the run summary. **APPLIED records participation. EFFECTIVE requires controlled evidence of benefit.**

To test tapering, hold the reference, plan, brush and seed fixed. Change only the pressure model. Compare pressure near the tip, resulting width and canvas pixels, then check for contour damage. The [paired planning experiment](tools/run_v4_cognitive_pair.py) and [pressure replay comparison](tools/replay_v4_pressure_pair.py) require appropriate inputs and knowledge releases. A final image score alone cannot establish a skill’s contribution. Automatically promoting successful cases into better knowledge remains unverified.

### Experimental integrations

The [Krita bridge](krita_plugin) and [Android prototype](android) are experimental. Native backends may operate real input devices. Use an isolated test session with a blank canvas. To explore video or tutorial ingestion with your own authorized materials, run `python -m tools.v2_deep_distiller_v3_1 --help` or `python -m tools.v2_book_distiller --help`. Online modes may incur charges and send images, text or derived data to external providers. Review your settings and permissions first. Keep credentials local.

## Contribute

```bash
python -m pytest -o addopts='' -q -rs
```

Try crossing two tentacles and comparing the resulting strokes. [Minimal counterexamples](https://github.com/saveacd/OpenHandDraw-Sim-Community/issues) involving broken paths, duplicate strokes or misleading completion signals are especially welcome. Include the command, environment, terminal status and a shareable input. Remove secrets, private paths and restricted data first.

Released under [Apache-2.0](LICENSE). Artist videos, books, third-party benchmark images and their derived knowledge stores are excluded. See [third-party and data notices](THIRD_PARTY_NOTICES.md).
