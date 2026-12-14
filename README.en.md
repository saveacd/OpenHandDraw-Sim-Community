# OpenHandDraw-Sim

**AI plans the drawing. Local algorithms put each stroke on the canvas.**

[简体中文](README.md) · [Knowledge distillation](#knowledge-distillation) · [Drawing architecture](#drawing-architecture) · [Offline experiments](#offline-experiments) · [Testing a skill](#testing-a-skill)

When drawing an eye, an artist decides where to deepen a line and where to leave the paper untouched. The hand then has a few millimetres to press, turn and lift. OpenHandDraw-Sim studies how to connect **artistic decisions and physical movements** while preserving the structure of a reference image.

The system extracts drawing principles from books and observations from artist recordings. Given a new reference, an AI planner can retrieve relevant principles and choose a drawing sequence. A compiler translates the plan into constraints. Local CPU algorithms generate timed strokes with pressure and draw them in batches on a software canvas or in Krita. Reading back the canvas gives the system a chance to adjust its next move.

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

On Linux, install Python 3.11 or later, its development headers and a C++17 compiler. Tested with Python 3.12 and GCC. After package installation the demo runs offline without a GPU, API key, Krita or external dataset.

```bash
git clone https://github.com/saveacd/OpenHandDraw-Sim-Community.git
cd OpenHandDraw-Sim-Community
python3 -m venv .venv
source .venv/bin/activate
CC=gcc CXX=g++ python -m pip install -e '.[dev]'
```

### 1 · Extract a principle and search the knowledge hub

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

### 2 · Inspect stroke execution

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
