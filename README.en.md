<div align="center">

# OpenHandDraw-Sim

**Given a sketch and a blank page, where would you put the first stroke?**

[简体中文](README.md) · [Run the demo](#run-the-demo) · [Read a stroke](#read-a-stroke) · [Contribute](#contribute)

![A procedural jellyfish drawing on the left and its recorded CPU pencil strokes replayed on the right](assets/jellyfish.gif)

<sub>Procedural reference · 213 actions · One frame per four actions · Offline CPU replay</sub>

</div>

OpenHandDraw-Sim is a research toolkit for studying how drawings come together. Start with a reference image and follow a stroke from the drawing plan to a sequence of timed pressure samples. Inspect the canvas feedback to see where the system stopped and which tasks still fell short.

The jellyfish above looks nearly complete. So why did the run report partial failure? The demo gives you the evidence to investigate.

## Run the demo

On Linux, install Python 3.11 or later, its development headers and a C++17 compiler. Tested with Python 3.12 and GCC. After package installation the demo runs offline without a GPU, API key, Krita or external dataset.

```bash
git clone https://github.com/saveacd/OpenHandDraw-Sim-Community.git
cd OpenHandDraw-Sim-Community
python3 -m venv .venv
source .venv/bin/activate
CC=gcc CXX=g++ python -m pip install -e '.[dev]'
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

## Explore the system

- **Geometry** — Follow a crossing from [vectorization](src/m2_vectorizer.cpp) to the [stroke graph](src/stroke_graph) and [region assignment](src/v2/vam.py).
- **Planning** — Trace a priority from the [planner](src/v2/llm_planner.py) through the [constraint compiler](src/v2/pdl_compiler.py).
- **Execution** — Inspect the [motor model](src/v2/bionic_motor.py), [canvas adapter](src/arch_v2/canvas_adapter.py) and [feedback loop](src/v2/v2_production_runner.py).
- **Distillation** — Compare [canvas registration](src/distillation/canvas_registration.py), [inferred motion](src/distillation/deep_motion_inverter.py) and the [knowledge store](src/v2/dkh.py). Ordinary video cannot uniquely determine tablet pressure or artist intent.

The [Krita bridge](krita_plugin) and [Android prototype](android) are experimental. Native backends may operate real input devices. Use an isolated test session with a blank canvas. To explore video or tutorial ingestion with your own authorized materials, run `python -m tools.v2_deep_distiller_v3_1 --help` or `python -m tools.v2_book_distiller --help`. Online modes may incur charges and send images, text or derived data to external providers. Review your settings and permissions first. Keep credentials local.

## Contribute

```bash
python -m pytest -o addopts='' -q -rs
```

Try crossing two tentacles and comparing the resulting strokes. [Minimal counterexamples](https://github.com/saveacd/OpenHandDraw-Sim-Community/issues) involving broken paths, duplicate strokes or misleading completion signals are especially welcome. Include the command, environment, terminal status and a shareable input. Remove secrets, private paths and restricted data first.

Released under [Apache-2.0](LICENSE). Artist videos, books, third-party benchmark images and their derived knowledge stores are excluded. See [third-party and data notices](THIRD_PARTY_NOTICES.md).
