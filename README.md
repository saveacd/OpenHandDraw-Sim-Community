# OpenHandDraw-Sim

**从画理到笔迹，让 AI 规划每一步，让本地算法落下每一笔。**

[English](README.en.md) · [双通道蒸馏](#双通道蒸馏) · [绘画执行架构](#绘画执行架构) · [离线体验](#离线体验) · [验证知识贡献](#验证知识贡献)

画一只眼睛，画师会决定哪里加重、哪里留白，还要在几毫米的线条里完成提按和收锋。**前一个问题关乎判断，后一个问题关乎动作。** OpenHandDraw-Sim 研究怎样把两者联系起来，在忠于参考图的同时，生成可以观察、回放和检验的绘画过程。

系统从绘画书籍和真人绘画录像中提取知识。给定一张新原画，AI 规划器可以检索画理、安排绘制顺序，编译器把策略转换为约束，本地 CPU 再生成带时间和压力的笔迹，在软件画布或 Krita 中分批作画。画布回读让系统有机会在下一笔之前修正判断。

## 双通道蒸馏

[![绘画知识蒸馏系统。书籍与真人录像经认知和技法两条通道进入 DKH，分别服务于规划和执行。](assets/distillation.svg)](assets/distillation.svg)

这里的“蒸馏”指把材料整理成**能检索的经验和能执行的参数**。新增一条画理或替换一组运笔参数，可以通过知识版本管理完成，无需重新训练绘图模型。

| 通道 | 从材料中提取什么 | 以画眼睛为例 |
| --- | --- | --- |
| **K-C 认知知识** · 为什么这样画 | 适用对象、条件、推荐动作、理由、反例和来源证据 | 上眼睑遮住虹膜时，强调瞳孔上方的短弧，保留高光。下眼睑不必整圈描重。 |
| **K-E 执行知识** · 具体怎样画 | 轨迹、节奏、线宽变化、运笔参数及其适用范围 | 沿弧线调整速度和压力，临近眼角逐渐提笔，观察线尾是否自然变细。 |

书籍和录像是材料来源，K-C 和 K-E 按用途划分。一段录像既能提供落笔顺序的线索，也能用于估计运动参数。[视频分析](src/distillation)先对齐画布，尽量消除缩放和平移的影响，再从连续帧的变化中提取笔迹。普通录像能看到墨迹变化，**真实压感和画师意图仍需额外证据**。

[DKH 绘画知识中枢](src/v2/dkh.py)用 Markdown、JSON 和 NPZ 保存卡片、规则与数值模型，用 SQLite / FTS5 建立可重建的索引。知识条目关联证据和版本，便于追查一项建议从何而来，以及某次运行使用了哪一版知识。

## 绘画执行架构

[![V2.0 R2 总工程架构。原画经几何分析、视觉锚定、认知规划和编译后交给仿生执行引擎。画布读数用于局部反馈与条件重规划。](assets/architecture.svg)](assets/architecture.svg)

以上两图按项目原始架构图重绘。V2.0 R2 是架构设计版本，图中的案例回流代表长期目标。下面沿着上眼睑这条线，看看各层怎样交接。

1. **找到要画的线。** M1/M2 分解原画、提取[几何笔画](src/m2_vectorizer.cpp)。[VAM 视觉锚定](src/v2/vam.py)尝试把线段关联到眼睛等区域，无法可靠归属的几何仍可保留。区域标签是否正确需要另行验证。
2. **L1 决定画什么、何时画。** [认知规划器](src/v2/llm_planner.py)在启用知识时可检索 K-C，结合原画和区域信息选择策略。例如先确认轮廓，再决定哪里需要加重。
3. **L2 确认计划能否执行。** [PDL 编译器与 HDA 仲裁](src/v2/pdl_compiler.py)校验任务依赖、区域和算子约束。若加粗会破坏原画的硬性保真约束，保真约束优先。互相矛盾的必做与禁止要求可触发停止和上报。
4. **L3 生成实际笔迹。** [仿生运动与技法算子](src/v2/bionic_motor.py)负责运动生成、技法执行与有限精度控制，对应图中的 MFE、HTE 和 HVM。可用的 K-E 模型经绑定后参与速度、提按、收锋等参数计算。[执行循环](src/v2/v2_production_runner.py)分批发送动作。
5. **M4 回读，M5 检验。** [画布适配器](src/arch_v2/canvas_adapter.py)提供当前像素，供后续批次调整。启用在线补救且请求预算允许时，失败任务可回到 L1 重新规划。[独立评价模块](src/arch_v2/m5_v2_evaluator.py)提供几何、时序和像素核验方法。

## 离线体验

在 Linux 上准备 Python 3.11+、对应的开发头文件和支持 C++17 的编译器。以下示例在 Python 3.12 和 GCC 上验证。安装依赖需要联网，之后两个示例均可离线运行，无需 GPU、模型密钥、Krita 或额外数据集。

```bash
git clone https://github.com/saveacd/OpenHandDraw-Sim-Community.git
cd OpenHandDraw-Sim-Community
python3 -m venv .venv
source .venv/bin/activate
CC=gcc CXX=g++ python -m pip install -e '.[dev]'
```

### 实验一 · 把画理存入知识库

[这段原创笔记](examples/eyelid.md)描述了上眼睑的轻重。运行后查看检索出的概念、适用对象和反例。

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

本例用离线规则提取出 **1 张 K-C 卡片、0 条 K-E 规则**。它演示了知识的提取、入库和检索。要研究卡片能否改变规划，还需在绘画运行中显式使用对应知识版本。

### 实验二 · 观察算法如何逐笔作画

![程序生成的水母参考图与 CPU 画布上的逐笔回放](assets/jellyfish.gif)

这个独立示例关闭了两条知识通道，方便单独检查几何和执行。动图展示 213 个动作，每 4 个动作采样一帧。

```bash
python -m examples.demo
```

打开 `outputs/jellyfish/rendered_final.png` 查看画布。还可以生成上方的动图，或换一张自己的黑白线稿。

```bash
# 需要 DejaVu Sans 字体，写入 outputs/jellyfish/replay.gif
python -m examples.replay

# 建议先用短边约 400 像素、白底、线条分明的 PNG
python -m examples.demo --image sketch.png --out outputs/my-sketch
```

每次运行请使用新输出目录。默认示例先在本地生成计划，再固定计划执行。它只使用几何信息，关闭知识检索和在线补救。动图按动作顺序压缩时间，导出前会逐像素核对回放末帧与原渲染图。

## 读懂笔迹

以 `outputs/jellyfish/` 为例，按你想回答的问题打开文件。

| 问题 | 文件 | 从哪里看起 |
| --- | --- | --- |
| 先画哪里？ | `plan.json` | 策略与区域优先级 |
| 一笔怎么走？ | `actions.json` | 从 `points` 读取 x、y、pressure、t_ms |
| 为什么停笔？ | `v2_execution_report.json` | 按 `task_id` 关联任务、完成条件与反馈 |
| 结果怎么样？ | `v2_run_summary.json` | 分开查看终止状态、参考图指标与请求量 |

**水母实验的实测结果**为 `PARTIAL_WITH_FAILURES`。9 个线稿任务完成，8 个明暗任务失败，1 个明暗任务跳过。模型请求为 0。这个例子展示了几何重绘与动作重放。线条重合度无法证明用笔像真人，也无法说明明暗阶段已经完成。

## 验证知识贡献

一条知识被检索到之后，还要检查它是否适用、是否编译进任务、是否改变最终保留的动作。运行摘要中的 `ke_model_runtime_telemetry` 可用于追踪执行模型。**`APPLIED` 只能说明模型参与了执行，`EFFECTIVE` 需要额外的对照证据。**

例如要验证收锋技法，可以固定原画、计划、笔刷与随机种子，只切换压力模型。比较末端压力、线宽和画布像素，再检查是否损伤轮廓。仓库提供[认知配对实验](tools/run_v4_cognitive_pair.py)和[压力回放对照](tools/replay_v4_pressure_pair.py)工具。实验需要相应输入和知识版本。单次终图得分不足以证明某项技法有效，自动筛选成功案例并持续改进知识库仍待验证。

### 实验性功能

- **真实画布**提供 [Krita 桥接](krita_plugin) 与 [Android 原型](android)。原生路径需要额外环境，可能操作实际输入设备，请在隔离的测试会话和空白画布中使用。
- **视频与教程蒸馏**可通过 `python -m tools.v2_deep_distiller_v3_1 --help` 和 `python -m tools.v2_book_distiller --help` 查看参数。请自备获授权的材料。普通绘画录像无法唯一恢复真实压感或画师意图。
- **在线规划**可能向第三方模型发送图像、文字或派生数据并产生费用。请先检查配置和数据授权，密钥仅放在本地环境。示例不会调用这些服务。

## 参与实验

```bash
python -m pytest -o addopts='' -q -rs
```

先试试把水母的两根触须画成交叉线，再对比两次的动作与终图。欢迎通过 [Issues](https://github.com/saveacd/OpenHandDraw-Sim-Community/issues) 分享最小反例，尤其是断线、重复落笔和误判完成的情况。请附运行命令、环境、终止状态和可公开的输入，提交前移除私密路径、密钥和未授权素材。

本项目以 [Apache-2.0](LICENSE) 发布。公开仓库包含源码、合成样例和可独立运行的测试，未附画师视频、书籍、外部基准图或其蒸馏知识库。详见[第三方与数据说明](THIRD_PARTY_NOTICES.md)。
