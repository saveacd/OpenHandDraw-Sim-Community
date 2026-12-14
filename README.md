<div align="center">

# OpenHandDraw-Sim

**一张线稿，如果要从白纸开始画，第一笔落在哪里？**

[English](README.en.md) · [跑一次绘画](#跑一次绘画) · [读懂笔迹](#读懂笔迹) · [参与实验](#参与实验)

![左侧为程序生成的水母线稿，右侧为引擎按记录的动作顺序在 CPU 画布上重绘的过程](assets/jellyfish.gif)

<sub>原创参数曲线输入 · 213 个动作 · 每 4 个动作采样一帧 · CPU 离线回放</sub>

</div>

OpenHandDraw-Sim 是一个研究**绘画过程**的开源实验室。给它一张参考图，你可以拿到绘制计划、带时间和压力的笔迹、画布反馈与最终图像。把画面停在任意一笔，沿着动作 ID 往回查，就能看到这笔属于哪个任务、走了什么路径、画完后还有哪些区域没达标。

上面这只水母也留下了一个值得研究的问题。线条看起来已经很完整，为什么系统仍然报告部分失败？往下跑一遍，就能自己检查它的判断。

## 跑一次绘画

在 Linux 上准备 Python 3.11+、对应的开发头文件和支持 C++17 的编译器。以下示例在 Python 3.12 和 GCC 上验证。安装依赖需要联网，之后示例可离线运行，无需 GPU、模型密钥、Krita 或额外数据集。

```bash
git clone https://github.com/saveacd/OpenHandDraw-Sim-Community.git
cd OpenHandDraw-Sim-Community
python3 -m venv .venv
source .venv/bin/activate
CC=gcc CXX=g++ python -m pip install -e '.[dev]'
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

## 从图像到一笔

| 研究方向 | 代码入口 | 可以动手验证的事 |
| --- | --- | --- |
| 视觉与拓扑 | [矢量化](src/m2_vectorizer.cpp) · [笔画图](src/stroke_graph) · [区域归属](src/v2/vam.py) | 两条曲线相交时，哪些线段会被连在一起？ |
| 计划与约束 | [规划](src/v2/llm_planner.py) · [技法编译](src/v2/pdl_compiler.py) | 一个区域的优先级怎样传给下游？ |
| 运笔与画布 | [运动模型](src/v2/bionic_motor.py) · [画布适配](src/arch_v2/canvas_adapter.py) · [执行循环](src/v2/v2_production_runner.py) | 沿弧长观察速度、压力和收锋，比较反馈前后的动作 |
| 视频蒸馏 | [画布配准](src/distillation/canvas_registration.py) · [运动反演](src/distillation/deep_motion_inverter.py) · [知识库](src/v2/dkh.py) | 区分逐帧观测、轨迹估计与模型推断 |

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
