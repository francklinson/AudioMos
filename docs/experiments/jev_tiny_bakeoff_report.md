# Jev-Tiny（Qwen-Audio-3.1-Jev-Tiny）打分效果实测

日期：2026-12-03 第二轮修订（含官方示例对照）；2026-12-04 第三轮（逐字官方维度问法）
分支：feat/music-quality-quality-evaluation 的基线分支 feat/music-quality-evaluation
对照：d1-Omni 否决记录（48 条全坍缩）、听审横评终局（Ming3-Tiny 5/8）

## 背景

FunAudioLLM 2026-11-30 发布的音频决策模型，不生成文本、由专用决策头（Choice/Noul/Score）
直接从隐藏状态读出结构化判断。官方报表称 VoiceMOS/BVCC Spearman 0.873（Tiny）。
第一轮实测判否后复查官方示例，发现两点需要修正：

1. **官方把质量打分拆成 4 个独立维度任务**（quality/noisiness/discontinuity/coloration），
   各有专用问法；第一轮只用整体问法测了全部 4 个劣化轴。
2. 官方仓库自带 **5 条带人工真值标注的样例**（NISQA TEST_LIVETALK），可校验推理管线忠实性。

## 实验设置

- 样本：P4 探针全量 34 条 + 官方 5 条带标注样例
- 推理：HF 原生路径复刻（transformers 5.9.0 + accelerate 1.16.0，bf16，sdpa，单卡 4090），
  权重经官方 HF_EXPORT_COMPLETE.json 的 sha256 全量校验（16 文件 0 坏），
  processor 逐字采用官方 SDK 源码（含 Whisper mel 前端与 `<decide>` 决策 token）
- 脚本：`scripts/jev_tiny_score.py`，缓存 `data/proje/jev_tiny/`（注：目录名为 jev_tiny）

## 结果

### 管线忠实性校验（官方 5 条带真值样例，整体问法）

| 样本 | 人工真值 | Jev-Tiny | 误差 |
|---|---|---|---|
| 1 (c01_f1) | 3.75 | 3.99 | +0.24 |
| 2 (c01_f2) | 3.42 | 3.84 | +0.43 |
| 3 (c01_m1) | 3.54 | 4.03 | +0.49 |
| 4 (c01_m2) | 3.67 | 4.69 | +1.03 |
| 5 (c02_f3) | **0.375** | **4.84** | **+4.47** |

前 4 条方向正确但系统性高估；第 5 条（人工判为极差，NISQA 真值 0.375/4）
模型给 85% Excellent —— **在真实劣化分布上灾难性失效**。权重完整、问法逐字官方，
排除复刻 bug。

### 单调性（正确方向：劣化越重分越低，ρ 应 ≤ −0.8）

第一轮（整体问法）的判定结论需修正：脚本曾把正相关误标为 PASS。
下表为整理后的真实方向性结论：

| 劣化轴 × 问法 | L1→L4 均分 | ρ | 判定 |
|---|---|---|---|
| clipping × 失真维度问法 | 3.88→4.99 | **+0.976** | 反方向完美单调（削波越重分越高） |
| dropout × 断续维度问法 | 3.77→4.81 | +0.643 | 反方向 |
| lowpass × 音色维度问法 | 4.24→4.36 | +0.524 | 反方向 |
| **steady_noise × 噪声维度问法** | **4.68→2.98** | **−0.833** | **PASS（方向正确的强单调）** |
| steady_noise × 整体问法（第一轮） | 4.34→4.50 | +0.190 | 反方向 |

**唯一救活的轴是稳态噪声**：用官方噪声维度问法时模型展现出真实的噪声感知
（L4 时 93% 概率压到 Fair 及以下）。但代价是 L1 轻噪声反而比 clean 高（4.68），
说明模型对"有噪声"敏感、对"噪声轻重的分档"不敏感。

其余三轴全部反方向：**削波越严重分越高**（失真问题下 L4 得 4.99 满分级），
疑似把失真后高激励误读为"清晰有力"；闷（低通）在所有问法下均无感知。

### Noul 接口（命题概率，"音质很差、严重失真"）

| 样本 | P(命题为真) |
|---|---|
| clean_s0 | 0.50 |
| 官方样例1（真值3.75） | 0.53 |
| clipping_L4 | **0.80** |
| steady_noise_L4 | **0.73** |
| lowpass_L4 | 0.40 |
| 官方样例5（真值0.375） | 0.60 |

方向大体正确但区分度弱：clean 与真实好样本挤在 0.50–0.53，
真值 0.375 的灾难样本仅 0.60。作为二分类门控不可用。

## 第二轮结论（第三轮后维持并加强，最终结论见下）

**Jev-Tiny 不通过 P4 一票否决，否决接入整体评分/门控管线。**

- 决定性证据是官方自己的带标注样例：真值 0.375 得 4.84 分，这是分布外失效而非阈值校准问题。
- 单调性 4 轴仅 1 轴方向正确（稳态噪声×专用问法），其余反方向。
- 与 d1-Omni 的坍缩形态不同：Jev-Tiny 概率在动、部分维度有真实感知，
  但**绝对分不可信 + 方向半数错误**，比"全坍缩"更危险（会给出自信但错误的排序）。
- 官方报表的高相关性（VoiceMOS 0.873）无法在"真实录音 + 合成劣化"分布复现；
  推测报表数字来自完整版模型或 NISQA/VoiceMOS 同分布数据。

## 第三轮（2026-12-04）：逐字官方维度问法复测

复查官方实例发现两个此前未逐字对照的关键事实，据此补测（脚本
`scripts/jev_tiny_dims.py`，缓存 `data/probe/jev_tiny_dims/`）：

1. **官方 GitHub 仓库（QwenAudio/Qwen-Audio-Jev）`examples/tasks/` 下每个质量维度
   任务有逐字固定问法**（catalog.json），共 5 维：quality/noisiness/discontinuity/
   coloration/loudness。之前维度问法为转述，本轮逐字采用原文。
2. **每个维度自带 5 条带人工真值样例**（NISQA TEST_LIVETALK，含各维度独立真值），
   可直接对齐验证——这是官方实例里最强的校验工具。
3. 同时复核了推理管线的忠实性：逐字节官方 `worker.py` 单独子进程跑官方样例
   （/tmp/jev_run_1..5），与常驻复刻路径输出一致（bf16 噪声 <0.02 分），
   c02_f3 真值 0.375 官方路径同样给 4.87。排除复刻 bug 的最后一丝可能。

### 官方带真值样例 × 逐字官方维度问法（n=5，对齐人工真值）

| 维度问法 | Pearson | Spearman | MAE |
|---|---|---|---|
| quality | **−0.646** | −0.100 | 1.34 |
| noisiness | **−0.808** | −0.300 | 1.38 |
| discontinuity | −0.035 | −0.500 | 0.51 |
| coloration | −0.392 | −0.700 | 1.28 |
| loudness | −0.472 | −0.600 | 0.67 |

**全部 5 个维度的相关系数为负**。即在官方自带的、官方自己挑的演示样例上，
Jev-Tiny 的输出排序与人工真值**方向相反**。官方报表的 Pearson 0.8
（NISQA/VoiceMOS）在本机权重 + 官方问法 + 官方样例下完全无法复现，
且逐维度看连方向都不对——这不是"问法用错"能解释的。

### P4 单调性（轴 × 逐字官方维度问法，每条 2 源）

| 轴 × 维度问法 | L1→L4 均分 | ρ | 判定 |
|---|---|---|---|
| clipping × coloration | 4.31→4.56 | +0.214 | FAIL |
| clipping × quality | 4.25→4.80 | **+0.833** | FAIL(方向反) |
| dropout × discontinuity | 3.78→4.82 | +0.619 | FAIL |
| dropout × quality | 4.31→4.66 | +0.429 | FAIL |
| lowpass × coloration | 4.24→4.35 | +0.143 | FAIL |
| lowpass × quality | 4.17→4.23 | +0.095 | FAIL |
| **steady_noise × noisiness** | **4.70→2.97** | **−0.976** | **PASS** |
| steady_noise × quality | 4.34→4.50 | +0.238 | FAIL |

与第二轮结论一致且更强：**唯一方向正确且强单调的仍是稳态噪声 × 官方噪声问法
（ρ=−0.976）**，其余全部 FAIL。逐字问法没有救回任何其他轴。

## 结论（三轮汇总，维持否决）

**Jev-Tiny 不通过 P4 一票否决，否决接入评分/门控管线。**

- 官方自带真值样例上 5 个维度相关全部为负（Pearson −0.04 ~ −0.81），
  最能说明问题的是 noisiness：官方报表口径里这是它擅长的维度，
  实测对齐官方自己的真值却得到 **r=−0.808 的反相关**。
- 单调性三轮累计：仅稳态噪声 × 官方噪声问法一个组合 PASS（ρ=−0.83/−0.98 两轮复现），
  其余组合全部 FAIL，削波在两种问法下均完美反方向。
- 与 d1-Omni 的坍缩形态不同：Jev-Tiny 概率在动、部分维度有真实感知，
  但**绝对分不可信 + 方向多数错误**，比"全坍缩"更危险（会给出自信但错误的排序）。
- 官方报表的高相关性（VoiceMOS/NISQA Pearson 0.8+）在"官方权重 + 官方问法 +
  官方样例"的最有利条件下都无法复现，无法归因于我方分布差异。

## 遗留

- 完整版 Jev（35B-A3B，~70GB，NC 许可）资源与许可均不允许，不再尝试。
- Jev-Tiny 的噪声维度感知（官方噪声问法下 ρ=−0.83/−0.98 两轮复现）是唯一亮点，
  若未来需要"有无噪声"二值检测可单独评估，不适合连续分档，更不适合整体 MOS。
- **实验环境已于 2026-12-04 清理**：HF 缓存权重（1.8GB）、官方 venv /tmp/jev_venv（5.6GB）、
  本地复刻 /tmp/jev_local 及全部 /tmp 运行产物均已删除。
- 保留物：本报告、脚本（scripts/jev_tiny_score.py + scripts/jev_tiny_dims.py）、
  全部实测结果缓存（data/probe/jev_tiny/ 34 条 + data/probe/jev_tiny_dims/ 65 条）、
  官方任务实例 docs/experiments/jev_official_examples/（五维度逐字问法 + 真值样例）。
- 若需重跑：`huggingface-cli download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` 拉权重，
  按 README 建 transformers 5.3.0 环境，从 GitHub 官方仓库取 SDK；
  脚本中 /tmp/jev_local、/tmp/jev_demo_audios 路径需相应调整（官方演示音频可从
  jev_official_examples 各 samples.jsonl 引用的官方仓库 examples/audios/tasks/ 重新下载）。

---

## 第四轮（2026-12-05）：GGUF 版复验 + 用法彻底排查

背景：audio.cpp v0.9.7 后（dev e220d21）上游原生支持 `qwen_audio_jev` 家族（cls 任务，
离线+流式）。用官方 GGUF（q8_0，sha256 前24位 `14c2c22fdcb52592e4d417bc`）在同一套
官方真值样例上复验，并逐项排查"是否用法不对"。

### 用法排查（全部排除）

| 疑点 | 验证 | 结论 |
|---|---|---|
| 问法不一致 | 逐字比对 catalog.json / samples.jsonl / examples/score.json | 一致 |
| 音频下载损坏 | 官方文件名即内容 sha256 前24位，逐条比对 | 5/5 完整 |
| 真值口径错 | README "native target=MOS−1"；相关性对平移不敏感，双口径重算 | 结论不变 |
| CLI 构造错 | normalized MAE 0.262 vs 上游官方 Q8 报告 0.215（样本子集不同） | 口径一致 |
| n=5 太少 | 34 条 P4 探针单调性复测 | 失效系统性 |

### 结果

官方真值 25 条（5 维×5 条，MOS 口向）：全部 Pearson=−0.473，与 Python 版（−0.04~−0.81）逐维吻合。
P4 单调性（ρ≤−0.8 为 PASS）8 项仅 1 项通过——仍是唯一 PASS 的 steady_noise×noisiness
（GGUF ρ=−1.000 vs Python ρ=−0.976）；clipping×quality 反向完美单调（clean 4.23→L4 4.82）。

**交叉验证**：noul 决策头 sarcasm/turn_completion/speech_overlap 14 条对 13 条（93%，
上游官方报 80%）——同一模型同一调用链分类正常，唯质量评分头失效。
排除权重损坏/调用错误/音频错误的一切可能。

### 结论（终版）

- 否决对 GGUF 版同样成立；Python 与 GGUF 行为一致（量化未引入新差异）
- 速度优势显著（~2s/条，权重 1.2G 部署轻），但**判别力为零的方向性失效无法用工程手段弥补**
- 保留窄用途：稳态噪声探针（scripts/jev_gguf_eval.py，score 子命令 --dim noisiness）
- Python 版脚本（jev_tiny_score.py / jev_tiny_dims.py）与 /tmp/jev_local HF 栈已清理，
  权重收敛至 models/Qwen-Audio-Jev-GGUF/（q8_0 单份）
