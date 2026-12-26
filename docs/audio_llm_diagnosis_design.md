# 诊断侧方案详细设计：基于 Audio LLM 的可解释质量诊断模块

> 前置文档：`audio_llm_quality_survey.md`（调研总览）。本文档展开"诊断侧"——让音频大模型输出**自然语言问题诊断 + 时间定位**，作为现有数值指标体系的补充层。
> 编写时间：2026-11-19

---

## 1. 定位与边界

### 1.1 诊断侧回答的问题

现有 9 项指标回答"**分数是多少**"，诊断侧回答：

| 问题 | 现有管线的空白 | 诊断侧输出示例 |
|---|---|---|
| 差在哪一维？ | 只有 SIG/BAK/OVRL 等粗粒度分数 | "噪声维 2/5：持续空调底噪，0–8s 全程" |
| 什么时间出的问题？ | PESQ/STOI 是整段平均，定位信息被平均掉 | "3.2s–3.5s 出现削波爆音" |
| 为什么差？ | 无归因 | "高频毛刺疑似 Opus 低码率编码 artifact" |
| 和参考比差在哪？ | SI-SDR/PESQ 只给数值差 | "人声 2–4k 共振峰能量明显弱于参考" |

### 1.2 明确不做的事（边界）

- **不参与 final_scores 加权**——诊断输出是文本，不进 `compute_final_scores`（`mos_calculator.py:2163`）的加权管线。避免污染已验证的 r=0.912 客主相关。
- **不作为门控/自动化判据**——d1-Omni 48 条实测打分全坍缩同档、判别力为零的教训（2026-11-18 已否决）适用于一切"直接拿 LLM 分数做决策"的场景。诊断模块的分数只进报告，不进结论。
- **不追求通用音频理解**——只覆盖本平台两类素材：语音（音箱播放/通话）、音乐（已注册参考曲库）。

---

## 2. 输出 Schema 设计（核心）

诊断可靠性 = 输出自由度 × 校准手段。d1-Omni 坍缩的根因之一是自由生成倾向"安全中间分"。因此**输出必须是受约束的结构化 JSON**，而非自由文本。

### 2.1 诊断 JSON Schema

```json
{
  "audio_id": "task123_seg01",
  "overall": {
    "quality_tier": "C",              // 强制五档 A/B/C/D/E（choice 约束，不给连续分）
    "summary": "整体可懂度尚可，主要问题是背景底噪和 3.2s 处的突发爆音"
  },
  "dimensions": {
    "noise": {
      "tier": "C",
      "evidence": [
        {"type": "steady_noise", "span": [0.0, 8.0], "desc": "宽带底噪，疑似空调/风扇"}
      ]
    },
    "distortion": {
      "tier": "D",
      "evidence": [
        {"type": "clipping", "span": [3.2, 3.5], "desc": "削波爆音"},
        {"type": "codec_artifact", "span": null, "desc": "高频金属感，疑似低码率编码"}
      ]
    },
    "continuity": {"tier": "B", "evidence": []},
    "naturalness": {"tier": "B", "evidence": []},
    "loudness": {"tier": "C", "evidence": [{"type": "low_level", "span": null, "desc": "整体响度偏低"}]}
  },
  "vs_reference": {                    // 仅带参考模式
    "verdict": "worse",                // choice: better/worse/similar
    "key_diff": "人声明亮度低于参考，2–4kHz 共振峰能量不足"
  },
  "confidence": "medium"               // high/medium/low，供报告标注
}
```

设计要点：

1. **五档 tier 替代连续 MOS**。档位选择是分类任务，坍缩到中间档的倾向可用 logit 偏置和强制证据约束来抑制；每个非 A 档的 tier 都**必须**附至少一条带时间跨度的 evidence，否则视为无效输出触发重试——把"打分"变成"举证"，这是抑制幻觉和坍缩的关键机制。
2. **维度集合对齐 QualiSpeech 的 11 维体系**（noise/distortion/continuity/speed/naturalness/listening_effort/overall + 4 项描述），保证可以用 QualiSpeech 直接做 SFT 数据；同时裁剪掉本平台不关心的维度（如 speed 对录音素材意义不大，保留但默认折叠）。
3. **`vs_reference` 独立成段**。参考对比是本平台独有场景（参考匹配管线已产出对齐关系），2610.13247 的教训是成对裁判存在 slot 偏差——所以用单向 verdict 而非 A/B 位置判断，且参考段信息以对齐结果（时间偏移、切分）形式注入 prompt，而非让模型自己"对齐"。
4. **span 与切分管线复用**。诊断输入用现有切分产物（预检测→切分后的段落音频），span 是段内相对时间。长音频先切窗（建议 ≤30s 窗、诊断粒度 0.1s），避免模型对长音频时间定位漂移。

### 2.2 输出约束的实现

按优先级：

1. **constrained decoding**：vLLM guided_json / outlines，硬保证 schema 合法。服务化部署（见 §5）天然支持。
2. **两段式生成**：先让模型自由"听审陈述"（CoT），再强制其在给定的选项 token 上做似然选择（tier/verdict/confidence 均为 choice）。分数部分走似然不走采样，可复现。
3. **schema 校验 + 重试**：落盘前 jsonschema 校验，evidence 缺失/tier 全同档等无效模式触发一次降温重试，再无效则记 `confidence: low` 落盘并打标。

---

## 3. 模型选型

候选（均在 4090 24G 单卡可跑 bf16 或 int8）：

| 模型 | 参数 | 中文 | 时长上限 | 优劣 |
|---|---|---|---|---|
| **Qwen2.5-Omni-7B** (Thinker) | 7B | ★★★ | ~30s 稳定 | 首选。中文强、近期开源、有官方 ASR/音色/情感多任务底子，社区微调案例多 |
| Qwen2-Audio-7B-Instruct | 7B | ★★ | ~30s | 备选。2409.16644 / 2509.16975 / 2610.41539 全用它，SFT 配方最成熟，直接可抄 |
| SALMONN-7B | 7B | ★ | ~30s | 英文生态好（QualiSpeech 基准主用），中文弱，仅作对照 |
| GPT-4o-audio / Gemini | API | ★★★ | 长 | 不考虑主路径：数据出内网 + 按量成本 + 不可微调；仅评测期作能力上限参照 |

**决策**：主线 Qwen2.5-Omni-7B；若其微调后诊断质量不达标，退回 Qwen2-Audio（配方成熟度优先）。两者推理代码同栈（transformers/vLLM 均支持）。

显存预算：7B bf16 ≈ 16GB 权重 + 激活，24G 卡单卡可行；int8 可压到 ~10GB 但诊断任务对量化敏感，首期不做。

---

## 4. 分阶段技术路线

### Stage 0：探针验证（1 周内，零训练成本）⭐ 先做这个

在写任何训练代码之前，先回答"这个模型到底有没有在听"。移植 2610.13247 的四探针到本平台素材上，样本量 ~50 条（覆盖好/中/差各档 + 噪声样本）：

| 探针 | 操作 | 判据 |
|---|---|---|
| P1 去音频 | 同 prompt，输入换静音/错配音频 | tier 分布不应与真音频显著一致；若静音也给出 C 档诊断 → 模型在编 |
| P2 换片段 | 同任务、换另一条音频 | evidence 的时间位置应随音频移动 |
| P3 改问法 | 3 种等价中文改写 | tier 一致率 ≥80%；否则结论不可复现 |
| P4 已知缺陷注入 | 对干净素材人工注入削波/丢包/编码劣化（平台丢包实验已有注入工具链，见 `records/丢包*`） | evidence 的 span 应命中注入位置（IoU>0.5），tier 应随劣化程度单调降 |

P4 是本平台独有的杀手锏：**我们有真值**。丢包注入的时间位置是程序已知的，等于免费拿到定位精度的定量评测集。

**Gate**：P3 一致率 ≥80% 且 P4 命中率 ≥60% 才进入 Stage 1/2；否则该模型/该路线止损。

### Stage 1：零样本 + 校准（与 Stage 0 并行）

- 用 §2 schema 直接零样本推理历史任务（复用 `scripts/rake run_task.py` 的离线机制，注意须用 `.venv/bin/python`）。
- **校准层**：模型 tier × 现有客观指标（UTMOS/DNSMOS/PESQ）× 主观分，学一个 tier→描述分布的映射表。不信任零样本绝对档位，只取其 evidence 文本进报告。
- 产出：冷启动版"AI 听诊"报告章节，人工抽检 30 条建立印象基线。

### Stage 2：SFT（核心投入，约 2–3 周）

**训练数据三源**：

1. **QualiSpeech**（首选起步）：15k 样本、11 维分数 + 自然语言描述（noise/distortion 类型与时间、非自然停顿、嗓音感受、综合推理）。已验证 HF 可达（`tsinghua-ee/QualiSpeech`，注意 BVCC 部分需自行下载合并；许可 **CC BY-NC-SA 4.0，仅限研究用途**——若未来商用需替换为自有数据训练版本）。英文数据对中文诊断的迁移有效性是首要消融项。
2. **平台主观数据回译**（独有资产）：主观评测实验的试次数据（试次模型重构后每试次有分数+素材 ID），把同一素材的多听音人分数聚合成"人工 MOS + 维度描述模板"，作为中文 SFT 数据。量级估计几百~几千条，作为 QualiSpeech 之上的中文领域适配层（两阶段训练：QualiSpeech 预热 → 平台数据适配）。
3. **程序化合成**（补定位监督）：用 Stage 0 P4 的注入工具批量生成"已知缺陷+位置"样本，evidence 由注入程序直接写出真值（零标注成本），专攻时间定位能力——这正是 2603.10175 用 GRPO 才补上的能力，我们用真值免费的合成数据在 SFT 阶段先拿一大部分。

**训练配置**：LoRA (r=64, audio encoder 冻结或低秩) on Qwen2.5-Omni-7B，单卡 4090 可训；目标就是 schema 生成任务（输入音频→输出 §2 JSON）。数据格式与 ALLD（2501.17202）的蒸馏对齐思路一致：先训描述质量，分数头后接。

### Stage 3：GRPO 后训练（研究项，视 Stage 2 缺口决定是否做）

仅当 Stage 2 评测显示"描述维度对但时间定位差"或"维度间一致性差"时启动，照 2603.10175 配方：维度特定 reward（维度分数 PCC + 时间 IoU + schema 合法性）。本阶段是纯研究投入，预期收益边际递减，默认**不做**，写进路线图作为可选深化项。

---

## 5. 工程集成设计

### 5.1 模块布局

```
app/algorithms/audiollm/          # 推理封装（对齐 dnsmos/scoreq 的算法模块模式）
    __init__.py
    infer.py                      # 模型加载/卸载、schema 约束推理、校验重试
    schema.py                     # pydantic 模型 + jsonschema
    prompts.py                    # prompt 模板（维度定义、参考信息注入）

backend/app/core/diagnosis_precompute.py   # 仿 compare_precompute.py 的管理器
backend/app/api/diagnosis.py               # API 路由
```

### 5.2 预计算管理器（复用成熟模式）

`DiagnosePrecomputeManager` 完全照抄 `compare_precompute.py` 的四保证：

- **串行**：模块级 asyncio.Lock，一次诊断一个任务（7B 模型推理吞吐有限，且避免与其他指标抢 GPU）；
- **幂等**：结果按 `(task_id, audio_id, model_version, prompt_version)` 落盘 JSON，已有即跳过——诊断结果依赖模型版本，键里必须带版本号，模型/prompt 升级后旧结果自动失效重算；
- **可恢复**：`recover()` 启动时扫描 partial 状态续跑；
- **落盘位置**：`data/diagnosis/{task_id}/{audio_id}.json`，与现有任务结果 JSON 同级的元数据持久化策略。

**GPU 策略**：接入现有 NVML 闲时选卡逻辑（选最闲卡加载，任务完成后卸载释放显存——2026-08-06 已验证该机制生效）。诊断任务默认低优先级，主评分流程繁忙时让卡。

### 5.3 API 与前端

| 端点 | 作用 |
|---|---|
| `POST /api/diagnosis/{task_id}/kickoff` | 触发诊断（非默认，前端勾选） |
| `GET /api/diagnosis/{task_id}/status` | 进度（对齐 precompute status 模式） |
| `GET /api/diagnosis/{task_id}/results` | 汇总 JSON |

前端改动两处：
1. 任务详情页新增"AI 听诊"折叠面板（对齐现有指标折叠面板交互），按维度展示 tier 徽章 + evidence 时间条（时间条复用切分时间轴组件的样式，evidence span 高亮）；
2. 诊断置信度 `low` 的条目灰色弱化 + 免责说明（"AI 诊断仅供辅助定位，不作为评分依据"）。

### 5.4 PDF 报告集成

`mos_report.py`（`build_mos_report_pdf`，line 428）新增章节"AI 听诊摘要"，位于统计之后、明细之前：

- 每音频一行：tier 徽章 + summary 一句话；
- 维度问题 TOP-N 聚合表（如"全任务 12/48 条出现削波，集中在 3–4s 区间"）——这是诊断侧最有报告价值的能力：跨样本聚合缺陷模式，人工听审做不到的规模效应；
- 附录收录完整 JSON（对齐现有"前端展示改动需同步改导出格式"的约定）。

### 5.5 吞吐与成本估算

单条 30s 段推理（7B, 4090, vLLM, 输出 ~400 token JSON）约 2–4s。一个 48 条任务 ≈ 2–3 分钟单卡，完全可接受。vLLM 部署 vs 进程内 transformers：**推荐 vLLM 独立服务**（guided_json 原生支持、continuous batching、与主服务进程隔离避免 CUDA 上下文互相挤占），主服务通过 HTTP 调用，模型加载/卸载由 vLLM 的 sleep/wake 或手动启停控制。

---

## 6. 评测方案（怎么证明诊断模块可信）

| 指标 | 定义 | 数据 | 目标 |
|---|---|---|---|
| 档位一致率 | 模型 tier vs 人工档位（主观分分箱）的加权 kappa | 平台主观数据 | ≥0.4（辅助定位水平） |
| 维度 PCC | 各维度 tier 与人工对应维度分相关 | QualiSpeech test + 平台数据 | ≥0.5（对标公开 SOTA 0.71 的打折预期） |
| 定位 IoU | evidence span vs 注入真值 span | P4 注入集 | ≥0.5 |
| 探针通过率 | §4 Stage 0 四探针 | 50 条混合集 | 全过 |
| 幻觉率 | evidence 中人工核查不存在的缺陷比例 | 抽检 30 条 | ≤20% 并在报告中披露 |

评测跑通后固化成 `docs/experiments/` 下的实验报告（对齐 m1c/m1_damage 报告模式），作为是否扩大使用的决策依据。

---

## 7. 风险与对策

| 风险 | 对策 |
|---|---|
| 打分坍缩复发（d1-Omni 教训） | choice 约束 + 举证强制 + 似然打分三重抑制；评测持续监控 tier 分布熵 |
| 时间定位幻觉 | span 一律要求落在音频时长内且经程序 clamp；合成注入集做定量定位评测 |
| 中文诊断质量不及英文（训练数据偏英文） | Stage 2 两阶段适配；不行则输出英文诊断 + 规则模板转译 |
| QualiSpeech NC 许可限制商用 | 研究阶段用它；商用前用平台数据 + 合成数据重训（数据管线已建好，切换成本低） |
| GPU 与主评分流程冲突 | 复用闲时选卡 + 串行锁 + 低优先级；必要时限流 |
| 报告被误当评分依据 | 前端/PDF 全程"辅助诊断"标注；不进 final_scores（§1.2 硬边界） |

---

## 8. 里程碑

| 阶段 | 内容 | 产出 | 预估 |
|---|---|---|---|
| M0 | Stage 0 四探针 + Stage 1 零样本校准 | 探针实验报告（docs/experiments/），go/no-go 决策 | 1 周 |
| M1 | 推理模块 + 预计算管理器 + 冷启动报告章节 | 内部可用的"AI 听诊" v0（零样本版） | 1–2 周 |
| M2 | QualiSpeech SFT + 注入合成数据 + 中文适配 | 微调模型 + 评测报告 | 2–3 周 |
| M3 | PDF 聚合章节 + 前端时间轴 + 全量历史任务批量诊断 | 正式功能上线 | 1 周 |
| M4（可选） | GRPO 后训练 / 商用许可替换训练 | 视 M2 评测缺口决定 | — |

关键决策点在 M0 末：探针不达标则整个方向止损，沉没成本仅一周。
