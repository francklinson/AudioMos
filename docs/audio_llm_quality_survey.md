# 基于音频大模型（Audio LLM）的音频质量检测调研

> 调研时间：2026-11-19。范围：语音（speech）与音乐（music）两类音频的质量评估中，Audio LLM / LALM 的应用方式、代表性工作、指标水平、局限与落地路径。

---

## 1. 背景：为什么用音频大模型做质量检测

现有客观指标分三类，各有瓶颈：

| 类别 | 代表 | 问题 |
|---|---|---|
| 信号对比型 | PESQ / POLQA / STOI / SI-SDR | 需要参考信号；对非同源录音（实地录制 vs 干净参考）原理性失效（我们项目已实测：PESQ 与主观分 Pearson r 仅 0.3 左右） |
| 无参考回归型 | DNSMOS / UTMOS / SIG/BAK/OVRL | 单一数值输出，无法解释"哪里差、差在哪一维"；域外泛化弱（UTMOS 对带口音合成语音系统性压分）；可被对抗性"hack"（2610.10899） |
| 分布距离型 | FAD (Fréchet Audio Distance) | 只能打系统级分，无法给单条音频打分，与单条主观分相关性差 |

Audio LLM（Qwen2/3-Audio、SALMONN、GPT-4o-audio、Gemini 等）在大规模音频-文本对上预训练，隐式学到了质量、artifact、噪声的表征，理论上可以：
1. **零样本/少样本打分**：prompt 直接要 MOS 或 A/B 判断；
2. **自然语言诊断**：输出"第 3 秒有爆音、高频毛刺"这类可解释描述，而不是一个数；
3. **多维评估统一**：一个模型覆盖 MOS、说话人相似度、A/B 对比、artifact 定位等多个任务。

---

## 2. 代表性工作梳理

### 2.1 语音质量评估（SQA）

**PAM: Prompting Audio-Language Models for Audio Quality Assessment**（2402.00282，ICASSP'24）
- 最早系统研究：用 LTU / SALMONN 等音频语言模型，通过 quality-related prompt 计算回答似然作为质量分。
- 关键发现：ALM 的似然分数与主观 MOS 有相关性，但受限于模型对"质量"语义的理解，相关系数低于专用 MOS 预测器。

**Enabling Auditory Large Language Models for Automatic Speech Quality Evaluation**（2409.16644）
- 微调 auditory LLM（基于 Qwen2-Audio 系），用任务特定 prompt 预测 MOS、说话人相似度（SIM）、A/B 测试结果。
- 除数值外能生成自然语言评估：noisiness / distortion / discontinuity 等。
- 结论：一个微调后的 auditory LLM 可统一覆盖原来需要多个小模型各自负责的任务。

**Audio Large Language Models Can Be Descriptive Speech Quality Evaluators**（2501.17202）
- 提出首个基于真实人工评分生成的自然语言语音评估语料（含总分 + 多维分析 + artifact 定位）。
- 把质量评估从"回归一个数"扩展为"描述性评估"，模型能指出具体问题。

**QualiSpeech**（2503.20290）
- 11 个底层质量维度 + 带推理链的自然语言评语数据集 + benchmark。
- 用于评测音频 LLM 的低层语音质量理解能力——结论是现有模型对低层质量（削波、抖动等）理解仍显著弱于人类。

**Leveraging LLMs for Scalable Non-intrusive SQA**（2508.06284）
- 思路转变：不直接用 LLM 打分，而是用**微调后的 auditory LLM（Vicuna-7B）当伪标注员**，给 10 万条模拟劣化语音打伪标签（LibriAugmented），再训练小型 SQA 模型。
- 两阶段（伪标签预训练 + 人工标签微调）超过纯人工标签训练。**这是解决 MOS 数据稀缺的一条实用路线。**

**Scalable Audio-LLM System for Speech MOS Evaluation**（2610.41539，2026-10）
- 企业级落地案例研究：Qwen2-Audio-7B-Instruct 零样本打分 + 诊断分析 + 适配路线图，面向高频次生产更新的批量离线评估。
- 结论：零样本绝对分不可靠，需要校准（calibration）到企业内自有主观分布后才可用。

**Calibration-Reasoning Framework for Descriptive Speech Quality Assessment**（2603.10175，2026-03）
- 两阶段后训练：①校准阶段对齐预定义感知维度；②GRPO 强化学习（维度特定 reward）增强描述准确性与质量问题的时间定位。
- 达到 SOTA：mean PCC ≈ 0.71（描述性质量评估）。**目前"可解释质量评估"方向的最好成绩。**

**SpeechCritic**（2609.34582）
- 诊断式裁判：给定两段候选，判断谁更好、差异在哪些感知维度（音色/情感/节奏）、依据什么可听线索。
- 关键发现：**直接 prompt 前沿音频语言模型做裁判不可靠**——probing 显示指令遵循不稳定、错误率高；需要参考条件下的偏好学习。

**GPT-4o Voice Mode 初步探索**（2502.09940）
- GPT-4o 在音频理解任务上强于开源 LALM，抗幻觉更好，但质量打分能力未系统评测。

### 2.2 音乐质量评估

**MusicEval**（2501.10811）
- 31 个 text-to-music 系统、2748 条生成音乐 + 专家评分（音乐印象 MI + 文本对齐 TA），是音频 LLM 裁判训练/验证的主力数据集。

**What Do Audio-Language Judges of Generated Music Listen For?**（2610.13247，2026-10）
- **对本方向最重要的批判性工作。** 对 5 个开源音频语言裁判在 MusicEval 全量 2748 条上做四类探针：
  1. 去掉音频只留 prompt；2. 换成同 prompt 其他系统的片段；3. 交换成对裁判中的片段顺序；4. 改写问法。
- 发现：裁判分数中相当一部分方差来自**文本 prompt 和问法**而非音频本身；成对裁判存在顺序偏差。**结论：开源音频 LLM 裁判的"高分相关"可能是虚假的，评估前必须做这类控制实验。**

**MuQ-Eval**（2603.22677）
- 开源的单样本音乐质量指标：冻结 MuQ-310M（音乐理解自监督模型）特征 + attention pooling + 2 层 MLP。
- 在 MusicEval 上达到系统级 SRCC 与闭源 SOTA 相当。**不走 LLM 路线，但说明"强特征 + 浅头"已够用，是 LLM 方案必须对比的 baseline。**

**WhisQ**（2506.05899）/ **DeRA-MOS**（2606.10010）/ **FUSEMOS**（2611.07562）
- 均为 text-to-music MOS 预测的多模态架构（CLAP/Whisper 双编码器、listwise ranking loss 等），主打文本-音频对齐分与音乐印象分的联合预测。属于"专用多模态回归器"而非生成式 LLM。

**Resonate**（2603.11661）
- 反向应用：用大型音频语言模型（LALM）作为**在线 RL 反馈源**优化 text-to-audio 生成——LALM 质量判断能力也可当生成端的 reward model 用。

### 2.3 能力基准（LALM 到底听得出质量差异吗）

**MRMAD**（2608.22236）
- 多轮多音频劣化感知基准，覆盖语音/音乐/音效：让 LALM 在多轮对话中识别劣化类型、比较多段音频。
- 结论：现有 LALM 对音频劣化的感知与推理明显不足——**直接零样本当质量检测器不可行**。

**AudioBench**（2406.16020）：通用 AudioLLM 基准，质量感知不是重点但可作模型选型参考。

---

## 3. 技术路线总结

按"LLM 参与程度"从浅到深排列：

| 路线 | 做法 | 成本 | 可靠性 | 代表 |
|---|---|---|---|---|
| A. 零样本 prompt 打分 | 直接问 LALM "给这段音频的质量打 1-5 分" | 零训练 | 低：绝对分偏移大、问法敏感、顺序偏差 | 2610.41539 零样本部分 |
| B. 校准/标定 | 零样本分数 + 少量自有主观数据做等渗回归/分位校准 | 极低 | 中：排序相关性可用 | 2610.41539 落地路线 |
| C. 监督微调（SFT） | 质量数据集上 instruction-tune（MOS + 描述 + A/B） | 中 | 中高：MOS PCC 可到 0.6-0.7 | 2409.16644, 2501.17202 |
| D. RL 后训练 | SFT 后用 GRPO + 维度特定 reward 强化描述与定位 | 高 | 高：描述性评估 SOTA（PCC 0.71） | 2603.10175 |
| E. LLM 当伪标注员 | LALM 批量打伪标签 → 训练小模型上线 | 中 | 高（最终模型小且稳） | 2508.06284 |
| F. LLM 当对比裁判 | 成对比较 + CoT 理由，聚合成排名（Bradley-Terry） | 低 | 中：必须做顺序/prompt 控制探针 | 2610.13247 |

**与本平台（音箱/语音质量检测）最相关的组合建议：**
- 落地打分：路线 E（伪标签扩数据）+ 现有 UTMOS/DNSMOS 管线，性价比最高；
- 可解释诊断报告：路线 B/C，用 Qwen2/3-Audio 微调输出中文问题诊断（削波、破音、底噪、断续 + 时间定位），作为现有 PDF 报告的"专家听审"章节；
- 上线前必须跑 2610.13247 式四探针，确认裁判确实在"听音频"而不是在"读 prompt"。

---

## 4. 已知局限与风险

1. **绝对分不可靠**：所有工作一致显示 LALM 零样本分数与人工 MOS 有系统偏移，只能用相对排序或经校准的分数。
2. **Prompt/顺序敏感性**：问法改写、成对顺序交换会显著改变分数（2610.13247）。
3. **低层质量感知弱**：QualiSpeech/MRMAD 表明 LALM 对削波、抖动、编解码 artifact 等低层劣化的识别显著弱于人类专家和专用指标。
4. **打分坍缩**：与我们 d1-Omni 实测一致（48 条全坍缩同一档位）——生成式输出倾向给出"安全"的中间分，判别力趋零；必须用受约束的输出格式（强制选项/滑块分档）或似然打分替代自由生成。
5. **可被 hack**：质量预测器当 reward 用时会被生成端钻空子（2610.10899）。
6. **算力成本**：7B 级音频 LLM 单条推理远贵于 UTMOS/DNSMOS，不适合全量在线打分，适合批量离线诊断或小规模抽检。

---

## 5. 与现有管线的衔接点（voice_mos 平台）

- `app/algorithms/` 已有 UTMOS、DNSMOS、scoreq 等 9 项指标 → 新增 "audio-llm-diagnosis" 作为可选诊断模块（非默认，勾选触发）。
- 参考已有模式：mos_ref 特征预计算（后台预计算落盘）同样适用于 LLM 诊断，避免阻塞评分主流程。
- 主观实验数据（试次/评分 JSON）可直接用作路线 B 的校准集和路线 C 的微调集——这是本平台相对外部的独有资产。
- 复用 `scripts/rerun_task.py` 离线重跑机制对历史任务批量生成 LLM 诊断，人工抽检验证后再决定是否并入 final_scores 加权。

---

## 6. 论文索引

| arXiv | 标题 | 年份 | 主题 |
|---|---|---|---|
| 2402.00282 | PAM: Prompting Audio-Language Models for AQA | 2024 | 零样本似然打分 |
| 2409.16644 | Enabling Auditory LLMs for Speech Quality Evaluation | 2024 | SFT 统一多任务 |
| 2501.17202 | Audio LLMs Can Be Descriptive SQA Evaluators | 2025 | 描述性评估语料 |
| 2503.20290 | QualiSpeech | 2025 | 低层质量 NL 数据集 |
| 2508.06284 | LLMs as Pseudo-raters for Scalable SQA | 2025 | 伪标签路线 |
| 2509.16975 | CoT Audio Editing Evaluation (Qwen2-Audio) | 2025 | LLM-as-Judge |
| 2603.10175 | Calibration-Reasoning + GRPO | 2026 | 描述性 SQA SOTA |
| 2609.34582 | SpeechCritic | 2026 | 诊断式裁判 |
| 2610.41539 | Scalable Audio-LLM MOS System (企业落地) | 2026 | 校准路线图 |
| 2610.13247 | What Do Audio-Language Judges Listen For? | 2026 | 裁判有效性探针 |
| 2603.22677 | MuQ-Eval | 2026 | 音乐单样本指标 |
| 2501.10811 | MusicEval 数据集 | 2025 | 专家评分音乐集 |
| 2608.22236 | MRMAD | 2026 | 劣化感知基准 |
| 2610.10899 | How Hackable Is Your Speech Quality Metric? | 2026 | 指标鲁棒性 |
