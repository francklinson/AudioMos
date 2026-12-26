# SALMONN-SQA 基线对照方案设计

> 定位：本文档是 `audio_llm_diagnosis_design.md`（AI 听诊总体设计，2026-11-19）的**补充**，不是替代。总体设计中 SALMONN-7B 被列为"英文生态好、中文弱、仅作对照"——本设计把"对照"这件事落到可执行层面：拿它的**语音质量评估微调版权重**做一次基线横评，产出对主线（Qwen2.5-Omni-7B）选型的参考证据。
> 调研依据：SALMONN 仓库 `speech_quality_assessment` 分支 + 主分支 `models/salmonn.py` 源码级分析（2026-12-14），HF `tsinghua-ee/Speech_Quality_Assessment`。
> 编写时间：2026-12-14

---

## 0. 为什么值得做这次对照（与总体设计的关系）

总体设计的主线是 Qwen2.5-Omni-7B + QualiSpeech 微调。但存在一个未验证的假设：**"从头微调一个通用音频 LLM"优于"使用现成的质量评估专用微调权重"**。SALMONN-SQA 恰好是这个假设的现成反例候选：

| 差异点 | SALMONN-SQA（现成权重） | 主线（Qwen 微调路线） |
|---|---|---|
| 训练数据 | BVCC + NISQA + SOMOS + VoxSim，全部公开基准 | QualiSpeech + 自建 IPC 素材标注 |
| 任务形态 | 7 类评测任务（见 §2） | 本平台诊断 Schema v1 |
| 中文能力 | 无中文训练数据（对照实验即量化这一点） | 主打中文 |
| 获取成本 | 下载即用，零训练 | 数周标注 + 微调 |

对照实验的成本极低（推理验证 1-2 天），而它回答的问题（专用权重够不够用、中文短板有多致命）直接影响主线要不要投入微调。**若 SALMONN-SQA 在英文素材上诊断质量显著优于零样本 Qwen，且中文短板可以通过"英文诊断 + 中文翻译"绕过，主线微调的优先级可以下调。**

## 1. 权重构成与部署预算（实测数据）

### 1.1 权重清单

HF `tsinghua-ee/Speech_Quality_Assessment` 发布的**只是增量权重**（SALMONN 微调时底座全冻结）：

| 文件 | 大小 | 内容 |
|---|---|---|
| `finetuned_SALMONN_7B.pth` / `_2.pth` | 各 0.34 GB | Q-Former + query tokens + 线性投影层 + LoRA（两个文件对应不同训练阶段） |
| `data_json/*.json` | ~数 MB | 全部训练/验证/测试标注（9 个数据集划分文件） |

**必须自行拼装完整底座**（SALMONN README 要求）：

| 组件 | 大小 | 来源 |
|---|---|---|
| Vicuna v1.5 7B | ~12.6 GB (fp16) | `lmsys/vicuna-7b-v1.5` |
| Whisper large-v2 encoder | ~1.5 GB | `openai/whisper-large-v2`（只需 encoder） |
| BEATs | ~0.4 GB | SALMONN README 指引下载 |
| **磁盘合计** | **~15 GB** | |

### 1.2 显存与速度（RTX 4090 24G）

- fp16 推理峰值约 14-16 GB，单卡 4090 可行；代码自带 `low_resource=True`（8bit，约 8 GB）兜底
- 推理速度约 40-60 token/s，单条诊断（音频编码 + 100-200 token 输出）约 2-5 s
- 若做 LoRA 再微调：fp16 batch=1 约 18-22 GB（接近上限），建议开 8bit 底座（约 12 GB 稳跑）
- 本机 8×4090，选最闲卡加载；与现有 AI 听诊服务的 NVML 选卡机制（2026-08-06 验证）复用

## 2. SALMONN-SQA 的任务形态（源码实证）

`speech_quality_assessment` 分支无新架构，全部巧思在数据构造。`prompts/train_prompts.json` 定义 7 类任务：

| 任务键 | 形态 |
|---|---|
| `mos_evaluation_description` | 自然语言质量描述（多维） |
| `mos_evaluation_onlyscore` | 仅输出分数 |
| `mos_evaluation_onlyscore_{nisqa/somos/bvcc}` | 按特定基准评分标准打分 |
| `mos_evaluation_ABtest` | 两段音频对比谁更好 |
| `spk_evaluation_onlyscore` | 说话人相似度打分 |

**与我们体系的映射**（对照点）：

| SALMONN-SQA 任务 | 本平台对应物 |
|---|---|
| `mos_evaluation_description` | AI 听诊诊断输出（自然语言维度描述） |
| `mos_evaluation_onlyscore` | UTMOS/NISQA/Scoreq 数值评分 |
| `mos_evaluation_ABtest` | SAM-Judge（recall/precision/faithfulness 偏好式评分） |
| `spk_evaluation_onlyscore` | TCF 音色还原度 |

**四个公开基准的标注翻译方式**（`data_scripts/generate_nisqa_data.py`）：把 NISQA 的 5 维数值标注按分数段映射成模板化自然语言（"fairly distorted and somewhat discontinuous… noticeable but not intrusive background noise… overall fair"）。注意：**它的"自然语言推理"是模板化回译，不是人工自由标注**——与 QualiSpeech 的真实人工推理描述相比，语言多样性低。这既是它的弱点（表达刻板），也是可利用点（输出规整、易解析）。

## 3. 对照实验设计

### 3.1 素材集

复用总体设计 Stage 0 探针的同一批素材（~50 条，好/中/差各档 + 噪声样本），保证与主线实验可比。另加：

- **英文子集**（≥20 条）：SALMONN-SQA 的主场，衡量它的上限
- **中文子集**（≥20 条）：本平台主场，量化中文短板的实际严重程度
- **IPC 实录素材**（≥10 条）：窄带 8kHz 升采样到 16kHz（SALMONN 输入要求），检验分布外表现

### 3.2 评测任务

| # | 任务 | 目的 |
|---|---|---|
| E1 | `onlyscore` 模式 vs UTMOS/NISQA 栈 | 数值相关性（Pearson/Spearman vs 主观标注，用现有主观试验数据） |
| E2 | `description` 模式 vs 诊断 Schema v1 字段 | 维度覆盖度：SALMONN 的模板维度（噪声/连续性/色度/整体）vs 本平台 5 维（noise/distortion/continuity/naturalness/loudness）的映射完整性 |
| E3 | `ABtest` vs SAM-Judge | 成对偏好一致性（对错判的样本重点复盘） |
| E4 | 四探针移植 | 与主线同款探针（去音频/时移/频移/内容探针），检验它"是否真的在听"——重点看模板化训练是否带来探针免疫 |
| E5 | 中文子集全任务 | 量化中文短板：是彻底失效（输出乱码/拒答）还是降级可用（英文诊断中文音频） |

### 3.3 判据与决策规则

| 结果 | 解读 | 对主线的行动 |
|---|---|---|
| E1 相关性 ≥ 现有 UTMOS 栈，且 E5 显示中文降级可用 | 专用权重路线成立 | 主线微调优先级下调，先试"英文诊断+译文"的零成本路线 |
| E1 相关性 < UTMOS 栈 | 专用权重无优势 | 维持原决策（SALMONN 仅作对照），主线微调照常 |
| E4 探针失败（静音也出诊断） | 权重不可信 | 直接排除，记录在案 |
| E5 中文彻底失效 | 无悬念 | 维持原决策；英文结论仅作能力上限参照 |

### 3.4 不做的事

- **不做 SALMONN 的中文微调**——底座 Vicuna 无中文质量数据，补中文标注的成本与直接微调 Qwen 相当，失去对照意义
- **不集成进平台**——对照实验是一次性评估，不新增平台指标列
- **不评估 ELLSA/video-SALMONN 等家族其他成员**——超出本次对照范围

## 4. 实施要点

1. **拼装顺序**：先加载 Vicuna/Whisper/BEATS 底座 → 再加载 `finetuned_SALMONN_7B.pth`（`strict=False`，代码已处理）→ 推理脚本直接用主分支 `cli_inference.py`
2. **两个 pth 文件**：`_2` 后缀对应二阶段训练（AB 任务），对照以第一个为准，`_2` 仅在 E3 使用
3. **输入采样率**：16kHz 强制（BVCC 等数据集脚本里有重采样提示），IPC 素材需预处理
4. **输出解析**：`description` 模式输出是模板化句子，按已知模板正则解析维度即可，无需 guided_json
5. **网络**：HF 直连不稳，用 hf-mirror 拉取权重（已验证可用）
6. **产物**：对照报告存 `docs/experiments/salmonn_sqa_baseline/`，横评表 + 样例诊断文本 + 探针结果，格式对齐 Stage 0 报告

## 5. 工作量估计

| 项 | 工作量 |
|---|---|
| 权重拼装 + 推理跑通 | 0.5 天（底座下载占大头） |
| E1-E5 全套对照 | 1 天（素材复用 Stage 0） |
| 报告撰写 | 0.5 天 |
| **合计** | **~2 天**（全部推理验证，无训练） |
