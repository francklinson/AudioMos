# SALMONN-SQA 基线对照实验报告

> 实验时间：2026-12-14。设计文档：`docs/salmonn_sqa_baseline_design.md`（2026-12-14）。
> 目的：验证"现成质量评估专用微调权重"对照主线（Qwen 微调路线）的参考价值，回答"专用权重够不够用、中文短板有多致命"。

## 一、实验设置

| 项 | 值 |
|---|---|
| 权重拼装 | Vicuna-7B-v1.5 + Whisper-large-v2 encoder + BEATs_iter3 + `finetuned_SALMONN_7B.pth`（E3 用 `_2.pth`） |
| 增量权重验证 | ln_speech / speech_llama_proj / speech_query_tokens 与 ckpt 逐位一致（`torch.allclose=True`），LoRA r=8 仅 q/v_proj，crossattention 宽度 2048 = Whisper1280+BEATs768 确认双编码器路径生效 |
| 环境 | 独立 venv `.venv_salmonn`（transformers 4.28 + peft 0.3 + torch 2.0.1+cu117 + numpy<2），与主 venv 隔离 |
| 素材 | P4 探针 34 条（4 劣化轴 × 4 强度 × 2 源 + 2 clean），16kHz 单声道，源为**中文语音**（data/ref/ref_001/ref_002） |
| 显存/速度 | RTX 4090 fp16 约 15GB；onlyscore ~0.9s/条，description ~1.5s/条（beam=4） |

## 二、E1 数值评分 vs 注入等级（核心判据）

Spearman ρ 为负（注入越强分越低才是正确方向），表中按 |ρ| 排序：

### onlyscore（通用评分模板）

| 轴 | ρ | 分数档位 | 判读 |
|---|---|---|---|
| steady_noise | **-0.855** | 6/5/3（L1-L4） | 强弱档区分良好 |
| clipping | -0.684 | L1-L3 全 5-6，仅 L4 掉到 2 | 只识别重度削波 |
| dropout | -0.481 | 仅 L4 掉档 | 只识别重度丢帧 |
| lowpass | **0.0（全 5-6 分）** | 完全无区分 | **频带限制完全失效** |

### onlyscore_nisqa（NISQA 口径）

| 轴 | ρ | 分数档位 |
|---|---|---|
| clipping | -0.845 | 4→3→2 |
| steady_noise | -0.821 | 4→3.2→2.4 |
| dropout | -0.767 | 4→3.6→2 |
| lowpass | **None（全 4.0）** | 常数坍缩 |

**E1 结论**：中重度劣化（L3/L4）方向正确且档位拉开，显著优于零样本 Qwen（后者 8dB 噪声都说"清晰"）；但 L1/L2 轻度劣化几乎全部漏检（与 clean 同分），**lowpass 轴全档失效**——NISQA 训练集含频带劣化但形态不同（codec 带限 vs 硬低通截止），分布外泛化失败。

## 三、E2 自然语言描述 vs 诊断 Schema

34 条输出仅 13 个唯一文本，呈明显模板回译风格（设计文档 §2 预判命中）：

- clean 与 L1/L2 劣化输出**一字不差**的 "exceptional/excellent...free from distortion"——轻度劣化完全听不出
- L4 削波正确输出 "compromised due to distortion and discontinuity"
- lowpass_L4 仍输出 "excellent...free from distortion"——与 clean 无差别
- 维度覆盖：噪声/失真/连续性/整体四维齐全，可正则解析（工程可用性尚可），但语言多样性低、无定位信息

## 四、E3 AB 成对对比（vs SAM-Judge 对应物）

**FAIL（出局）**。用 `_2` 二阶段权重 + SOMOS 式拼接（1s 静音间隔）后：

- 6 组对子（含 clean vs L4 的明显优劣对）全部退化为**单段质量描述**，不输出 "The former/latter"
- 完全相同的对子（clean_s0 vs clean_s0）与明显优劣对输出**完全相同**——对第二段音频的信息未利用
- 判断：SOMOS 是 TTS 同句成对合成数据；我们的"真实录音+信号劣化"拼接形态分布外，AB 头失效

## 五、E4 探针（是否真的在听）

- **静音**：onlyscore 给 2.5（未触发满分模板 ✓），description 编造 "noticeable distortion and discontinuity"（描述内容与输入不符 ✗）
- **纯白噪声**：onlyscore 与 description 均**空输出**（beam search 首 token 即 EOS）——训练分布外直接崩溃
- 判定 **PARTIAL**：没有"静音也出满分诊断"的坍缩（比 AF3/Qwen 直出方案强），但鲁棒性差，纯噪声输入会静默返回空串（工程上须做空输出防御）

## 六、E5 中文短板量化

P4 素材源即中文语音，故 E1/E2 已隐含中文测试——**中文音频上评分与描述均正常工作**，中文短板比设计文档预期轻：

- 中文开放提问（"请评价这段语音的质量"）：能用中文回答，但内容空泛（"质量很好，但存在一些问题，尤其是在频率上"）
- 中文问"指出存在的问题"于 clipping_L4：正确答"质量很差，缺乏清晰度和连贯性"
- **代价**：SQA 微调把通用能力覆写掉了——中文转写模板返回质量描述、英文内容问答返回 "It"。该权重只能做质量评估，不能兼做听审转写
- 判定：中文**降级可用**（非彻底失效），落在设计文档 §3.3 第一行的场景

## 七、对照总结（vs 现役栈）

| 维度 | SALMONN-SQA | Ming3-Tiny（现役听审） | UTMOS/NISQA（现役评分） |
|---|---|---|---|
| 重度劣化检出 | ✓（L4 全轴） | ✓ | ✓ |
| 轻度劣化（L1/L2） | ✗ 与 clean 同分 | 部分 | ✓（数值连续） |
| lowpass 轴 | **✗ 全档失效** | 部分 | ✓ |
| 定位能力 | ✗ | ✗（P2 已证） | ✗ |
| 输出可解析性 | ✓ 模板规整 | 需词典解析 | 数值 |
| 中文 | 降级可用 | 主场 | 主场 |
| 通用能力 | ✗ 被覆写 | ✓ | n/a |

## 八、结论与对主线的建议

按设计文档 §3.3 判据：

1. **E1 相关性不低于现有数值栈的部分轴**（steady_noise ρ=-0.855），但 lowpass 全轴失效 + 轻度劣化漏检，整体**不优于** UTMOS/NISQA 栈——判据命中第二行：**专用权重无全面优势，维持"SALMONN 仅作对照"的原决策**。
2. **E5 中文降级可用成立**，"英文诊断+译文绕过中文短板"的零成本路线理论上可行——但 E2 显示其描述维度只有 4 维且轻度劣化全漏，信息量不足以支撑本平台 5 维诊断 Schema，实用价值有限。
3. **E3 AB 对比出局**、E4 纯噪声崩溃：对"接入平台"的任何设想均给出否定证据。
4. **对主线（Qwen/QualiSpeech 微调）的增量认知**：
   - 模板化回译训练（SQA 的数据构造方式）能教会模型"低分词汇"但教不会"轻度劣化感知"——QualiSpeech 式真实人工推理描述作为训练数据的价值得到反向佐证
   - 微调会覆写底座通用能力（转写丢失）——主线微调若要保留听审转写需考虑数据配比或 LoRA 隔离
   - 探针协议（静音/纯噪声）应纳入主线验收标准：SQA 权重过探针但纯噪声空输出，说明探针要同时防"瞎编"和防"崩溃"两种失败模式

## 九、产物清单

- 权重：`models/salmonn_sqa/`（sqa/ 0.7GB 增量 + base/ ~19GB 底座，含 BEATs_iter3.pt 取自 hf-mirror `lpepino/beats_ckpts`，Azure 官方直链已失效）
- 代码：`salmonn_code/`（bytedance/SALMONN `salmonn` 分支 + SQA 分支 prompts 合入）
- 评测脚本：`scripts/salmonn_sqa_eval.py`（infer/analyze 两模式，断点续跑）
- 原始结果：`data/probe/results/salmonn-sqa/`（onlyscore/description × 34 条 + onlyscore_nisqa × 34 + analysis.json + probes.json）
- 环境：`.venv_salmonn/`（勿与主 venv 混用；numpy 必须 <2）

## 十、环境坑记录（追加）

- bytedance/SALMONN 无 `main`/`master` 分支，代码分支叫 `salmonn`，SQA 数据构造在 `speech_quality_assessment` 分支
- BEATs 官方 Azure blob SAS 签名过期，改用 hf-mirror `lpepino/beats_ckpts`（BEATs_iter3.pt 361MB，校验可用）
- hf-mirror 大文件下载会无流量卡死（连接活但 0 速），须杀掉 aria2 `-c` 续传，重启即恢复
- transformers 4.28 加载 whisper 需要 `safetensors` 包（不在 SALMONN requirements 里）
- torch 2.0.1 与 numpy 2.x 二进制不兼容，必须钉 numpy<2
- pytorch.org 官方 wheel 源在此网络极慢（~50KB/s），tuna pypi 的 manylinux wheel 可 aria2 满速拉
