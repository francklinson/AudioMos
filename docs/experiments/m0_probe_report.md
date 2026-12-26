# M0 探针实验报告：音频大模型结构化质量诊断可行性验证

> 实验时间：2026-11-19。探针协议：`docs/audio_llm_diagnosis_technical_route.md` 主线二。
> 一票否决判据：P4 缺陷分级单调性（Spearman ≥ 0.8 且无坍缩）。

## 实验设置

- **探针样本**：P4 共 34 条（4 劣化轴 × 4 强度 × 2 源 + 2 clean），注入后经频谱验证可闻
- **协议**：Schema v1 受约束 JSON 输出（五档 tier + 五维 evidence）
- **三栈横评**：

| 栈 | 模型 | 量化 | 显存 | 推理速度 |
|---|---|---|---|---|
| audio.cpp (8391) | Audio Flamingo 3 | Q8 | ~9GB | 0.5s/条 |
| audio.cpp (8391) | Ming3-Audio-Tiny | Q4_K | ~14GB | 3s/条 |
| llama.cpp (8392) | Qwen2.5-Omni-7B | Q4_K_M | ~7GB | 30s/条 |
| llama.cpp (8392) | Qwen2.5-Omni-7B | Q8 | ~10GB | 30s/条 |
| **vLLM (8393)** | **Qwen2.5-Omni-7B** | **bf16 无量化** | ~22GB | 6s/条 |

## 结果：P4 全军覆没（一票否决）

| 栈/模型 | tier 分布 | 四轴单调性 | evidence 与音频相关性 | 判定 |
|---|---|---|---|---|
| AF3 | 全 3;3;3 模板 | FAIL | 无（NISQA 风格模板输出） | ❌ 出局 |
| Ming3 q4 | 27A/6B | FAIL（仅噪声轴弱区分） | 部分（分维追问可恢复检出，但虚警） | ❌ P4 FAIL |
| Qwen Q4 @llama.cpp | 33B/1A | FAIL | **无（clean 与最强劣化一字不差）** | ❌ 出局 |
| Qwen Q8 @llama.cpp | 34B | FAIL | 无（同上） | ❌ 出局 |
| Qwen bf16 @vLLM | **34B** | FAIL | **无（clean 与 25% 削波 evidence 完全相同）** | ❌ **关键对照** |

### 关键对照：vLLM bf16

这是最重要的数据点——**排除了推理栈和量化两个变量**：

```
clean_s0 evidence:           clipping_L4(25%削波) evidence:
- 整段音频中存在轻微的背景噪声。    - 整段音频中存在轻微的背景噪声。
- 整段音频中存在轻微的爆音。        - 整段音频中存在轻微的爆音。
- 整段音频中存在轻微的卡顿。        - 整段音频中存在轻微的卡顿。
- 整段音频中存在轻微的不自然感。    - 整段音频中存在轻微的不自然感。
- 整段音频中响度适中。              - 整段音频中响度适中。
```

同一模型在**官方推荐推理栈 + 无量化**下，结构化输出仍然与音频内容完全无关。

## 核心发现：协议触发的"安全模板"行为

所有 5 个配置呈现同一模式（这是比模型选型更重要的结论）：

```
开放式提问（"这段音频有什么质量问题？"）:
  → AF3: 无（模板模型）
  → Ming3: 准确且细致（听出参考音频拼接痕迹、定位削波到具体句子）
  → Qwen (三栈全部): 准确（"背景噪音，语音清晰度降低"）

结构化 JSON 协议（五维评分 + schema）:
  → 全部输出与音频内容无关的"安全模板"（全 A / 全 B / 全 3 + 复制粘贴 evidence）
```

**音频理解能力在线，但结构化评分指令把它压制了。** 这推翻了技术路线文档的核心假设（"受约束 JSON 输出 + 举证制可抑制坍缩"）——约束越强，模型越倾向输出统计上安全的模板答案。

## 结论与方向修正

1. **P4 一票否决成立**：结构化直出方案（单次推理输出五维 JSON）在当前所有可用模型/栈上不可行。这与 d1-Omni 坍缩结论相互印证，且现在有了完整的三栈横评数据支撑。

2. **存活路线：两段式协议**（Ming3 开放式能力已验证）：
   - 第一段：自由听审陈述（开放式提问，模型能力已被证明）
   - 第二段：由规则解析器（非 LLM）从陈述中提取缺陷类型/位置/严重度，映射到 Schema
   - LLM 只做"听"，结构化交给确定性代码——把"报喜不报忧"的触发点（评分指令）整个移除

3. **Qwen2.5-Omni 的定位修正**：其开放式质量描述能力正常，可作为两段式的第一段候选与 Ming3 竞争；但"直接评分"路线对它已证伪（bf16 都不行，微调才有翻盘可能——进入 M2 议题而非 M1）。

## 工程资产沉淀（复用）

- 7 个注入器 + 频谱验证（`scripts/probe_injectors.py`）——后续合成训练数据直接复用
- 四栈探针客户端（`scripts/probe_run.py`：audio.cpp/llama.cpp/vLLM 分流）
- 探针分析器（`scripts/probe_analyze.py`：Spearman/坍缩/IoU/一致率）
- vLLM/llama.cpp 启停脚本（`scripts/serve_qwen_vllm.sh`、`serve_qwen_llama` 系列）

## 环境坑记录

- hf-mirror CDN 签名 URL 1 小时过期，aria2 长任务必加 `--max-tries=0 --retry-wait=10`
- hub 的 xet 后端在当前网络卡死，大文件用 aria2 直拉 resolve URL
- root 属主缓存目录（flashinfer/vllm/modelinfos）需 `FLASHINFER_WORKSPACE_BASE`/`VLLM_CACHE_ROOT`/`XDG_CONFIG_HOME` 重定向
- vLLM `--limit-mm-per-prompt` 需要 JSON 引号形式 `'{"audio": 1}'`
- audio.cpp ming3 家族：prompt 必须走 `options.prompt`（顶层 text 会混入默认模板）
- vLLM 模型名必须与服务注册名完全一致（`Qwen2.5-Omni-7B` 而非 `Qwen/Qwen2.5-Omni-7B`）


---

## 追加：两段式方案验证（同日晚）

结构化直出证伪后，验证了两段式架构（LLM 自由听审 + 规则解析 × 客观指标确认）：

### 架构

```
音频 → Ming3 开放式听审（"逐条描述质量问题"，无评分指令）
    → 规则解析器：类型词典匹配（否定短语过滤，歧义归并）
    → 客观指标确认器（信号处理门限，需 clean 参考）：
        steady_noise: 真实SNR < 28dB
        clipping:     平顶密度 > 0.05%（clean基线 0.0005%，注入后 0.2%~25% 严格单调）
        muffled:      3.4kHz+能量比 < 0.5
        dropout:      有声静音缺口密度 > 1%
```

### P4 结果（v1.4）

| 轴 | 纯 LLM 检出 | 两段式（×指标确认） | 说明 |
|---|---|---|---|
| steady_noise | 8/8 | 6/8 | 被拒的 2 条是 35dB（确实听不见）——**拒绝是对的** |
| clipping | 5/8 | 5/8 | LLM 漏检为主（说"压缩失真"未说"削波"，词典已归并仍漏） |
| dropout | 3/8 | 2/8 | 弱项：短缺口听感不明显时 LLM 不报 |
| lowpass(闷) | 2/8 | 2/8 | 仅强档检出 |
| **合计** | **18/32** | **15/32**（其中 2 拒为合理拒绝） | |

### clean 虚警

- clean_s1：LLM 正确说"无质量问题" → 两段式干净 ✓
- clean_s0：LLM 报 4 类缺陷（把参考音频固有轻微特征放大成"严重"）→ 指标确认压掉 clipping/muffled，**但 codec_artifact/metallic 无确认器仍漏过**

### P2 定位探针结论

Ming3 无法定位 burst 位置（300ms burst 全部漏检或错位）。**定位必须由信号处理承担**（能量异常检测），LLM 时间标注不可信（写入解析器注释）。

### 对比总结

| 方案 | P4 表现 | 结论 |
|---|---|---|
| 结构化直出（5 配置） | 0/32（全坍缩） | 证伪 |
| **两段式 v1.4** | **15/32 + 虚警压制** | **可用形态，进入 M1 迭代** |

关键认知：**LLM 的类型词典是活的（听审用语多样）、指标确认器是准的（物理量严格单调）、定位必须归信号处理**。M1 的迭代方向是词典扩充 + 无参考确认器（DNSMOS 替代 SNR）+ 能量异常定位器。

### 产出物

- `scripts/audit_two_stage.py`——两段式管线（audit 单条 / eval-p4 全量）
- `data/probe/audit/ming3_diag/`——44 条听审原始输出（P4 34 + P2 10）

---

## 追加：听审模型横评（2026-11-19 深夜，用户要求测试 MING3大版本/LFM3/LFM2.5/transformers原生栈）

10 条 P4 关键样本（4 轴 × L3/L4 + 2 clean），工具 `scripts/audit_bakeoff.py`，缓存 `data/probe/audit/{mode}__*.json`。

| 模型 | 栈 | 检出 | 虚警 | 时间标注 | 判定 |
|---|---|---|---|---|---|
| **Ming3-Audio-Tiny（现役）** | audio.cpp | **5/8** | 2/2（被指标确认器压掉） | 8/10 | **胜出，保留** |
| Ming3-Flash（大版本） | — | 未测 | — | — | 总权重 256GB，不可行 |
| LFM3-Audio-2B Q8 | llama.cpp | 0/8 | 0 | 0 | ❌ 全说"无质量问题"（SNR 8dB 重度噪声也听不出） |
| LFM2.5-Audio-1.5B Q8 | llama.cpp | 0/8 | 0 | 0 | ❌ 输出乱码退化（"details troubles Bew Bew"循环），栈兼容问题 |
| Qwen2.5-Omni-3B bf16 | vLLM 官方栈 | 0/8 | 0 | 0 | ❌ 转写正常但质量感知缺失（SNR 8dB 说"音质清晰"） |
| Qwen2.5-Omni-7B bf16 | vLLM 官方栈 | 0/8 | 0 | 0 | ❌ 同上——内容理解正常，质量感知弱 |
| Qwen3-Omni-30B-A3B Q4 | llama.cpp b12531 | 0/8 | 0 | 0 | ❌ 纯文本都输出多语言乱码，栈未支持该模型 |

### 关键发现

1. **Ming3-Tiny 是唯一有质量感知的候选**。LFM 与 Qwen 全军在重度劣化（SNR 8dB、25% 削波）上一律回答"无质量问题"——与调研结论一致（LALM 对低层劣化感知弱于专用指标）。
2. **Qwen 的内容理解和质量感知是分离的**：同一条 8dB 噪声音频，让它转写能一字不差，问音质就说"清晰"。这排除了"音频没编码成功"的可能——是真听不出。
3. **llama.cpp 栈对新模型（LFM2.5/Qwen3-Omni）支持不成熟**：两个模型乱码退化、一个纯文本都乱码。Qwen2.5-Omni 系在 llama.cpp 下正常但 vLLM 官方栈也不行，栈不是问题。
4. **结论：维持 ming3_diag 不变**。Ming3-Flash 因体量不可行，其余候选全部出局。若未来要升级听审模型，方向是更大的 Ming 系或专用 SFT（M2 议题），而非换 Qwen/LFM。

### 环境坑追加

- hf-mirror 429 限流：大下载后配额耗尽，切 ModelScope 源（`modelscope.cn/models/Qwen/.../resolve/master/...`）满速
- aria2 循环脚本里 `[ -s file ]` 判断会跳过带 `.aria2` 控制文件的未完成文件——续传需显式 `aria2c -c`
