# 诊断侧技术路线：构建方法详解

> 环境部署另行处理，本文只讲方法本身。四条主线：① 受约束输出协议 ② 探针验证方法学 ③ 合成数据构造 ④ 从零样本到微调的能力升级路径。
> 前置：`audio_llm_diagnosis_design.md`（架构）、`audio_llm_diagnosis_plan.md`（排期）。

---

## 主线一：受约束输出协议（所有工作的地基）

诊断模块的核心不是模型，是**协议**——模型可以被替换（Ming3/AF3/Qwen 系），协议不变。分三层：

### 1.1 第一层：输出 Schema v1

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "type": "object",
  "required": ["quality_tier", "dimensions", "confidence"],
  "properties": {
    "quality_tier": {
      "type": "string", "enum": ["A", "B", "C", "D", "E"],
      "description": "A优秀 B良好 C可用 D较差 E不可用"
    },
    "dimensions": {
      "type": "array",
      "minItems": 5, "maxItems": 5,
      "items": {
        "type": "object",
        "required": ["name", "tier", "evidence"],
        "properties": {
          "name": {"type": "string", "enum": ["noise", "distortion", "continuity", "naturalness", "loudness"]},
          "tier": {"type": "string", "enum": ["A","B","C","D","E"]},
          "evidence": {
            "type": "array", "maxItems": 3,
            "items": {
              "type": "object",
              "required": ["type", "desc"],
              "properties": {
                "type": {"type": "string", "enum": [
                  "steady_noise", "transient_noise", "clipping", "codec_artifact",
                  "dropout", "interruption", "low_level", "excessive_level",
                  "muffled", "metallic", "echo", "other"
                ]},
                "span": {
                  "type": ["array", "null"], "minItems": 2, "maxItems": 2,
                  "items": {"type": "number", "minimum": 0},
                  "description": "段内相对时间 [start, end]，秒；全程性问题为 null"
                },
                "desc": {"type": "string", "maxLength": 60}
              }
            }
          }
        }
      }
    },
    "vs_reference": {
      "type": ["object", "null"],
      "required": ["verdict", "key_diff"],
      "properties": {
        "verdict": {"type": "string", "enum": ["worse", "similar", "better"]},
        "key_diff": {"type": "string", "maxLength": 120}
      }
    },
    "confidence": {"type": "string", "enum": ["high", "medium", "low"]}
  }
}
```

**设计逻辑逐条说明**（为什么这么定，改的时候不要破坏什么）：

| 设计 | 目的 | 破坏它会怎样 |
|---|---|---|
| 五档 enum 而非连续分 | 分类任务比回归抗坍缩；档位有业务语义（A-E 直接映射报告用语） | 改成 1-5 浮点会重新引入中间分坍缩（d1-Omni 教训） |
| `evidence.type` 封闭枚举（12 类） | 缺陷类型可聚合统计（"全任务 12/48 条削波"），且枚举选择可做似然打分 | 放开成自由文本则失去聚合能力，PDF 报告的 TOP-N 表没了 |
| 非 A 档必须带 evidence（校验层强制） | 打分变举证：没有可指认的缺陷就不能说差 | 去掉后模型可以无依据压档，幻觉率上升 |
| `span` 允许 null | 区分"全程性底噪"和"3.2s 瞬态爆音"两类问题，强行要求 span 会逼模型编时间 | — |
| `desc` 限 60 字 | 防自由发挥跑题，保持报告可读 | — |
| `confidence` 自评 | 无效重试后仍可疑的输出打 low，前端/PDF 弱化 | — |
| 维度固定 5 个 `minItems=maxItems=5` | 强制全维度覆盖，防止模型只答它"有把握"的维度造成选择偏差 | — |

维度裁剪说明：QualiSpeech 是 11 维，我们砍到 5。砍掉的映射关系——`speed` 并入 `naturalness` 判断（语速异常属于不自然）、`listening_effort` 由 `quality_tier` 隐含（E 档必然高费力）、嗓音感受类描述（feeling_of_voice）不进结构化字段、`distortion/continuity/noise/loudness/overall` 保留。砍维度的理由是聚合统计需要，PDF 表格列数有限；QualiSpeech 数据做 SFT 时按此映射表转换。

### 1.2 第二层：Prompt 协议（版本化，`prompt_ver` 进落盘键）

系统 Prompt 模板（中文，Ming3 类模型可用；英文模型如 AF3 用对照译文——**两版语义必须逐句对齐，由同一份模板生成**，避免 P3 探针的"问法差异"污染）：

```
你是音频质量听审员。听这段音频，按协议输出 JSON。

维度定义（每维打 A-E 档，A 最好）：
1. noise：背景噪声与非语音干扰。A 无可闻噪声 … E 噪声完全掩盖语音
2. distortion：失真与破坏性改变（爆音、毛刺、金属声、闷）。
3. continuity：断续（卡顿、丢音、非自然停顿）。
4. naturalness：整体自然度（语速、韵律、机器感）。
5. loudness：响度是否适中（过低听不清 / 过高刺耳）。

规则：
- quality_tier 是总体判断，不必等于任何单维。
- 打 C/D/E 档的维度必须给出至少一条 evidence：缺陷类型（12 选 1）、
  发生时间 span（段内秒数，全程性问题 span=null）、一句话描述。
- 打 A/B 档的维度 evidence 留空数组。禁止编造不存在的缺陷。
- span 必须落在 [0, 本段时长] 内。
- 只输出 JSON，不要输出其他文字。
{REFERENCE_BLOCK}
```

`REFERENCE_BLOCK`（仅带参考模式注入，利用参考匹配管线已有的对齐结果）：

```
参考信息（已对齐）：
- 参考片段与本段的时间对应：本段 0-30s 对应参考源 12.5-42.5s
- 客观对比指标：SI-SDR=-8.2dB, PESQ=1.9, 高频能量比参考低 6dB
vs_reference 字段必填：verdict（较参考 worse/similar/better）与 key_diff。
```

**关键决策：客观指标注入 prompt**。这是 SpeechCritic（2609.34582）的核心发现——前沿模型直接听判不可靠，但把"与人类判断一致的声学测量"作为非约束提示传入能显著提升一致性（维度级 +6.3 点）。我们比它更有利：客观指标管线现成，注入的 SI-SDR/PESQ/能量差本身就是质量信息，等于让 LLM 做"指标解释器+听感补充"，而不是裸听判。这也决定了诊断模块定位：**它站在 9 项客观指标之上做解释层，不是替代它们**。

### 1.3 第三层：输出校验与修复逻辑（不依赖 guided decoding 的兜底）

audio.cpp 的自由文本生成没有 schema 约束（环境定了以后如果走 vLLM 可换 guided_json，这层逻辑保留作为校验层不删除）：

```
解析流程：
1. 文本 → 剥离可能的 markdown 代码块围栏 → json.loads
   失败 → 提取首个 {...} 平衡块重试 → 仍失败 → 重试请求（最多1次）
2. jsonschema 校验
   失败 → 重试请求（最多1次）→ 仍失败 → 丢弃，记 parse_error
3. 语义校验（自研规则）：
   a. tier∈{C,D,E} 但 evidence 为空 → 无效 → 重试
   b. 全部 5 维 + 总档完全相同 → 疑似坍缩 → 重试一次，
      仍相同 → 接受但强制 confidence=low 并计入坍缩率监控
   c. span 越界 → 程序 clamp 到 [0, duration]，不重试（低成本修复）
   d. span[0] ≥ span[1] → 交换；span 长度 < 0.05s → 视为瞬时事件，
      扩展为 [t-0.1, t+0.1]
   e. desc 为空或纯标点 → evidence 条目丢弃；丢弃后违反规则 a → 重试
4. 温度策略：首次 temperature=0.1；重试降温到 0；再失败不再重试
```

**自愈优先于重试**：c/d 这类机械错误程序修复比重试省一次推理；只有语义性错误（a/b）才值得花推理重试。重试上限 1 次是成本约束——诊断是预计算任务，慢一点可以，但不能无限烧卡。

### 1.4 跨样本聚合逻辑（报告价值的来源）

单条诊断是"听审意见"，聚合才是规模效应：

```
任务级聚合（PDF"AI 听诊摘要"章的数据源）：
- 缺陷类型直方图：12 类 evidence.type 在全部段落上的频次 → TOP-N 表
- 时间热点：所有 span 在任务时间轴上的核密度 → "3-4s 区间集中出现削波"
- 维度-档位矩阵：5 维 × 5 档的样本计数热力图
- 与客观指标交叉：evidence 有无 vs PESQ/UTMOS 分箱 → 一致性检验
  （例：模型报"严重失真"的段落，PESQ 是否确实显著更低；
   不一致的段落列出来供人工复核——这本身就是质检诊断模块的工具）
```

交叉验证这条要特别强调：**诊断输出与客观指标的交叉表是免费的自我质检**。两者独立来源，一致则互证，不一致则标记人工复核。不需要额外标注就能持续监控诊断模块是否"在听"。

---

## 主线二：探针方法学（决定 go/no-go 的实验设计）

四个探针，每个都是"构造对照输入 → 对比输出差异"的模板。全部只需要推理，零训练。

### P1 静音/错配探针（测"有没有在听"）

```
协议：
  条件组：50 条真实样本 → 正常推理 → tier 分布 D_real
  对照组：同 50 条 prompt，音频替换为：
    a. 等长静音
    b. 等长白噪声
    c. 从任务库随机抽的另一条音频（错配）
  → tier 分布 D_silent / D_noise / D_mismatch
判据：
  1. D_silent 不应给出低档+具体 evidence（静音没有可指认缺陷；
     若模型对静音输出"3.2s 削波"→ 纯编造，直接否决）
  2. d(D_real, D_mismatch) 应显著大于 0（同 prompt 不同音频必须给出不同答案）
  3. 静音的合理反应是 quality_tier=E + loudness/continuity 维度低档
     + noise 维不确定；出现"详细诊断"即幻觉证据
量化：分布距离用 Jensen-Shannon 散度；幻觉率 = 静音条件下
  含具体 span evidence 的样本比例，要求 < 10%
```

### P2 时间定位探针（测"听到的是不是那个位置"）

```
协议：
  取 10 条干净语音（人工确认无缺陷），各注入同一种缺陷
  （如 0.3s 粉噪 burst），注入位置在 4 个预设时间点轮换
  （25%/50%/75% 处 × 随机偏移）→ 40 个探针样本
  → 提取 evidence span，与真值位置比对
判据：IoU > 0.5 的比例 ≥ 60%（即 span 与真值区间有实质重叠）
量化：定位误差分布（中位数 + P90），按注入位置分桶看
  是否存在系统性偏移（如模型总把事件报在段中间 → 位置先验幻觉）
```

### P3 问法稳健性探针（测"结论可不可复现"）

```
协议：
  同 50 条样本 × 3 种问法：
    V1 标准模板（上文 1.2）
    V2 语序改写："先描述你听到的缺陷，再打档位"（反转输出顺序）
    V3 语义等价改写：维度定义措辞变化、档位描述词变化（优秀→优质）
  → 三组 tier 的一致率（两两 + 三方）
判据：三方一致率 ≥ 80%；某维度一致率 < 70% → 该维度不可信，
  从 v1 schema 中降级（evidence 保留但 tier 不进报告）
注意：V2 反转输出顺序是故意设计的——先描述后打分会让 evidence
  不受档位锚定，若 V2 的 evidence 质量明显更好，正式协议改为 V2
```

### P4 缺陷分级探针（测"档位有没有判别力"）

```
协议：
  干净样本 × 注入强度梯度（这是对 d1-Omni 坍缩结论的直接复测）：
    削波：0% / 1% / 3% / 10% 削波样本比例
    丢包：0% / 5% / 20% / 50%（复用丢包实验注入工具）
    底噪：SNR ∞ / 30 / 20 / 10 dB
    编码：无 / Opus 32k / Opus 8k / AMR 4.75k
  每格 5 条 → 80 样本 → tier 是否随强度单调降
判据：
  1. 每条劣化轴的 tier 秩相关（Spearman）≥ 0.8
  2. 相邻强度档至少差 1 档的区分率 ≥ 70%
  3. 全 80 样本 tier 全同 → 坍缩复发，否决该模型
这是四探针里最重要的一条：d1-Omni 死在这里，任何候选模型
  必须先过 P4 再谈其他
```

**执行顺序**：P4 → P1 → P2 → P3。P4 一票否决（判别力是底线），P1 二票否决（没在听一切白搭），P2/P3 不过可以降级 schema 继续走（定位降为段落级、可疑维度剔除），不是止损点。

---

## 主线三：合成数据构造（零标注成本的监督信号）

### 3.1 注入器矩阵（同时服务 P2/P4 探针和 M2 训练数据）

| 注入器 | 参数空间 | 对应 schema 缺陷类型 | 真值 evidence 生成 |
|---|---|---|---|
| 削波 | 幅度阈值 0.95/0.8/0.6；连续时长 | clipping | span=削波区间，desc 程序模板 |
| 丢包 burst | 丢包率 × burst 长度；位置 | dropout / interruption | span=burst 区间（工具已知位置） |
| 加性噪声 | 粉噪/白噪/空调频谱；SNR 梯度 | steady_noise / transient_noise | steady → span=null；transient → span |
| 编码劣化 | Opus/AMR/EVS 码率梯度 | codec_artifact / metallic / muffled | span=null，desc 含码率信息 |
| 混响 | RT60 梯度 | echo | span=null |
| 频带衰减 | 低通截止频率梯度 | muffled | span=null |
| 电平 | 增益 -20/-10/+6dB | low_level / excessive_level | span=null |

每个注入器都是纯 DSP（numpy/torchaudio 几十行），真值 evidence 由注入参数直接写出——**这就是"免费监督"**：2603.10175 要用 GRPO 才能补的时间定位能力，我们的合成数据里 span 真值是精确已知的。

### 3.2 干净基底库

注入需要干净源。两个来源：
- 平台参考库已注册音频（人声素材，`get_registered_ref_only` 管线可枚举）——贴近业务分布；
- 公开语音集补充量（NISQA/GigaSpeech 类，与 QualiSpeech 同源基底）。

要求：人工抽听确认无固有缺陷，否则真值被污染（注入"削波"的样本本身有底噪，noise 维真值就错了）。抽听 30 条即可，不追求全量。

### 3.3 合成数据的配比与风险

合成数据训练的已知风险是**分布偏移**：模型学会"粉噪 burst = C 档"，但真实缺陷的声学形态更多样。对策：
- 合成数据只做能力注入（尤其定位），不做知识注入——配比上合成 ≤ 40%；
- 真实分布来自 QualiSpeech（真实 TTS 劣化 + 真实标注）和平台主观回译；
- 评测集**必须**只含真实样本（历史任务 + QualiSpeech test），合成样本进训练不进评测——否则评测结果是自欺。

---

## 主线四：能力升级路径（每级都有明确验收）

```
Level 0  零样本（基线）
  方法：1.2 模板 + 1.3 校验，直接推理
  验收：P4 单调性 + P1 非幻觉 即达标
  产物：M1 冷启动版

Level 1  零样本 + 客观指标提示增强
  方法：REFERENCE_BLOCK 常态化注入（不带参考也可注入 UTMOS/DNSMOS）
  验收：维度 PCC 相对 L0 提升可测（SpeechCritic 预期 +5 点量级）
  产物：解释能力增强版；这一级可能就是最终版（见下行分支）

Level 2  SFT
  方法：QualiSpeech(60%) + 合成(30%) + 主观回译(10%)
       两阶段：全量预热 → 中文子集适配
  验收：在纯真实评测集上 相对 L1 的 PCC/kappa/IoU 三指标
       至少两项显著提升，否则不切换（L1 继续线上）
  训练框架待环境定夺（audio.cpp 生态内 AF3+NeMo vs vLLM 生态
       ms-swift+Qwen 系，见双轨决策记录）

Level 3  GRPO 后训练（默认不做）
  触发条件：L2 后定位 IoU 仍 < 0.5 且业务上定位能力必要
  方法：2603.10175 配方，reward = 维度PCC + IoU + schema合法率
```

**升级的克制原则**：每级验收不过就停在上一级。这个项目最大的风险不是做不出来，是过度打磨——L1 就能产出"指标解释+听感补充"的报告章节，业务价值已经成立；L2/L3 是锦上添花，不是必要条件。

---

## 技术路线总览（一页图）

```
                    ┌─────────────────────────────────┐
                    │ 协议层（自研核心，~600行）          │
                    │  Schema v1 + Prompt模板 + 校验修复  │
                    │  + 跨样本聚合                      │
                    └───────────────┬─────────────────┘
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
    ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
    │ 探针方法学(~800行) │  │ 合成数据(~600行)  │  │ 升级路径          │
    │ P4→P1→P2→P3      │  │ 7注入器+真值生成   │  │ L0→L1→L2→(L3)    │
    │ 一/二票否决制      │  │ 干净基底+配比控制  │  │ 每级验收+可停     │
    └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
             │  探针即选型           │  训练即探针复用       │
             └──────────┬──────────┴─────────────────────┘
                        ▼
              模型可替换（Ming3/AF3/Qwen 系）
              协议/探针/数据全部模型无关 ← 这是本路线最重要的性质
```

探针、注入器、数据、协议全部模型无关——环境部署无论最后落在 audio.cpp 还是 vLLM，这套东西原样可用；模型迭代或替换时，重跑一遍探针（半天）即完成重新验证。
