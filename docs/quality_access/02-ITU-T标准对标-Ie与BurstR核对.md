# ITU-T G.107 / G.113 标准核对（原文核对版）

> 依据：`uploads/T-REC-G.107-201506-I!!PDF-E.pdf`（06/2015）、`uploads/T-REC-G.113-202409-I!!PDF-E.pdf`（09/2024）
> 所有公式、数值、条款号均逐条对过原文，下方引用均标注原始位置。

---

## 一、先把结论摆前面

1. **公式我上轮给的没错**，`BurstR` 的定义、"突发越大损伤越小"的方向，都对。原文核对无误。
2. **但有一个我上轮说错的关键点**：我说 G.113 的突发参数是在"**几十~几百 ms 的大段丢失、1–15% 丢包率**"下标定的。**不对**。标准原文（G.107 Table 3 Note 6）写的是 **`BurstR > 2` 只在 `Ppl < 2%` 时才有效**，G.113 的 Table I.5 也明确限定 **`Ppl ≤ 2%`**。**标准恰恰就是为低丢包率场景准备的**——这正是我们的场景。我上轮那个"高丢包 vs 低丢包、标准与我们方向相反"的解释**不成立**，必须撤回。
3. **真正的矛盾在别处，而且更值得说**：标准在**同一段文字里**自相矛盾地给了两套处理方式，且**明说自己的突发模型不可靠**。这才是该写进回复的东西。
4. **一个对我们极其有利的发现**：G.113 **全带（fullband）** 部分（Appendix V）专门给了 `Bpl,fb` 和 **`Brf,fb`（fullband burstiness robustness factor）**，且明确面向"**高保真音频/更宽带宽**"。我们的 48k 音乐场景**落在标准已经开的口子里**，不是标准之外。

---

## 二、E-model 主干（G.107 原文核对）

### 2.1 传输等级 R —— 公式 7-1

> G.107 §7.1，原文：
> `R = Ro − Is − Id − Ie-eff + A`　(7-1)

原文对各项的定义（逐句对照）：

- `Ro`："represents in principle the basic signal-to-noise ratio, including noise sources such as circuit noise and room noise"
- `Is`："a combination of all impairments which occur more or less **simultaneously** with the voice signal"（**同时性**损伤，与时间无关）
- `Id`："represents the impairments caused by **delay**"（**延迟独立成项**）
- `Ie-eff`："represents impairments caused by low bit-rate codecs. **It also includes impairment due to randomly distributed packet losses**"
- `A`："allows for compensation of impairment factors when the user benefits from other types of access to the user"

**这一条直接回答周承浩"延迟和丢包怎么一起建模"**：标准答案就是**不合成一个数——`Id` 和 `Ie-eff` 各自成项，最后在 R 上相加**。这正是张琪"每个组件分别评估"的标准依据。

### 2.2 参数范围与默认值 —— Table 3（G.107 §7.7）

原文 Table 3 摘录（**这是引用时最容易被问的**）：

| 参数 | 缩写 | 单位 | 默认 | 允许范围 | NOTE |
|---|---|---|---|---|---|
| Equipment impairment factor | `Ie` | – | 0 | **0 … 40** | Note 5 |
| Packet-loss robustness factor | `Bpl` | – | 4.3 | **4.3 … 40** | Notes 3, 5 |
| Random packet-loss probability | `Ppl` | **%** | 0 | **0 … 20** | Notes 3, 5 |
| Burst ratio | `BurstR` | – | 1 | **1 … 8** | Notes 3, 6 |
| Absolute delay in echo-free connections | `Ta` | ms | 0 | **0 … 500** | |
| Mean one-way delay of the echo path | `T` | ms | 0 | 0 … 500 | |
| Round-trip delay in a 4-wire loop | `Tr` | ms | 0 | 0 … 1000 | |
| Minimum perceivable delay | `mT` | ms | 100 | **20 … 150** | Note 7 |
| Delay sensitivity | `sT` | – | 1 | 0.4 … 1 | Note 7 |
| Advantage factor | `A` | – | 0 | **0 … 20** | |

全默认值时 **R = 93.2**（§7.7 原文：*"If all parameters are set to the default values, the calculation results in a very high quality with a rating factor of R = 93.2"*）。

三条必须记住的 NOTE（**原文照抄，这几条决定我们能不能用**）：

- **NOTE 5**："If Ppl > 0%, then the **Bpl must match the codec, packet size and packet loss concealment (PLC)** assumed."
- **NOTE 6**："E-model predictions for values of **BurstR > 2 are only valid if the packet loss percentage is Ppl < 2%**."
- **NOTE 3**（对 `Bpl`、`Ppl`、`BurstR`、`Nfor`）：**"Currently under study."**

**NOTE 3 是重磅**：标准自己把 `Bpl`、`Ppl`、`BurstR` 三个参数标为**"目前仍在研究中"**。也就是说我们要引用的这套丢包模型，**标准本身没有背书它是充分验证的**。这对我们是好消息——**我们自研 DQS 不是"偏离标准"，标准这块本来就是开放的**。

---

## 三、Ie-eff 公式（G.107 §7.5，原文核对）

> G.107 原文（公式 7-29）：

```
                    Ppl
Ie-eff = Ie + (95 − Ie) · ─────────────────────      (7-29)
                           Ppl
                          ────── + Bpl
                          BurstR
```

原文紧接着的定义（逐句）：

> "BurstR is the so-called burst ratio, which is defined as:
> `BurstR = Average length of observed bursts in an arrival sequence / Average length of bursts expected for the network under "random" loss`
> When packet loss is random (i.e., independent) **BurstR = 1**; and when packet loss is bursty (i.e., dependent) **BurstR > 1**."

**2 状态马尔可夫模型的闭式解**（公式 7-30，原文给了，这一条很实用）：

```
      1        Ppl/100        1 − Ppl/100
BurstR = ───────── = ─────────── = ─────────────      (7-30)
      p + q          p                q
```

> 其中 `p` 是"收到→丢失"的转移概率，`q` 是"丢失→收到"的转移概率。
> **这意味着 `BurstR` 不需要主观实验标定**——只要能从抓包统计出 `p`、`q`，`BurstR` 就是解析可算的。**这条对阶段 3 工具化直接有用。**

**我们自己的幂次形式** `Σ L^α / T` **与 `BurstR` 的关系**（值得写进回复的一句话）：

- 标准用的是 **`Ppl / BurstR`**，即把实际丢包率**除以**突发事件长度；
- 我们的 `PER_eff = Σ L^α / T` 是**乘**幂次。
- **压到 L=1 包时二者都退化成均匀丢包率**——所以**两者不是对立的，是同一个量在不同尺度下的两种写法**。`BurstR ≈ 1 + L/IBG` 的近似在 L 很小（我们 2ms 包）时精度下降，这时幂次形式更稳。**这个说法我已经在上轮提过，原文核对后站得住。**

原文还有一句重要的免责（§7.5）：

> "Specific impairment factor values for codec operation under random packet-loss have **formerly been treated using tabulated, packet-loss dependent Ie-values**. Now, the packet-loss robustness factor Bpl is defined as a codec-specific value."

即 **`Bpl` 是 2000 年后才引入的现代写法，取代了早期的查表法**。引标准时引 7-29 是对的。

---

## 四、G.113 突发部分原文核对 —— 这里才是真正的矛盾

### 4.1 BurstR 的适用限制（G.113 Appendix I，原文）

> 原文：
> "Until further validation is provided, it is recommended that for bursty packet loss the BurstR approach of the E-model (equation 7-29 of [ITU-T G.107]) **should be employed only for codecs with an efficient codec-state based PLC (i.e., with a packet loss robustness factor Bpl ≥ 16)**.
> Two additional burst-loss cases with **`Bpl < 16`** can currently be handled by using the provisional planning values of Table I.5, when loss ratios are low, i.e., for packet loss percentages **`Ppl ≤ 2%`**. The provided Bpl values are to be used with the packet loss model as specified in [ITU-T G.107], **artificially setting BurstR = 1** in equation 7-29 of [ITU-T G.107] as in case of random packet loss."

**这段话要读三遍，因为它是本主题最重要的一段**：

1. **`BurstR` 修正只允许用在 `Bpl ≥ 16` 的编码器上**（即带**高效的、基于编码器状态的 PLC**——丢包时用编码器内部状态外推重建，而不是简单补0或重复）。**我们测的"补0 / 直接丢弃"两档 PLC 属于 `Bpl < 16` 那一类，恰恰不在标准推荐使用 BurstR 的范围内。**
2. 对 `Bpl < 16`，标准的处理方式是 **Table I.5**：给定一组"人为设定"的 `BurstR = 4`、`Ie`、`Bpl` 值，**但要求把公式里的 `BurstR` 强制设回 1**（NOTE 原文：*"Set BurstR = 1 in equation 7-29"*）。
   → **即：标准一边给了 BurstR 这个参数，一边又要求在低 Bpl 场景里把它当 1 用。** 标准实际上是在说：**突发效应在这类编码器上，标准也无法用 BurstR 表达，只能整条曲线重标一组参数。**
3. 原文自己对这组参数的评价（紧接 Table I.5 之后）：
   > "It has to be noted that the above Ie and Bpl values have been **derived for a very specific sample of burst packet loss, and may not reflect the impairment due to burst packet loss in general**."
   → **标准明确声明：这组突发参数只对某一种很特定的丢失样本成立，不能代表一般的突发损伤。**

### 4.2 Table I.5 / I.6 原文数值

> **Table I.5** – Provisional planning values for codecs under **burst packet loss** (to be applied for **`Ppl ≤ 2%`** with the random packet loss model)

| Codec | Packet size | PLC type | BurstR | Ie | Bpl |
|---|---|---|---|---|---|
| G.729 Annex E | 20 ms | Native | 4 (Note) | 4 | 8.1 |
| G.711 | 20 ms | **Repeat 1/silence** | 4 (Note) | 0 | 4.8 |

> NOTE – **Set BurstR = 1 in equation 7-29 of [ITU-T G.107].**

> **Table I.6** – Examples for burst packet loss (**all packets lost in one burst**)

| Codec | n (lost packets) | Packet size | PLC type | Ppl | BurstR | Ie-eff |
|---|---|---|---|---|---|---|
| G.729 Annex E | 6 | 20 ms | Native | 1.5 | 5.91 | 9 |
| G.729 Annex E | 8 | 20 ms | Native | 2 | 7.84 | 11 |
| G.711 | 6 | 20 ms | Repeat 1/silence | 1.5 | 5.91 | 7 |
| G.711 | 8 | 20 ms | Repeat 1/silence | 2 | 7.84 | 10 |

> NOTE – To be used **directly** in equation 7-1 of [ITU-T G.107].

**注意 Table I.6 里 `BurstR` 的取值范围：5.91 ~ 7.84**，而 G.107 Table 3 允许范围是 **1…8**、NOTE 6 限制 **BurstR > 2 需 Ppl < 2%**。**这组数据全部落在 `Ppl = 1.5% / 2%` 的边界上**——标准自己的示例数据就贴着适用范围的上边沿。

### 4.3 基础 Ie / Bpl 表（G.113 Table I.4 原文）

| Codec | Packet size | PLC type | Ie | Bpl |
|---|---|---|---|---|
| G.723.1 with Annex A (VAD) | 30 ms | Native | **15** | **16.1** |
| G.729 Annex A with Annex B (VAD) | 20 ms (2 frames) | Native | **11** | **19.0** |
| GSM-EFR | 20 ms | Native | **5** | **10.0** |
| G.711 | 10 ms | **None** | **0** | **4.3** |
| G.711 | 10 ms | Appendix I of G.711 | **0** | **25.1** |

**这张表信息量极大**：

- **`Ie` 只由编码器决定，与丢包无关**——G.711 无论有无 PLC，`Ie` 都是 **0**（G.711 本身无压缩损失）；
- **`Bpl` 才是 PLC 的函数**——同样 G.711 + 10ms 包：**无 PLC 时 `Bpl = 4.3`，用 G.711 Appendix I 的 PLC 时 `Bpl = 25.1`**，**差 5.8 倍**。`Bpl = 4.3` 就是 G.107 Table 3 里的**默认值**。
- **`Bpl ≥ 16` 的门槛**（能否用 BurstR 修正的分界）：G.723.1 和 G.729 是 **Native（基于编码器状态）PLC** → 16.1 / 19.0，**过线**；GSM-EFR 10.0、G.711 无 PLC 4.3、G.711 带 PLC 25.1 → **只有带专门 PLC 的 G.711 过线**。

**对照我们的场景**（48k 音乐 + 无线音频，"补0 / 直接丢弃"）：

- **补0 / 直接丢弃 ≈ G.711 "Repeat 1/silence"** 这一档 → `Bpl` 约 **4.8** → **远低于 16 的门槛**；
- **即：我们落在标准明确说"BurstR 方法不适用"的那一格里。** 标准对这一格给出的替代方案（Table I.5）**又被标准自己声明"只对特定样本成立、可能不反映一般突发损伤"**。
- **结论：我们自研突发量化，不是绕过标准，而是标准在这块留了空白。这句话可以正面写进回复。**

### 4.4 另一个必须提的坑（G.113 原文）

> "The method to take account of packet loss is **derived from conditions with random packet loss**. This is the case where the probability of loss of a packet is **independent** of the probability of loss of any other packet."

且原文紧接着列了三条用户须知，逐条都指向"现实网络不满足这个假设"：

> • the assumption of **packet loss independence is unsatisfactory for many real networks**, for example, VoIP and mobile networks;
> • **jitter buffer implementations vary considerably**, both between manufacturers and even between software revisions for a given device;
> • **proprietary codec implementations may have different robustness to packet loss** from the values tabulated in the main body of this Recommendation.

**注意第二条和第三条——这两条几乎是为我们写的**：缓冲实现因厂商/固件版本而异、私有编解码器的抗丢包能力和表里给的不一样。**这正是我们第一份文档里"α 和 N0 必须按产品形态实测标定、不能跨形态套用"那句话的标准背书。**

还有一条**通用性警告**（G.113 正文）：

> "In general, users should be aware that… **the assumption of packet loss independence is unsatisfactory for many real networks**"

以及 **de-jitter buffer 的关键提醒**（对周承浩问延迟特别相关）：

> "In systems with a jitter buffer (such as most VoIP applications), the applicable packet loss is measured **at the output of the jitter buffer**. [b-ITU-T G.1020] proposes a de-jitter buffer emulation that may be used to estimate the packet discard to be expected at the output of a de-jitter buffer in case of network jitter."

**这一条必须接住**：标准明确说**丢包率要在 jitter buffer 的输出端度量，不是在空口**。这意味着**缓冲深度直接改变 `Ppl`**——**这就是我第一份文档里说的"缓冲深度是丢包的函数、延迟不是独立变量"的标准版说法**。而且标准给了现成工具：**G.1020 的 de-jitter buffer 仿真模型**。**这条建议直接写进实验矩阵——用 G.1020 把空口抓包折算成缓冲输出端的 `Ppl`。**

---

## 五、三个 Appendices 各自是什么（G.113 结构，原文核对）

我上轮笼统说"G.113 是给模型喂参数的损伤字典"，**不准确**。G.113（09/2024）的实际结构是四块：

| Appendix | 内容 | 与我们相关性 |
|---|---|---|
| **I** | 窄带：`Ie`、`Bpl` 规划值 + **突发（BurstR）** | 高——公式与限制都在这里 |
| **II** | **优势因子 `A` 的考量** | **高——"场景分档"的标准依据** |
| **III** | 除 qdu 和 `Ie` 外的其他传输损伤参数 | 中——§III.6 有 "Effect of burst errors" |
| **IV** | 宽带（wideband）：`Ie,wb`、`Bpl,wb` | **高** |
| **V** | **全带（fullband）：`Ie,fb`、`Bpl,fb`、`Brf,fb`** | **最高——48k 音乐落在这里** |

### 5.1 Appendix III.6 "Effect of burst errors" —— 标准对突发问题的定调

> 原文：
> "Burst errors in a digital channel will affect voiceband services to varying degrees **based on the length of the burst and the coding system used**. At the present time, **the only meaningful guidance for speech transmission quality in the presence of burst errors can be derived from subjective evaluations**."

**这句非常重要**：标准对"突发误差"的直接表态是——**目前唯一有意义的指导来自主观评测**。这等于**把突发量化问题正式交回给主观实验**，也是我们的实验设计（AudioMOS 异常检测 + d′）的**标准层面依据**。

### 5.2 Appendix V 全带（fullband）—— 我们的场景的落点

> 原文（Table V.3 标题）：
> "Table V.3 – Provisional planning values for the **fullband packet loss robustness factor, `Bpl,fb`, and fullband burstiness robustness factor, `Brf,fb`**, for fullband codecs…"

**关键发现**：全带部分**不叫 `BurstR`，而叫 `Brf,fb`（fullband burstiness robustness factor）**——即**标准在宽带/全带场景下用了专门命名的突发鲁棒性因子**，而不是直接沿用窄带的 `BurstR`。**这从标准自己的结构上证明了：窄带的 `BurstR` 语义不能直接外推到全带/音乐场景。** 我们要么用 `Brf,fb` 的框架，要么自研——**两条路都比硬套 `BurstR` 说得通**。

### 5.3 Appendix II 优势因子 A —— "场景分档"的官方出处

> G.107 Table 2 – Provisional examples for the advantage factor A

| Communication system example | Maximum value of A |
|---|---|
| Conventional (wirebound) | **0** |
| Mobility by cellular networks **in a building** | **5** |
| Mobility in a geographical area or moving in a vehicle | **10** |
| Access to hard-to-reach locations, e.g., via multi-hop satellite connections | **20** |

> 原文：*"It should be noted that the values in Table 2 are **only provisional**. The use of factor A and its selected value in a specific application is **the planner's decision**. However, the values in Table 2 should be considered as **absolute upper limits for A**."*

**这对我们第一份文档里的"安静耳机 / 户外外放两档"极其有用**：

- 我们的"户外 + 外放"场景 ≈ "mobility in a geographical area" → **A 上限 10**；
- "室内固定" ≈ "mobility in a building" → **A 上限 5**；
- **但必须注意**：原文明确 **A 的上限是 0/5/10/20 这几个固定档，且是"上限"不是"推荐值"**，而且 G.107 Annex A.1 专门把 A 列为**"使用需谨慎"的条件之一**：
  > "**The advantage factor A** — Up to now it has **not been clarified under which conditions** the given values for the advantage factor should be applied. It is expected that these values may depend for example on the user group, and that **the absolute values will change in the long term**."

**所以回复里引 A 要留余地**：可以引"标准用优势因子 A 表达场景差异"这个**结构**，但**不能说"标准规定户外就是 A=10"**——标准自己说这个值没搞清楚。

---

## 六、G.107 Annex A —— 标准自己承认的模型缺陷（对我们极有价值）

原文 A.1 "Examples of conditions where caution must be exercised when using the E-model"，**逐条摘录，这几条直接对应我们实验里要验证的东西**：

> **• The overall additivity property of the model**
> "The E-model assumes that different kinds of impairments are **additive** on the scale of the transmission rating factor R. **This feature has not been checked to a satisfactory extent.** More specifically, very few investigations are available regarding the **interaction of low bit-rate codecs with other kinds of impairments**… Additionally, the **order effects when tandeming several low bit-rate codecs remain uncertain**."

**这就是我第一份文档里说的"加性假设不成立"——原文核对，完全属实，而且是标准自己说的。** 对应我们场景：`Id`（延迟）与 `Ie-eff`（丢包）通过 jitter buffer **耦合**，加性只是近似。

> **• The overall level of equipment impairment factors**
> "Some experimental investigations suggest that the general tendency of the equipment impairment factors is **too pessimistic**, so that a **hidden security margin may be incorporated**."

**标准承认 `Ie` 倾向偏悲观（含隐藏的安全余量）。** 这对我们"0.5% 过严"的论断是**极好的旁证**。

> **• Predictions for different types of room noise and different frequency shapes…**
> "The E-model regards the effect of room noise **only by means of an A-weighted level**. The actual opinion on the speech communication quality may depend **even on the type and disturbance of the environmental noise**."

**标准承认环境噪声只按 A 计权总级处理，不考虑噪声"类型"**。这印证我们"安静耳机 vs 户外外放必须分档、且现场掩蔽效应显著"的判断。

---

## 七、修正后的对外表述（可直接替换上轮那段）

> **与 ITU-T 标准框架的对标**
>
> 国际标准（ITU-T G.107/G.113）给出了一套成熟框架：`R = Ro − Is − Id − Ie-eff + A`（式 7-1），**延迟走 `Id`、丢包走 `Ie-eff`，两者各自成项、在 R 上相加**——这正是"延迟与丢包分别评估、最后合成"的标准依据。丢包项用式 7-29：
>
> `Ie-eff = Ie + (95 − Ie) · Ppl / (Ppl/BurstR + Bpl)`
>
> 其中 `BurstR = 观测突发平均长度 / 随机丢失下的期望突发平均长度`，随机丢失时 `BurstR = 1`。对 2 状态马尔可夫丢失模型，标准给出闭式解 `BurstR = 1/(p+q)`（式 7-30）——**这意味着 `BurstR` 可由抓包统计的转移概率解析算出，不需要主观标定**。
>
> **但标准本身在这块的适用性有明确边界，我们无法直接套用**，理由全部来自标准原文：
>
> 1. **`BurstR` 修正仅适用于 `Bpl ≥ 16` 的编码器**（即带高效、基于编码器状态的 PLC）。我们评估的"补0 / 直接丢弃"两档对应 `Bpl ≈ 4.8`（G.113 Table I.5 中 G.711 + Repeat 1/silence），**低于该门槛**。
> 2. 对 `Bpl < 16`，标准给出的替代方案（Table I.5）要求**把 `BurstR` 强制设回 1**，并声明该组参数"**只针对某一种非常特定的突发丢失样本导出，可能不反映一般的突发损伤**"。
> 3. 标准对突发问题的直接定调是：*"目前唯一有意义的指导来自主观评测"*（G.113 §III.6）。
> 4. 标准将 `Bpl`、`Ppl`、`BurstR` 三个参数在 G.107 Table 3 中标注为 **"Currently under study（仍在研究中）"**。
> 5. 窄带用 `BurstR`，**全带另起 `Brf,fb`（fullband burstiness robustness factor）** ——**标准自己在结构上就区分了窄带与全带/音乐的突发语义**，我们的 48k 音乐场景不能直接沿用窄带 `BurstR`。
> 6. **加性假设本身未经充分验证**（G.107 Annex A.1 原文：*"This feature has not been checked to a satisfactory extent"*）；且 `Ie` 被标准自认**"倾向过于悲观，可能含隐藏安全余量"**。
>
> **因此我们的做法是：借用标准的骨架（加性损伤 + 延迟/丢包独立成项 + 用优势因子 `A` 表达场景差异），自研突发量化参数。**
>
> 两点可直接吸收的标准成果：
> - **`BurstR = 1/(p+q)`（式 7-30）** —— 我们的 `PER_eff` 与标准 `Ppl/BurstR` 不是对立的，**在 L=1 包时二者都退化为均匀丢包率**，是同一量的两种写法；
> - **G.113 明确要求丢包率在 jitter buffer 的"输出端"度量**（*"the applicable packet loss is measured at the output of the jitter buffer"*），并推荐用 **G.1020 的 de-jitter buffer 仿真**折算 —— 这**从标准层面确认了缓冲深度会改变有效 `Ppl`，即延迟与丢包通过缓冲耦合**，正是我们"延迟预算表"与"丢包事件表"必须在同一标定链路上的依据。
>
> **关于场景分档**：标准用优势因子 `A` 表达"用户愿意忍受多少"（G.107 Table 2：室内蜂窝 5 / 移动中 10 / 卫星 20），这为"安静耳机 / 户外外放分档"提供了标准结构。但需注意标准明确该表**仅为临时值、取值为规划者的决定、且为上限**（*"absolute upper limits for A"*），G.107 Annex A.1 亦将 `A` 列为**使用需谨慎**项（*"尚未明确这些值应在何种条件下应用"*）。

---

## 八、这轮核对改变了什么（给你自己看的）

| # | 我上轮的说法 | 原文实际 | 影响 |
|---|---|---|---|
| 1 | 公式 7-29、`BurstR` 定义 | **核对无误** | 可放心引用 |
| 2 | 标准突发参数标定在"1–15% 高丢包、几十~几百 ms 大段丢失" | **错**。标准限定 **`Ppl ≤ 2%` / `BurstR>2` 需 `Ppl<2%`**，**正是低丢包场景** | **"高低丢包方向相反"的整个解释框架作废，必须撤回** |
| 3 | 标准认为"突发越大损伤越小" | **部分成立，但有硬前提**：仅 `Bpl ≥ 16` 时可用 BurstR；低 Bpl 时标准要求 `BurstR := 1`，即**对该类编码器标准不认为突发可被补偿** | 矛盾消解：**我们不在标准的可适用范围里**，不是"结论相反" |
| 4 | 说 G.113 是"损伤字典" | **不完整**：分 I/II/III/IV/V 五个 Appendix，**IV 是宽带、V 是全带（音乐）** | 我们的场景对标 **Appendix V**，且全带用 `Brf,fb` 而非 `BurstR` |
| 5 | 未提及 | **`Bpl/Ppl/BurstR` 在 Table 3 标注 "Currently under study"** | **标准自称未充分验证 → 自研 DQS 完全站得住** |
| 6 | 未提及 | **G.113 要求 `Ppl` 在 jitter buffer 输出端度量，推荐 G.1020 折算** | **延迟与丢包耦合的标准依据**，直接支撑"延迟预算表" |
| 7 | 未提及 | **闭式解 `BurstR = 1/(p+q)`（式 7-30）** | 可解析计算，**阶段 3 工具化直接用** |
| 8 | 说"`Ie` 表按 G.711/G.729 电话编码器标定、我们 48k 音乐不适用" | **方向对，但没引到点子上**——原文说 `Bpl` **必须匹配 codec/packet size/PLC**（NOTE 5），且**私有编码器实测值可能与表不同**；另有全带表 | 回复理由要改成**引 NOTE 5 与全带 Appendix V**，比"电话编码器"的说法硬得多 |
| 9 | 未提及 | **标准自认 `Ie` 偏悲观、可能含隐藏安全余量**；**加性假设未经充分验证** | **两条都是我们结论的直接旁证**，应写进回复 |
| 10 | 未提及 | **G.1020 / P.834 两个现成方法**（de-jitter buffer 仿真 / 仪器法直接导 `Ie-eff`） | **P.834 值得看**：可绕过 `BurstR` 直接由仪器导出 `Ie-eff` |

---

## 九、下一步建议

1. **`P.834` 值得取原文**——标准明确给了"如果难以观测 `Ppl`/`BurstR`，可用 P.834 直接导出 `Ie-eff`"的替代路径，且 §7.5 说**用 P.834 导出的 `Ie` 已经含丢包效应，此时不应再用式 7-29**。这是一条**可能更快的落地路线**。
2. **`G.1020`（de-jitter buffer 仿真）建议取原文**——直接关系到"空口抓包 → 缓冲输出端有效丢包率"的折算，是我第一份文档里 α/N0 标定链路的**标准实现**。
3. **`Brf,fb`（Appendix V 全带突发因子）的具体定义和取值表**——建议从 PDF 里把 Table V.3 完整提取出来对照（本轮只提取到标题行，表格数值在跨页处被截断）。
4. **回复里那一节建议加进第一份 md 的第三节之后**，并把第 4 点（`Bpl<16` 不在标准适用范围）写成**正式假设**，进阶段 1 变量矩阵验证。

---

**核对人**：以上所有公式、数值、条款均逐条对照两份 PDF 原文。第 2 项与第 3 项是我上轮说错、本轮更正的关键点——**对外发送前请以本节为准**。
