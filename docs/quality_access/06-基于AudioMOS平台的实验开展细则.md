# 基于 AudioMOS 平台的实验开展细则

> 承接 `01-主客观听音测试与量化模型-开展方案.md`。那一份回答"做什么"，本文回答**"具体怎么在 AudioMOS 平台上跑出来"**。
> 平台：`http://10.15.192.30:8002/`（本地 `127.0.0.1:8002`），代码路径 `label_studio_ml/examples/voice_mos/`。
> 文档版本：2026-10-19
>
> ⚠️ **本文包含对现有 6 个丢包实验结果的事后审计，其中若干条与 `01` 方案的假设不符。请先读§2。**

---

## 一、先说结论：平台能直接用，但现有数据的三个缺陷必须先修

**好消息：流水线已经建好了，不用从零搭。**

`scripts/` 下三个脚本构成完整闭环，且设计思路与我们方案一致：

| 脚本 | 作用 | 状态 |
|---|---|---|
| `inject_packetloss.py` | 离线注入丢包，生成 2ms/10ms × 均匀/突发 × 补0/丢弃 | ✅ 可用，**但缺密度维** |
| `create_subjective_experiments.py` | 调 API 建 detection 实验 + 上传 + 激活 | ✅ 可用，**但有 clean 收录缺陷** |
| `analyze_packetloss.py` | 客观/主观聚合 + 相关性 + 绘图 | ⚠️ **客观路径 schema 失效**（§2.5） |

**坏消息：现有 6 个实验的结论，有相当一部分不能用。** 见下节。

---

## 二、现有数据审计（本轮实测，非推断）

### 2.1 现状盘点

平台上 21 个实验，其中丢包相关 6 个，**全部已 closed**，每个 9 名听音人、504~576 条作答：

| # | 实验 | 类型 | stimuli | 会话 | 作答 | clean |
|---|---|---|---|---|---|---|
| ① | 丢包感知-2ms包-补0(均匀) | detection | 64 | 9 | 576 | ✅ 8 条 |
| ② | 丢包感知-10ms包-补0(均匀) | detection | 64 | 9 | 576 | ✅ 8 条 |
| ③ | 丢包感知-10ms包-直接丢弃(均匀) | detection | 64 | 9 | 576 | ✅ 8 条 |
| ④ | 突发丢包-10ms包-补0-深度2 | detection | 56 | 9 | 504 | ❌ **0 条** |
| ⑤ | 突发丢包-10ms包-补0-深度4 | detection | 56 | 9 | 504 | ❌ **0 条** |
| ⑥ | 突发丢包-10ms包-补0-深度8 | detection | 56 | 9 | 504 | ❌ **0 条** |

### 2.2 缺陷一：虚警率 26~36%，比方案估计的更严重

实测 0% clean 组被判"有异常"的比例：

| 曲线 | 群体虚警 | 逐人虚警范围 | 虚警 >20% 的人数 |
|---|---|---|---|
| ① 2ms/补0 | **26%** | 12%~50% | 7/9 |
| ② 10ms/补0 | **36%** | 25%~50% | **9/9** |
| ③ 10ms/丢弃 | 12% | 0%~25% | 2/9 |

**这不是随机噪声，是系统性判据偏移**——②的 9 名听音人**全部**超过 20%，且标准差只有 7pp（大家错得一致）。

**并且已排除"素材本身有问题"这个解释**：核对 md5，`clean/` 下 8 个文件与 `data/ref/` **逐字节相同**，`pkt10_b1_R000__ref_001.wav` 与原始 ref 的 `maxdiff = 0.00e+00`。**clean 素材是无损的，虚警纯粹来自听音人的判断标准**（无训练轮 + 未锚定"什么叫异常"）。

**这条是好消息**：不用重录语料，**靠训练轮 + 判据锚定就能压下去**——这正是阶段 0 要做的事。

### 2.3 缺陷二：突发曲线（④⑤⑥）根本没有 clean 样本，d′ 算不出来

C 组是方案的**决定性实验**（出 β、验证 2.8 倍），但它们**一条 clean 都没有**：

```
④ groups=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]   ← 无 0
⑤ groups=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]   ← 无 0
⑥ groups=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]   ← 无 0
```

**根因在 `create_subjective_experiments.py` 的 `build_stimuli()`**（第 96-98 行）：

```python
# 0% clean 所有曲线同文件，只收 plc 匹配的第一份（避免重复）
if rate > 0.0 and r["plc"] != plc:
    continue
```

manifest 里 0% 行只生成了一份（`is_clean=True`，plc 字段填的是首次出现的 `zerofill`）。于是**只有 plc=zerofill 的曲线能匹配到 clean**；突发曲线用的是同一份 clean 文件，但 `build_stimuli` 按 `(pkt_ms, burst_depth, plc)` 匹配时，`burst_depth≠1` 的行在 0% 处**没有对应记录**（0% 的 manifest 行 burst_depth 恒为 1）。

**后果**：后端 `_summarize_detection()` 里，`fa_rate` 取所有 `group==0` 条件的汇总。④⑤⑥ **没有 group==0**，`fa_total=0` → `fa_rate` 落到默认 0 → **d′ 被系统性高估，且无法扣除虚警**。

**这与平台实现直接相关**（`subjective_store.py:1238-1241`）：

```python
fa_labels = [lbl for lbl, p in plr_of.items() if p == 0.0]
fa_total = sum(sum(bucket[l].values()) for l in fa_labels)
fa_rate = (fa_hits / fa_total) if fa_total else 0.0     # ← ④⑤⑥ 走这里
```

**另一个隐含问题**：①和②的 clean 虽是不同文件（`pkt2_b1_R000__*` vs `pkt10_b1_R000__*`），但**内容完全相同**（都是 ref 原文件）。所以 ①的虚警 26% 和 ②的 36% **测的是同一批音频上的两批不同听音人**，差异只能归于人，不能归于条件。

### 2.4 缺陷三：跨曲线比阈值当前不成立（重要修正）

方案把 **"直接丢弃门限是补0 的 2.4 倍"** 当作硬验收项。**实测数据显示这个比较在当前数据上既不能证实、也不能证伪。**

原始检出率（未校正）：

| 丢包率 | ② 10ms补0 | ③ 10ms丢弃 | 差 |
|---|---|---|---|
| 0% | 36% | 12% | +24pp |
| 0.1% | 44% | 24% | +21pp |
| 0.5% | 67% | 56% | +11pp |
| 1.0% | 90% | 60% | +31pp |
| 2.0% | 89% | 74% | +15pp |

**②每个点都高于③**，方向与方案的"丢弃更难发现"一致 ✓。

但我用逐人 d′ 校正（`d'_i = z(HR_i) − z(FAR_i)`）算阈值，得到 **③/② = 0.51，方向相反**。排查后确认原因是：

> **②的虚警 36% vs ③的 12%，两组听音人的判断标准不可比。**
> 逐人校正把各自的 FAR 当作"该组零点的共同参照"再比阈值，等于预设两组标准可比——**这个前提不成立**。

**结论**：跨曲线比较必须建立在**同一批听音人 + 同一批 clean 锚点**之上。现有数据是**分批做的、每批独立听音人**，因此**任何跨曲线的倍数（2.4× / 2.8×）都不能从这批数据得出**。

方案 `01` 里 2.8 倍、2.4 倍两个"已验证"数字（含那个"误差<2%"），**在现有数据上都属于同批拟合 + 标准不可比**，对外引用前必须重做——这正是**把 clean 锚点和听音人交叉设计**的原因（见 §4.2）。

### 2.5 缺陷四：`analyze_packetloss.py` 的客观路径已失效

该脚本按**旧 schema** 读 manifest：

```python
man[["file_wav","condition_id","group","plr_pct","mode","burst_ms","plc","src"]]
```

而 `inject_packetloss.py` 现在写出的是 **`pkt_ms / burst_depth / loss_pct / plc / is_clean`**，**没有 `group`/`plr_pct`/`mode`/`burst_ms`**。

**实测确认（精确到触发条件）**：
- **不带 `--objective` 空跑 → 成功退出**（该路径不读这几列，且 `--objective` 默认 `None`）
- **带 `--objective` → 崩溃**：`KeyError: ['group', 'plr_pct', 'mode', 'burst_ms'] not in index`，位置 `load_objective()` 第 91 行

即：**主观-only 能跑，客观+主观关联跑不通**——而 `01` 方案 §3.3 的"锚点法"恰恰**必须**同时用到客观结果，所以这条路是必须修的。

**另有一处会连带报错**（同一函数内，第 91 行之后）：列名统一后，`aggregate_objective()` 仍按 `obj_df.groupby(...)[["group","plr_pct","mode","burst_ms","plc"]]` 取元数据（第 153 行），`subjective_to_df()` 同样（第 176 行）。**修的时候这三处要一起改**，否则改完第一个 `KeyError` 会立刻撞上第二、三个。

---

## 三、平台能力核对：哪些能直接用，哪些要扩

### 3.1 detection 题型：够用 ✅

平台 detection 已实现方案要的全部要素（`subjective_store.py:_summarize_detection`）：

| 方案要求 | 平台实现 | 位置 |
|---|---|---|
| 有异常/无异常/无法判断 | `config.abnormal_label` + `unforced` | `config` |
| 检出率曲线 | `per_condition[label].hit_rate` | `per_cond` |
| **虚警率（0% 误报）** | `extra.detection.false_alarm_rate` | 取 `group==0` |
| **d′** | `z(HR) − z(FAR)`，率值截断 [0.01,0.99] | `_d_prime()` |
| **d′=1 阈值** | `threshold_d1` | `_estimate_threshold()` |
| 50% 检出阈值 | `threshold_50` | 同上 |
| 曲线图 + PDF | `_chart_detection()` | `subjective_report.py` |

**关键约定（建实验时必须遵守）**：
- `stimuli.group` = **丢包率数值字符串**（`"0"` / `"0.5"` / `"2"`）→ 后端靠它排序画曲线、**并靠 `==0.0` 识别 clean 算虚警**
- `stimuli.label` = `condition_id`（如 `pkt10_b2_R050`）
- `stimuli.role` = `"condition"`

### 3.2 需要扩的三处

| # | 缺口 | 扩法 |
|---|---|---|
| 1 | **单一全局虚警率**（`fa_rate` 全实验共用一个） | 若要按听音条件分档算 FAR，需后端支持**按 group 分组汇总**；过渡做法：**一个听音条件 = 一个独立实验** |
| 2 | **无判定标准校正量** | 增加**锚点样本**（已知可闻/不可闻各 1 条）并记录其判断，用于估计个体标准偏移（criterion c） |
| 3 | **无密度维（ρ）** | `inject_packetloss.py` 增加 `--density` 参数（§5） |

---

## 四、具体怎么开展：四阶段操作手册

### 4.1 阶段 0：修数据（1 周）——**不修这个，后面全部白做**

| # | 动作 | 具体操作 | 验收 |
|---|---|---|---|
| 0.1 | **加听音训练轮** | 进正式试次前，放 4 条**已知答案**样本（2 条干净、2 条明显损伤），答对才进正式 | 训练轮通过率 ≥90% |
| 0.2 | **clean 锚点 + 判据校正** | 每屏混入固定比例 clean；**每条曲线都必须自带 clean**（见 0.4） | 逐曲线可算 FAR |
| 0.3 | **修 `build_stimuli()` 的 clean 收录** | 让 0% 对**每条曲线**都可收录（不再共用一份） | ④⑤⑥ 的 `group` 含 `"0"` |
| 0.4 | **重测 ①②③** | 同一批听音人、同一批 clean、加重训练轮 | **三 curve 虚警均 <10%** |
| 0.5 | **包帧比核实** | 记录每个配置"一包 = 几帧" | manifest 增列 `frames_per_pkt` |

**0.3 的代码改动**（`create_subjective_experiments.py`）：
0% 行在 manifest 中 `burst_depth` 恒为 1，需在 `build_stimuli()` 里对 `rate==0.0` **放宽 burst 匹配**，让每条曲线都收编全部 clean：

```python
for r in rows:
    if int(r["pkt_ms"]) != pkt_ms: continue
    rate = float(r["loss_pct"])
    # 0% clean：每条曲线都收，不受 burst_depth/plc 限制
    if rate == 0.0:
        pass                                    # ← 不再 continue
    else:
        if int(r["burst_depth"]) != burst_depth: continue
        if r["plc"] != plc: continue
```

### 4.2 阶段 1：主实验（4~5 周）

**最关键的设计决定：一个听音条件 = 一个实验，且所有曲线共享同一批听音人。**

理由是 §2.4 那个教训——**跨曲线比阈值要求判据可比**。做法：

- **听音人池**：固定 12~15 人，**全程参与所有曲线**（不用分批独立人）
- **每屏混 ≥40% clean**：clean 同时充当**判据锚定**与**虚警测量**
- **每条件 ≥40 次判断**：二元判断 95%CI 半宽 ≈ ±15pp
- **两档听音条件（安静耳机 / 户外外放）分开建实验**，不合并

**矩阵（A/B/C 三组，避免组合爆炸）**

| 组 | 变量 | 目的 |
|---|---|---|
| **A** | 丢包率 × 深度 × PLC | 出 α 与 Bpl |
| **B** | 深度 × **密度 ρ** | **出 β（决定性）** |
| **C** | IBG × PLC | 出 N0 与 Gap 阈值 |

- 丢包率：0（**必做**）/ 0.05 / 0.1 / 0.2 / 0.5 / 1 / 2 / 5 %
- 深度 L：2 / 4 / 8 / 16 包
- **密度 ρ：100% / 50% / 25%** ← 🆕 **G.1020 B.2.3 点名要求**
- IBG：100 / 500 / **1000（边界）** / 2000 / 5000 ms
- PLC：补0 / 直接丢弃

**三条硬验收**：
1. **`PER_eff` 收敛性**（最重要）：把 A/B/C 所有点画在**同一条 d′-PER_eff 曲线上**。不收敛 ⇒ α/β 形式不成立，须换函数形式。
2. **2.8 倍交叉验证**：必须在**同一批听音人 + 统一 clean** 下重算（现有数据无法支持，见 §2.4）。
3. **2.4 倍**：必须来自**模型之外**的 PLC 伪影强度，PLC 走独立参数，不能塞进 `PER_eff`。

### 4.3 阶段 2：真实链路挂测（4 周，与阶段 1 并行）

沿用平台 detection 题型做**现场即时听音**，其余按 `01` 方案：抓包点挪到**缓冲输出端**、事件表按 RTCP-XR Burst/Gap、**记录时钟漂移**、挂测 ≥30min 取**分位数**（P50≥90、P5≥75）。

### 4.4 阶段 3：工具化（2~3 周）

见 §6 的脚本改造清单。

---

## 五、脚本改造清单（按优先级）

| 优先级 | 脚本 | 改动 | 验收 |
|---|---|---|---|
| **P0** | `inject_packetloss.py` | 加 `--density ρ`（100/50/25%），生成"突发内丢 ρ 比例"的模式 | manifest 含 `density` 列 |
| **P0** | `create_subjective_experiments.py` | 修 `build_stimuli()` 的 clean 收录（§4.1） | 每条曲线 `group` 含 `"0"` |
| **P0** | `analyze_packetloss.py` | **修 schema 漂移**：`load_objective`/`aggregate_objective`/`subjective_to_df` **三处一起改**（§2.5） | `--objective` 能跑通 |
| P1 | `inject_packetloss.py` | 加 `--ibg`（突发间隔） | manifest 含 `ibg_ms` |
| P1 | `create_subjective_experiments.py` | 加训练轮、clean 混入比例控制 | config 含训练轮 |
| P2 | 新增 `audit_experiment.py` | 建实验前自检：每条曲线是否都有 clean、每条件 n 是否足够 | CI 式卡点 |

**密度维怎么注入**（P0 关键）：现有 `select_gap_starts()` 是"等宽槽 + 每槽一个缺口"，天然均匀。密度 ρ 指**突发窗内丢包占比**，实现方式是**在突发窗内按 ρ 概率逐包丢**，而非整段连续丢：

```python
def apply_gaps_density(sig, pkt_samples, burst_len_pkts, density, starts):
    """突发窗长 = burst_len_pkts 个包；窗内按 density 比例丢包，窗长不变。"""
    out = sig.copy()
    for s in starts:
        for k in range(burst_len_pkts):
            if rng.random() < density:                 # ρ 控制窗内丢包占比
                a = s + k * pkt_samples
                out[a:a+pkt_samples] = 0.0
    return out
```

注：ρ=100% 即现有"连续丢"，可与历史数据对齐。

---

## 六、关于 `01` 方案的修订建议

基于本轮审计，`01` 方案有 4 处需要修订：

| # | `01` 原文 | 修订 | 依据 |
|---|---|---|---|
| 1 | "2.8 倍交叉验证…误差<2%" | 标注**同批拟合 + 跨曲线标准不可比**，须在同一批听音人下重标 | §2.4 |
| 2 | "2.4 倍…直接丢弃门限是补0 的 2.4 倍" | 同上，现有数据**无法证实**（分批独立听音人） | §2.4 |
| 3 | 阶段 0 只提"重测 10ms 组" | 扩为**重测 ①②③ 全部**，且**共享听音人 + 共享 clean** | §2.2 |
| 4 | 未提**平台 clean 收录缺陷** | 增加"修 `build_stimuli()`"为阶段 0 前置条件 | §2.3 |

**未改动的部分**（本轮审计支持）：干净样本 ≥40% 的必要性（**得证，且比方案估计更严重**）、去训练轮、每条件 ≥40 次、两档听音条件分开、α/β/N0 自研、分位数验收。

---

## 七、立即可以执行的三件事

1. **修 `create_subjective_experiments.py` 的 clean 收录**（≈30 行），重跑 ④⑤⑥ 的草稿实验，确认 `group` 含 `"0"`。
2. **跑一次训练轮版重测**（①或②任选一条），看虚警能否压到 <10%——**这一条决定整个阶段 0 是否成立**。
3. **修 `analyze_packetloss.py` 的 schema**（三处），让现有 6 个实验的数据能一键出报告（当前 `--objective` 路径崩溃）。

---

## 附：本轮审计的数据与命令

**审计范围**：`data/subjective/experiments/` 21 个实验，丢包相关 6 个（共 3240 条作答）。

**关键核查命令**

```bash
cd label_studio_ml/examples/voice_mos

# 1) 看实验清单与作答数
#    （读 data/subjective/experiments/*.json + 各 */sessions/*.json）

# 2) 逐曲线虚警率
#    group==0 的答案中 choice=="有异常" 的比例

# 3) clean 素材完整性（证明虚警非素材问题）
md5sum data/ref/ref_001.wav data/packetloss/clean/ref_001.wav   # 相同

# 4) 突发曲线有无 clean
#    查各实验 stimuli 的 group 集合
```

**虚警实测明细（①②③）**

| 曲线 | FAR | 逐人范围 | std |
|---|---|---|---|
| ① | 26% | 12%~50% | 11pp |
| ② | **36%** | 25%~50% | 7pp |
| ③ | 12% | 0%~25% | 8pp |

**平台后端依据**

| 位置 | 内容 |
|---|---|
| `subjective_store.py:1195` | `_summarize_detection()` 入口 |
| `subjective_store.py:1238-1241` | 全局 FAR 取 `group==0`，**无 clean 则落 0** |
| `subjective_store.py:1269-1274` | `_d_prime()` = z(HR)−z(FAR)，[0.01,0.99] 截断 |
| `subjective_report.py:164` | `_chart_detection()` 曲线图 |
| `create_subjective_experiments.py:96-98` | ⭐ clean 只收 plc 匹配首份 → **④⑤⑥ 无 clean 的根因** |
