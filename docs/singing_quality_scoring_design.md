# 唱歌质量打分模块设计文档

> 版本：v0.1（调研+PoC 验证阶段）
> 日期：2026-11-07
> 状态：核心链路已在本地跑通验证（GAME 转谱 → DualDTW 对齐 → 音准/节奏打分；SwiftF0 F0 检测；SongEval 待权重下载完成）

---

## 1. 背景与目标

### 1.1 需求来源

现有 voice_mos 系统已实现**语音质量 MOS 打分**（多指标可靠度加权：PESQ/STOI/SISDR/WER/TCF/DNSMOS/NISQA/Scoreq/UTMOS/DNSMOS-C/Pro）。新需求：参考 **KTV / 唱歌软件（全民K歌、唱吧、Smule）的打分思路**，为项目增加**唱歌质量打分**能力。

### 1.2 KTV 打分的本质

KTV 打分 = **有参考的演唱相似度测量**，核心骨架：

```
原曲(标准答案)                        演唱音频
    │                                    │
    ▼                                    ▼
人声分离 ──► 转谱(MIDI音符)/参考F0     人声分离 ──► F0检测
    │                                    │
    └────────────► DTW对齐 ◄────────────┘
                        │
                        ▼
            逐音判定(音准/节奏) + 特征统计(颤音/安定度/长音/抑扬)
                        │
                        ▼
                子分加权 → 校准曲线 → 总分(0~100)
```

三条工业界共识的工程底线（避免误判）：
1. **不辨歌词**——哼唱不扣分（规避 ASR 不稳定性）
2. **音准在色度空间比较**——男女声、升降 key 不罚
3. **节奏判定前先做全局偏移校正**——设备固定延迟不算抢拍

### 1.3 与现有 MOS 系统的关系

| 维度 | 现有人声 MOS | 唱歌打分（本模块） |
|------|------------|------------------|
| 回答的问题 | 音质/传输质量好不好 | 唱得准不准、稳不稳 |
| 参考依赖 | 参考音频（同内容） | 参考曲谱/F0（同人声内容） |
| 输出 | 单值 MOS（多指标加权） | 多子分（音准/节奏/技巧…）+ 总分 |
| 复用点 | GPU 管线、预计算落盘、可靠度加权、PDF 报告 | 全部复用 |

唱歌打分作为**并列的指标族**接入，不改动现有 MOS 计算。

---

## 2. 开源方案调研结论

### 2.1 调研清单与验证状态

| 方案 | 仓库 | ★ | 角色 | 验证状态 |
|------|------|---|------|---------|
| **GAME** | openvpi/GAME | 297 | 人声→MIDI 转谱（生成参考音符序列） | ✅ **已跑通**（v1.0-small，青藏高原 11.5s→10 音符） |
| **Singing-Evaluation** | calvados-997/Singing-Evaluation | — | DualDTW 音符对齐+音准/节奏打分（算法文档级实现） | ✅ **已跑通**（合成用例+真实音频对） |
| **SwiftF0** | lars76/swift-f0-training（PyPI: swift-f0） | 5 | F0 检测（KTV 事实标准，优于 CREPE） | ✅ **已跑通**（3 个参考音频 F0 曲线） |
| **SongEval** | ASLP-lab/SongEval | 336 | 整曲审美 5 维神经评分（无参考） | ✅ **已跑通**（MuQ-large 本地权重离线推理，4 组音频区分度合理） |
| **UltraSinger** | rakuri255/UltraSinger | 559 | 任意歌曲→UltraStar 打分文件（备曲管线参考） | 代码已拉取分析（SwiftF0+Demucs+Whisper 组合） |
| karaoke-battle | Hikari-Tai/karaoke-battle | 1 | 六子分体系参考（音准/节奏/安定/颤音/抑扬/长音） | README 算法调研完成 |
| nightingale | rzru/nightingale | 1534 | 完整 KTV 应用（Rust，架构参考） | README 调研完成 |
| USDX/UltraStar 系 | UltraStar-Deluxe/* | 1309+ | 打分鼻祖（八度无关逐帧比对） | 算法调研完成 |
| QwenFeat-Vocal-Score | CarlWangChina/* | — | Qwen2-Audio 演唱评语+打分（ACM MM'25） | 调研完成；**CC BY-NC-ND 非商用，暂不接入** |
| SingMOS 数据集 | — | — | 歌唱 MOS 标注语料（后续微调可用） | 文献调研完成 |

### 2.2 各方案技术要点

#### GAME（转谱）——参考"标准答案"的生成
- SOME 的升级版，D3PM 离散扩散模型，唱歌人声 → MIDI 音符（onset/offset/浮点音高）
- **对脏数据鲁棒**：官方明示支持带噪声/混响/伴奏残留的分离人声——正好匹配实地录制场景
- 多语言（含中文 zh=4），44.1kHz，帧移 10ms
- 提供 torch 权重（`infer.py extract` 直接用）和 ONNX 导出（自实现推理）；**PoC 用 torch 版**
- small 51MB / medium / large 三档；单卡 4090 推理一首 11.5s 曲目秒级完成
- License：MIT（代码），权重随 release 发布

#### Singing-Evaluation（对齐+打分）——核心算法
- **对齐**：`parangonar` DualDTWNoteMatcher → match / substitution / deletion / insertion 四类事件
- **对齐后处理**（防误判关键）：
  - deletion+insertion 局部合并为 substitution（防 DTW 把唱错拆成漏唱+多唱）
  - 全局起音偏移校正：配对音起音误差按时值加权中位数，±0.75s 封顶（区分设备延迟 vs 真抢拍）
  - 低置信度配对拆分：|起音差|≥0.9s 或 |音高差|≥4半音且起音差≥0.5s → 拆回 deletion+insertion
  - 尾部多唱忽略（参考结束后 0.75s 以外的 insertion 不计）
- **音高分**：`exp(-(误差半音/3.35)²)`，1半音≈91分、2半音≈70分、3半音≈45分；按参考音时值加权
- **节奏分**：`0.8·起音子分 + 0.2·时值子分`，子分 `1/(1+(误差/阈值)^1.35)`
- 漏唱记 0 分参与加权；多唱不罚；所有阈值集中在 `EvalConfig` 可调
- 依赖：partitura + parangonar + pandas（轻量，无 GPU 需求）
- PoC 验证结果（青藏高原）：
  - 原唱 vs 原唱 → 音准 100 / 节奏 100 ✅
  - 模拟翻唱（整体降 2 半音 + 0.3s 延迟 + 轻噪声）→ 音准 26.7 / 节奏 32.1，延迟被正确消除 ✅

#### SwiftF0（F0 检测）——技巧类子分的特征基础
- PyPI 直装 `pip install swift-f0`（0.3.0），ONNX 底座，CPU 即可跑
- API：`SwiftF0().detect_file(path, fmin, fmax)` → `pitch_hz / timestamps / confidence / loudness_db`
- 唱歌口径 fmin=46.875 (G1) fmax=2093.75 (C7)；语音口径 65~400
- UltraSinger 与 karaoke-battle 均以其替代 CREPE（更快更准）
- PoC 验证：青藏高原 700Hz 中位 F0（女声高音区合理）、加州旅馆 331Hz、ref_001 164Hz，置信度正常

#### SongEval（整曲审美，无参考）——总分补充维度
- MuQ 编码器（第 6 层 hidden state）+ 注意力池化 + 5 分类头
- 5 维：Coherence / Musicality / Memorability / Clarity / Naturalness（音乐家标注）
- 输入 24kHz，接受**完整歌曲（人声+伴奏）**，无需分离
- 权重 `ckpt/model.safetensors` 随仓库（已下载）；MuQ-large-msd-iter 编码器权重走 HF 下载
- License：**CC BY-NC-SA 4.0（非商用）**——内部评测可用，商用需替换或自训
- 状态：依赖下载中，未完成端到端验证

#### karaoke-battle 六子分体系（技巧子分设计蓝本）
音准（Raw Chroma Accuracy）、节奏（逐音 PERFECT/GREAT/GOOD/MISS，时间窗随 BPM 缩放）、安定度（音高稳定性）、颤音（vibrato）、抑扬（能量曲线相关性）、长音（sustain）；分数校准：唱在调上跟得上拍≈80 分，S 级 91+。

---

## 3. 系统设计

### 3.1 总体架构

```
┌────────────────────────────────────────────────────────────┐
│                     现有 voice_mos 服务                      │
│                                                            │
│  ┌──────────────┐   ┌───────────────────────────────────┐ │
│  │ 参考匹配/切分  │   │  新增: singing 指标族              │ │
│  │ (现有,不改)   │   │                                   │ │
│  └──────┬───────┘   │  备曲(离线预计算,落盘)              │ │
│         │           │   人声分离 → GAME转谱 → 参考F0      │ │
│         ▼           │        (串行/幂等/可恢复,仿mos_ref)  │ │
│  ┌──────────────┐   │                                   │ │
│  │ MOS 计算      │   │  评分(任务时)                      │ │
│  │ (现有,不改)   │   │   分离→GAME/F0 → DualDTW对齐      │ │
│  └──────────────┘   │   → 音准/节奏/技巧子分 → 汇总       │ │
│                     └───────────────────────────────────┘ │
│         共用: GPU调度 / 结果JSON落盘 / /tasks列表 / PDF报告 │
└────────────────────────────────────────────────────────────┘
```

### 3.2 指标体系（对齐现有"多指标+可靠度加权"风格）

**子分层**（KTV 式，全部 0~100）：

| 子分 | 算法 | 依赖 | 阶段 |
|------|------|------|------|
| 音准 pitch_score | DualDTW 逐音高斯衰减，色度空间（±半音容差） | GAME 双方转谱 | P0 |
| 节奏 rhythm_score | 逐音起音/时值子分（偏移校正后） | 同上 | P0 |
| 技巧-颤音 vibrato | 演唱 F0 5~7Hz 周期调制度 | SwiftF0 双方 F0 | P1 |
| 技巧-安定度 stability | 长音段 F0 标准差 | SwiftF0 | P1 |
| 技巧-抑扬 dynamics | 能量包络相关系数 | SwiftF0 loudness | P1 |
| 审美总分 aesthetic | SongEval 5 维（无参考，整曲） | MuQ | P2（许可确认后） |

**汇总层**：子分不做单一混合——报告分开展示"演唱技术分"（音准/节奏/技巧加权）与"音质 MOS"（现有体系），可选提供 SongEval 审美维度。权重初期固定（参考 karaoke-battle：音准 0.45 / 节奏 0.35 / 技巧 0.20），积累主观数据后照现有流程按 |Pearson r| 重估。

### 3.3 数据流与落盘（复用 mos_ref 预计算模式）

```
data/singing_ref/<song_id>/
  ├── vocals.wav          # 分离出的参考人声
  ├── notes.mid / .csv    # GAME 转谱音符序列
  ├── f0.npz              # SwiftF0 参考F0 (times, f0, conf, loudness)
  └── meta.json           # 曲目信息/模型版本/参数指纹

data/<task_id>/
  └── singing_result.json # 逐文件子分明细 + 逐音对齐表
```

- 备曲**串行、幂等、可恢复**（逐曲目检查已有产物+参数指纹一致才跳过），与 mos_ref 预计算完全同构
- 评分阶段的逐音对齐明细（aligned_events.csv 等价物）进任务结果 JSON，供 PDF 明细表与前端展示

### 3.4 模块划分

```
app/algorithms/singing/
  ├── __init__.py
  ├── transcription.py    # GAME 封装：audio → note list（GPU, 44.1k）
  ├── f0.py               # SwiftF0 封装：audio → f0/times/conf/loudness
  ├── separation.py       # 人声分离（Demucs，复用现有 GPU 管线习惯）
  ├── alignment.py        # parangonar DualDTW + 后处理（移植 Singing-Evaluation 逻辑）
  ├── scoring.py          # 音准/节奏/技巧子分计算（EvalConfig 集中参数）
  └── precompute.py       # 备曲预计算调度（幂等）
models/
  ├── game/               # GAME-1.0-small model.pt + config
  └── swiftf0/            # ONNX（随 pip 包,可复制一份固化）
```

关键实现细节：
- GAME 推理通过 `infer.py extract` 的 Python API（`SegmentationEstimationInferenceModel`）调用，不 shell out
- alignment/scoring **移植而非依赖** Singing-Evaluation 代码（其无 License 声明，逐函数重写并保留算法注释；partitura/parangonar 为 Apache-2.0 可直接依赖）
- 参数全部集中在 `SingingEvalConfig`，改动留指纹进 meta.json

### 3.5 API 与前端

- 任务创建：现有 API 增加 `metrics` 选项 `singing`（以及子项 `singing_pitch/rhythm/...`）
- 任务结果：`results` 字典新增 singing 子分键；`/tasks` 列表缓存字段扩展（走现有 (mtime,size) 缓存机制）
- PDF 报告：新增"演唱质量"章节——子分雷达/条形图 + 逐音对齐明细表（对齐现有明细表按列分组拆表的风格）
- 备曲管理：参考曲目录沿用 `data/ref` 注册机制（`get_registered_ref_only` 同口径），singing_ref 产物挂在注册参考之下

### 3.6 GPU 与性能预估（基于 PoC 实测）

| 步骤 | 模型 | 显存 | 实测/预估耗时（11.5s 音频） |
|------|------|------|--------------------------|
| GAME 转谱 | small (torch) | ~2GB | ~5s（4090） |
| SwiftF0 | ONNX | <1GB | <1s（CPU 即可） |
| DualDTW+打分 | CPU | — | <1s |
| 人声分离 | Demucs | ~4GB | 数秒~十几秒 |
| SongEval | MuQ-large | ~4GB | 秒级 |

整链一首 4 分钟歌曲预估 <1 分钟（分离占大头）；备曲预计算摊薄后评分阶段只剩分离+转谱+F0。多卡选择沿用现有"选最闲卡"（NVML）机制。

---

## 4. 分期计划

### P0（核心链路，1~2 周）
- [x] 调研 + PoC 验证（本文件 §2）
- [ ] `app/algorithms/singing/` 模块搭建（transcription/f0/alignment/scoring）
- [ ] 备曲预计算（separation→GAME→F0 落盘，幂等）
- [ ] 评分接入任务管线：音准/节奏双子分 + 逐音明细
- [ ] 前端勾选项 + 结果展示 + PDF 章节
- 验收：原唱自评≈满分；已知扰动（变调/延迟）打分单调合理；无参考时该指标族自动跳过（同现有 has_reference 行为）

### P1（技巧子分，1 周）
- [ ] 颤音/安定度/抑扬三子分（SwiftF0 特征统计）
- [ ] 子分权重按主观数据重估（复用可靠度加权流程）

### P2（审美维度，视许可）
- [ ] SongEval 5 维接入（内部评测口径先行；商用前确认 CC BY-NC-SA 替代方案）
- [ ] 可选：QwenFeat 式"评语生成"（明确非商用限制，仅内部报告用）

---

## 5. 风险与决策点

| 风险 | 影响 | 对策 |
|------|------|------|
| 参考与演唱非同源（实地录制 vs 录音室参考） | 转谱/对齐质量下降 | GAME 对脏数据鲁棒是选它的主因；PoC 已含噪声用例；上线前用真实"参考-实测"对回归 |
| 长曲目前奏/间奏无人声段 | GAME 产出空段干扰对齐 | 沿用现有切分逻辑按唱段处理；空段不参与评分 |
| GAME 只有 singing 覆盖，说唱段转谱差 | rap 段误判 | UltraStar 有 rap 音符类型先例；P1 加说唱检测降级为节奏单评 |
| SongEval/QwenFeat 非商用许可 | 商用受阻 | P2 前置确认；备选自训（SingMOS 数据集）或换 MIT 许可的 MuQ 底座自训头 |
| Singing-Evaluation 无 License | 法律风险 | 算法重写实现（已在 §3.4 决策） |
| 打分校准（KTV 式放水 vs 严格） | 用户体验 | 阈值集中在 EvalConfig；上线前用一批主观标注数据定校准曲线 |

---

## 6. PoC 验证记录（2026-11-07）

环境：Python 3.12.13 / torch 2.13.0+cu130 / RTX 4090 ×8

| # | 验证项 | 结果 |
|---|--------|------|
| 1 | SwiftF0 F0 检测（3 个参考音频） | ✅ 青藏高原中位 700Hz/置信 0.89；加州旅馆 331Hz；ref_001 164Hz |
| 2 | GAME v1.0-small 转谱（青藏高原 11.5s） | ✅ 10 音符（B4~B5 区间，浮点音高），GPU 秒级 |
| 3 | DualDTW 合成用例（5 音：唱准3/偏半音1/偏2半音1） | ✅ 音准 92.3 / 节奏 90.4，事件分类正确 |
| 4 | 端到端：原唱转谱 vs 模拟翻唱（降2半音+0.3s延迟+噪声）转谱 | ✅ 音准 26.7 / 节奏 32.1，first-note shift -0.3s 正确消除 |
| 5 | 原唱自评 sanity check | ✅ 音准 100 / 节奏 100 |
| 6 | SongEval 离线推理（MuQ 本地权重加载，不经 HF Hub） | ✅ 4 组音频出分且区分度合理：制作精良 example.mp3≈4.0；青藏高原片段≈1.9；降调+噪声翻唱≈1.85（略低）；纯语音 ref_001≈1.5。MuQ-large 1.27GB 落盘 `singing_eval_labs/models/MuQ-large-msd-iter/` |
| 7 | 颤音/安定度子分原型（SwiftF0 特征 + 滑动中值去趋势 + FFT 调制分析） | ✅ 青藏高原 4s 长音段检出主调制 4.6Hz / 深度 0.26 半音 / 段内 F0 标准差 0.26 半音——量级合理（典型颤音 5-7Hz、0.3-1.5 半音），算法可行，进 P1 |
| 8 | GAME small 性能基准（21s 加州旅馆，4090，含模型加载） | ✅ 18.0s 出 25 音符；纯推理约占一半，长曲建议按唱段切片并行 |

网络要点（部署相关）：huggingface.co 直连被重置，必须走 `HF_ENDPOINT=https://hf-mirror.com`（大文件用 aria2c 16 线程）；GitHub raw 域名证书弱密钥，curl/git 需跳过校验。模型已全部本地化到 `singing_eval_labs/models/`，生产部署不依赖外网。

代码位置：`/mnt/test/scripts/singing_eval_labs/`（GAME、Singing-Evaluation、SongEval、UltraSinger 四仓库 + 模型）
测试产物：`/tmp/singtest/`

网络注意：本机 GitHub raw 域名证书弱密钥（curl 需 `-k`），huggingface.co 直连被重置需走 hf-mirror。
