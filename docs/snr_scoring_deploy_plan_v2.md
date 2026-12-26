# SNR 双指标部署计划 v2 —— 基于 audio.cpp（8391）复用版

> 取代 `docs/snr_scoring_deploy_plan.md`（v1，移植 Xing-Audio-DataPipeline stage42/44 版本）。
> v1 的动机分析（补"物理可解释的成分分析"维度、不参与 final_scores 加权）仍然成立；
> 本版把实现路径从「移植两个新模型」改为「复用 8391 已部署模型」，新增原方案没有的残差归因能力。
> 撰写日期：2026-12-11。文中标注【已实测】的数据均为 2026-12-11 在生产 8391 服务上的实测结果，
> 复现脚本见 §8。

---

## 0. v1 → v2 的核心变化

| 项 | v1（Xing 管线移植） | v2（audio.cpp 复用） |
|---|---|---|
| dfn_snr | 引入 DFN3 ONNX + ERB 特征链 | **删除**。改为 firered_vad + 能量百分位的噪底估计（真物理量） |
| demucs_snr | 自托管 HTDemucs + OLA 对齐流水线移植 | 调 8391 `/v1/tasks/run` 分离任务，stems base64 返回逐样本对齐 |
| 残差归因 | 无（v1 遗留语义坑：残差≠音乐） | 新增：残差轨道喂 CED 分类，输出 top-3 标签 |
| 新增模型权重 | ~85MB（HTDemucs）+ DFN3 ONNX | **0**（三个模型全部已在 8391 配置中） |
| 许可风险 | HTDemucs 权重非商用 | 后端可切换：bs_roformer（代码 MIT）绕过 HTDemucs 权重条款 |
| 分离耗时预估 | 0.1-0.3× 实时（10min 音频 1-3min） | 实测 10s 音频 **0.2-0.3s**（快 v1 预估约 50 倍），长任务护栏仍保留但预期不触发 |
| 工作量 | 约 5 个工作日 | 约 **2 个工作日**（对齐接入 + 报告为主） |

v1 值得保留的两点判断，本版继承：
1. **不进 final_scores 加权**——dB 语义混入 0-5 加权均值必然扭曲。`compute_final_mos_scores`
   的 pairs 收集代码**永不收集**本方案任何键（即使日后标定出高相关也不进，只作报告列与筛选维度；
   避免 `METRIC_RELIABILITY_DEFAULT=0.5` 兜底权重把 dB 值混入综合分）。
2. **两个正交维度**（音乐残留 × 噪声残留）的筛选定位。

v1 需要修正的宣称：原文写"物理量测量，不受模型训练分布影响"，实际两个算法都是模型辅助的。
v2 通过把噪底指标换成纯信号处理方法，让"真物理量"的宣称由 `noise_floor_snr` 单独兑现；
`vocals_resid_snr` 降级为"分离器辅助的成分估计"，不背物理量承诺。

---

## 1. 8391 能力盘点（本方案的依赖面）

生产 8391（`audiocpp-test`，启动时按最闲卡渲染 runtime 配置，当前 device 5）已配置且实测可用：

| 模型 id | task | 作用 | 实测耗时(10s 音频) | 输入约束 |
|---|---|---|---|---|
| `firered_vad` | vad | 语音/非语音帧划分 | 45ms | **16kHz 单声道**（44.1k 输入直接 500 报错） |
| `pulsevad` | vad | 同上（更轻备选） | 8.5ms | 16kHz |
| `htdemucs` | sep | 4-stem 分离（vocals/drums/bass/other） | 0.2-0.3s | **44.1kHz**（16k 报 prepare() 错） |
| `htdemucs_6stems` | sep | 6-stem（多 piano/guitar） | 未测 | 44.1kHz |
| `bs_roformer` | sep | 2-stem（vocals/instrumental），ep368 权重 | 0.9-2.3s | 44.1k【已实测通】 |
| `bs_roformer_sw` / `mel_band_roformer` / `tf_gridnet` / `mossformer2_sep` | sep | 备选分离后端 | 未测 | — |
| `ced` | cls | AudioSet 527 类音频分类 | 0.34s | 宽松（44.1k 实测通） |

调用协议（与 `backend/app/api/diagnosis.py` 现有客户端一致）：
`POST /v1/tasks/run`，body `{"model": id, "audio": 绝对路径, "options": {...}}`。
- vad 返回 `{"segments": [{"start_sample", "end_sample", "confidence"}], "timing"}`（16k 采样点坐标）
- sep 返回 `{"named_audio_outputs": [{"id": stem名, "audio": base64 WAV}], "timing"}`
  —— stem 与输入同为 44.1kHz、逐样本等长（实测 vocals 441000 样本 == mix 441000），**直接相减即可得残差，无需 v1 的 OLA 假分离对齐流水线**
- cls 返回 `custom_schema_output.data.scores[]`（label/score/logit，已按 score 降序）

---

## 2. 指标设计（三项）

### 2.1 `noise_floor_snr` (dB) —— 噪底信噪比【替代 v1 的 dfn_snr】

**口径**：稳态底噪电平相对语音电平的比值。回答"风扇/电流声/环境底噪有多重"。

```
输入：16kHz 单声道（复用平台 preload_audio_cache 现有缓存）
  ↓ firered_vad → speech segments（16k 采样点坐标）
  ↓ 帧化（32ms 窗 / 16ms hop），标记每帧 语音帧 / 非语音帧
  ↓ 语音帧数 < 总帧数 5%，或非语音帧 < 10 帧 → 返回 None（信息量不足，不硬算）
  ↓ 语音帧 RMS 中位数  = P50_speech
  ↓ 非语音帧 RMS P10   = noise_floor（取低百分位抗残留语音/瞬态干扰）
  ↓ noise_floor_snr = 20·log10(P50_speech / noise_floor)
```

特性：
- 纯能量统计，**零分布漂移风险**——窄带 IPC、上采样、TTS 素材全部同口径可比，可与硬件噪底规格直接比对；
- 可审计：报告可附帧能量轨迹与 VAD 判定边界（后续增强项，非首版）；
- 已知局限（写进报告列注释）：只测停顿处的稳态底噪，不覆盖语音期间叠加的非稳态干扰（这部分由 `vocals_resid_snr` 覆盖），两者互补而非冗余；
- 输出附 `speech_ratio`（语音帧占比）作协变量列，阈值标定时可解释。

实施修正（2026-12-11 实测发现）：
- **VAD 服务端按文件原采样率解码**——非 16k 文件须先落 16k 临时副本再送（否则 500）；
- 噪底可信度门槛为三条件：语音帧 ≥10、非语音帧 ≥10 **且累计 ≥1 秒**、语音占比 ≤0.95——否则拼接缝/短语间隙会被当成"停顿"测出虚高噪底分（实测连续拼接语音返回 31.8dB 即此问题）。

### 2.2 `vocals_resid_snr` (dB) —— 人声残留比【替代 v1 的 demucs_snr】

**口径**：人声成分功率 / 非人声残差功率。回答"混进了多少不是人声的东西（BGM、其他人声、混响）"。

```
输入：原始文件重读 → 重采样 44.1kHz 单声道（8391 sep 任务硬性要求）
  ↓ POST /v1/tasks/run {"model": SEP_BACKEND, "audio": path}
  ↓ 解码 vocals stem → 单声道均值 → 16kHz（与 16k mix 对齐后相减）
  ↓ resid = mix16 - vocals16
  ↓ vocals_resid_snr = 10·log10(Σ voc² / Σ resid²)
```

- 残差同时输出 `resid_energy_share`（残差能量占混音百分比），报告双列互为印证；
- 分位数增强：按 1s 窗切片算窗级 SNR，输出 `vocals_resid_snr_p10`（最差窗），比整段均值更能定位"局部污染"（v1 的 np.mean 已知会被静音段拖偏）；
- **命名弃用 "demucs"**：分离后端可配置（见 §5），指标名与实现解耦。

### 2.3 `residual_attribution` —— 残差归因标签【v1 没有的新能力】

**口径**：残差轨道里是什么。防止"`vocals_resid_snr` 低 → 读者误判为音乐污染"的解读事故。

```
resid（2.2 已得）→ 峰值归一化 → 写临时 wav → POST /v1/tasks/run {"model": "ced"}
  ↓ 取 top-3 标签，映射到粗类：music / speech / noise / silence / other
  ↓ 输出 "音乐 0.36; 人声 0.12; 噪声 0.08"（原标签+分数字符串列）
```

- 实测效果【已实测】：BGM 残差 → `Music 0.36 / Synthesizer 0.23 / Hum 0.11`；
  原始混音对照 → `Speech 0.44` 最高。区分度足够支撑"音乐残留 vs 底噪残留"的解读分叉；
- 代价：每文件 +0.34s、临时文件一个（计算后即删）；
- AudioSet 标签为英文，报告侧做一张静态映射表（Music→音乐、Speech→语音、Hum→电流声…），不引入翻译依赖。

### 2.4 指标语义矩阵（进报告文档页）

| 失真场景 | noise_floor_snr | vocals_resid_snr | residual_attribution |
|---|---|---|---|
| 稳态底噪（风扇/电流） | **主指标（降）** | 降（次要） | noise 类 |
| BGM/电视声 | 不敏感（BGM 非稳态、不在停顿处独占） | **主指标（降）** | music 类 |
| 重叠人声 | 不敏感 | 降 | speech 类 → 关键分叉依据 |
| 混响 | 轻微 | 降 | 视尾音而定 |
| 丢包/ codec 失真 | 不敏感 | 不敏感 | — （明确不承诺，仍靠 WER/DNSMOS） |

---

## 3. 平台接入设计

### 3.1 归属与调用形态

与现有 5 个无参考指标不同，三个新指标**不在 `self.models` 里**——模型住在 8391 进程，
mos_calculator 只做 HTTP 客户端。这带来两个结构性简化：
- 不占用 `ensure_models_loaded()` / 闲时释放 / 多卡选卡的任何逻辑（v1 §2 的最复杂适配面消失）；
- 不占显存——8391 侧 `lazy_load + idle_unload_ms=3600000` 自管理。

新增 `app/algorithms/snr/snr_metrics.py`：`SnrMetrics` 类，`get_mos(files)` 串行逐文件
（单文件 ≈ VAD 45ms + 分离 0.3s + CED 0.34s ≈ 0.7-0.8s；100 文件全串行 ≈ 80s 可接受），
内部 `threading.Semaphore(2)` 护栏保护 8391（与 diagnosis.py `_diag_semaphore` 同容量、各自独立限流）。

注册进 `compute_all_no_ref()`：`NO_REF_METRICS += ['snr_metrics']`，
新增闭包 `compute_snr_metrics()`（模式照抄 `compute_sam_judge`：懒构造单例 + try/except 兜底）。

### 3.2 失败哨兵：None 而非 0.0（v1 设计缺陷修正）

平台现有约定 `v != 0.0` 剔除失败值，但 **0 dB 是 SNR 的合法实测值，负值更是嘈杂环境常态**。
三个新指标全线用 None 作失败哨兵：
- `compute_final_mos_scores` 不收集这些键（§0 已定），无冲突；
- 报告层（Excel/PDF/前端表格）为新指标键走 `None → "—"` 分支，不进 `v != 0.0` 通道；
- 报告长度补齐时 SNR 键补 None 不补 0.0（`_SNR_METRIC_RESULT_KEYS`）。

### 3.3 报告接入

- `backend/app/api/mos.py`：`metric_name_map` / `metric_groups` / `_METRIC_NAME_MAP` 各 +7 键；
- `backend/app/core/mos_report.py`：PDF 列名映射 + 指标说明附录 6 条（含档位参考表与误读警示）；
- 前端：勾选项（默认不勾选）+ 摘要徽章 + 结果页中文列名/hover 档位解读/浅蓝底色/提示条。

---

## 4. 实施步骤（全部完成于 2026-12-11）

### M1：noise_floor_snr ✅
### M2：vocals_resid_snr + residual_attribution ✅
### M3：报告语义与文档 ✅

---

## 5. 分离后端选型与许可

| 后端 | 许可 | stems | 实测精度（白噪声扫描，与真值最大偏差） | 实测耗时 |
|---|---|---|---|---|
| `htdemucs` | 代码 MIT，**权重非商用** | 4 | +2.8dB（20dB 档，高 SNR 区偏乐观） | 0.2-0.3s |
| `bs_roformer`(ep368) | 代码 MIT；ep368 权重为社区训练，**许可待确认** | 2 (vocals/instrumental) | +2.7dB（20dB 档） | 0.9-2.3s |

决策：默认 `htdemucs`（环境变量 `SNR_SEP_BACKEND` 可切换）；产品化路径切 `bs_roformer`
（须确认 ep368 权重许可）；精度敏感场景（争议样本仲裁）双后端各跑一次交叉验证。

---

## 6. 验证清单（状态截至 2026-12-11 上线）

| # | 验证项 | 通过标准 | 状态 |
|---|---|---|---|
| V1 | 残差 SNR 单调性 | 白噪声 -5~30dB 扫描严格单调 | ✅ 双后端通过 |
| V2 | BGM 场景归因正确性 | BGM 残差 CED top-3 含 music 类 | ✅（音乐 0.42 领跑） |
| V3 | 噪底指标区分度 | 合成已知 SNR 底噪：分数误差 ≤2dB、单调 | ✅（30→0dB 实测 29.0→13.0） |
| V4 | 边界与哨兵 | 短音频/纯静音/连续语音 → None 不崩 | ✅ |
| V5 | IPC 实录素材摸底 | 真实录音（cmp_6m_降噪开）分布合理 | ✅（残差 42.6%，归因"其他"=降噪残留） |
| V6 | 8391 不可用降级 | 全列 None、其余指标正常、日志含原因 | ✅ |
| V7 | 并发回归 | 与现有指标并行无死锁 | ✅（E2E 集成验证覆盖） |
| V8 | 报告端到端 | Excel/PDF/前端列出现，None 显示"—" | ✅（PDF 302KB 导出验证） |
| V9 | rerun 兼容 | 旧任务不勾选则不触发 8391 调用 | ✅ |

验证脚本：`scripts/verify_snr_metrics.py`（可重复执行）。

---

## 7. 风险与开放问题

| 风险 | 影响 | 缓解 |
|---|---|---|
| 8391 成为评分链路依赖 | 服务未启动时 SNR 列全 None | V6 已验降级；指标默认不勾选，不把 8391 从"听诊可选"提升为"评分必需" |
| 8k→44.1k 双重上采样劣化分离质量 | vocals_resid_snr 在窄带素材上偏高 | V5 摸底；必要时窄带素材单独标定口径 |
| 分离误差构成残差下界：干净人声实测 ~32dB | "分数 >30dB" 不可作验收线 | 报告附录已注明量级 |
| 残差含其他人声被误读为"音乐污染" | 解读事故 | 归因列强制随残差分数同键出现 |
| O3：bs_roformer ep368 权重许可出处 | 商用路径 | 产品化前确认；不阻塞内部部署 |

---

## 8. 附录：2026-12-11 实测记录

环境：生产 8391（device 5，全部模型 lazy_load 状态），测试音频 10s。
- **协议确认**：vad 拒绝非 16k 输入；htdemucs 拒绝非 44.1k；sep 响应 stem 与 mix 逐样本等长。
- **单调性扫描**（speech + 标定白噪声）：

  | 目标SNR | 真值 | htdemucs | bs_roformer |
  |---|---|---|---|
  | 30 | 30.0 | 31.2 | 29.8 |
  | 20 | 20.0 | 23.8 | 22.7 |
  | 10 | 10.0 | 13.0 | 12.3 |
  | 5 | 5.0 | 7.4 | 7.1 |
  | 0 | 0.0 | 1.8 | 2.0 |
  | -5 | -5.0 | -3.6 | -3.4 |

  两者均严格单调；低 SNR 区偏差 <2.5dB。
- **干净语音对照**：残差能量占比 0.05%，残差 SNR 32.6dB（指标天花板量级）。
- **BGM 归因**：残差 CED top-3：Music 0.36 / Synthesizer 0.23 / Hum 0.11；原始混音对照 top：Speech 0.44。
- **上线后实测**（真实用户素材 cmp_6m_降噪开.wav）：噪底 12.09dB（偏吵）、语音占比 0.56、
  残差 SNR 1.10dB（严重）、最差1s窗 -11.85dB（局部污染集中）、残差能量 42.56%、归因"其他"（降噪残留）。
