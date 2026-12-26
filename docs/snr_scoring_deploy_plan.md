# SNR 双指标（Demucs-SNR / DFN-SNR）部署计划

> 目标：把 Xing-Audio-DataPipeline 的 stage42（demucs_snr_score）与 stage44（dfn_snr_score）两个质量维度移植到 AudioMOS 平台，成为继 DNSMOS/NISQA/Scoreq/UTMOS/SAM-Judge 之后的第 6/7 个无参考指标。
> 参考源码：[XingChen-AGI/Xing-Audio-DataPipeline](https://github.com/XingChen-AGI/Xing-Audio-DataPipeline)（Apache 2.0，pipelines/stage42_desnr + stage44_dfnsnr），源码分析见本文附录。
> 撰写日期：2026-12-11

---

## 0. 为什么要加这两个指标（动机）

现有 5 个无参考指标全部是**模型回归出的 MOS 类主观分**（"这段音频听起来多好"），缺少**物理可解释的成分分析**（"坏在哪里"）：

| 场景 | 现有指标的表现 | SNR 双指标补什么 |
|---|---|---|
| 对讲录音带 BGM（家人放歌、电视声） | DNSMOS/OVRL 会降但不知道原因 | demucs_snr 直接量化**音乐残留** |
| 风噪/电流声/风扇底噪 | DNSMOS/BAK 覆盖，但单位是 MOS 分 | dfn_snr 给出**分贝**，可与硬件规格阈值直接比对 |
| 主观分与听感不符的争议样本 | 各模型互相矛盾，无法仲裁 | 物理量测量，不受模型训练分布影响 |
| 标注数据筛选（拾音器对比实验的素材预筛） | 只能按主观分粗筛 | 两个正交维度过滤（音乐残留 × 噪声残留） |

定位：**不参与 final_scores 加权**（它不是 MOS 语义），以独立列输出，供报告解读与数据筛选。这与 Xing 管线"分数全给、不替你决定"的设计一致。

---

## 1. 两算法移植分析

### 1.1 demucs_snr_score（stage42）——音乐/背景残留

**原理**：`SNR = 10·log10( P人声 / P残差 )`，残差 = 混合音频 − Demucs 分离出的人声轨道。

**依赖链**：
- HTDemucs 模型权重（MIT，**非商用**——见 §5 许可风险）
- 上游必须先有 Demucs 分离结果（`demucs_path` 指向 stage10 输出）

**源码关键点（移植时需注意）**：
1. **对齐技巧**：`separate_wav_tensor()` 里有一段"假分离"——走完整的 Demucs OLA 分块流水线（前处理→343980 采样点分块→25% 重叠→三角窗加权→逆标准化→44.1k→24kHz 重采样）但**跳过模型推理**，只为让混合音频和人声轨道经历完全一致的数字处理链，保证逐样本对齐后残差才有意义。移植时这段必须原样保留。
2. **逐 segment 切片**：按说话人分段的 start/end 在 24kHz 波形上切片计算。AudioMOS 是整文件评分制（无 diarization），简化为**整段音频一个分数**即可，反而省掉 segment 对齐逻辑。
3. 计算是纯 CPU numpy，瓶颈在 Demucs 推理本身。

### 1.2 dfn_snr_score（stage44）——加性噪声残留

**原理**：DeepFilterNet3 的 SNR 回归头直接输出帧级 SNR 估计，取帧均值。特征走 ERB（人耳临界频带）域。

**依赖链**：
- DeepFilterNet3 ONNX 模型（MIT，**可商用**）
- `df_features` 特征提取器（STFT→ERB 聚合→归一化），管线里自带纯 Python/torch 复刻（`df_features_py.py`），无需安装完整 DeepFilterNet 包

**源码关键点**：
1. ONNX Runtime CPU 推理，很轻量（RTX 4090 机器上单文件毫秒级）
2. 最短段限制 0.49s，AudioMOS 现有音频缓存已预加载 16kHz——**采样率正好匹配**（DFN3 固定 48kHz 输入需确认：管线里 `init_df` 用的采样率参数要核对，见 §4.2 验证项）
3. 输出取 `model.run()[-1]`（张量最后一项是 SNR 头），帧级取 `np.mean`

### 1.3 移植工作量对比

| 项 | demucs_snr | dfn_snr |
|---|---|---|
| 模型获取 | HTDemucs 权重 ~80MB（管线 README 指引下载） | DFN3 ONNX ~几 MB |
| 推理设备 | CPU（torch） | CPU（onnxruntime） |
| 移植代码量 | ~300 行（含对齐流水线） | ~150 行 |
| 上游依赖 | 需先跑人声分离 | 无（独立） |
| 商用许可 | ❌ MIT 非商用 | ✅ MIT |

---

## 2. 目标架构（接入 AudioMOS 现有模式）

```
┌─ mos_calculator.py ────────────────────────────────┐
│ NO_REF_METRICS += ['demucs_snr', 'dfn_snr']        │
│ metric_defaults['demucs_snr'] = {...}              │
│ metric_defaults['dfn_snr'] = {...}                 │
│ compute_all_no_ref(): 新增两个闭包，走共享线程池      │
└────────────┬────────────────────────────────────────┘
             │ self.models['demucs_snr'] / ['dfn_snr']
┌────────────▼───────────── app/algorithms/snr/ ─────┐
│  snr_metrics.py（新）                                │
│    class DemucsSNR:                                 │
│      - load(): HTDemucs 权重 + 对齐流水线参数         │
│      - get_mos(files) -> {'demucs_snr': [...]}      │
│      内部先对人声轨道做缓存（见下）                    │
│    class DfnSNR:                                    │
│      - load(): onnx session + df_features          │
│      - get_mos(files) -> {'dfn_snr': [...]}         │
└─────────────────────────────────────────────────────┘
```

**复用现有机制**（零新机制）：
- 模型加载/闲时释放：`ensure_models_loaded()` 多卡选最闲卡（现有）
- 音频缓存：`preload_audio_cache(files, sr=16000)`——dfn 直接复用；demucs 需要原始采样率，单独读
- 失败兜底：闭包 try/except 返回 0 列表（现有模式）
- 前端勾选/报告列：`metric_name_map` + `metric_groups` + Excel/PDF 报告自动带出

**一个平台特有优化**：AudioMOS 常见用法是"同内容对照"（参考音频 vs 测试音频），demucs_snr 在对照场景可以只对**参考音频**跑一次 Demucs 分离并缓存（按文件哈希），测试音频复用同一条人声轨道时间对齐的残差逻辑——不适用，测试音频混响/丢包已改变混音，残差必须各自算。**放弃此优化**，每文件独立跑 Demucs，接受其推理耗时（4090 上 HTDemucs 约 0.1-0.3× 实时，10 分钟音频约 1-3 分钟，走后台任务队列无感知）。

---

## 3. 实施步骤（按里程碑）

### M1：dfn_snr 移植（1.5 天）——先易后难，打通接入模式

| # | 任务 | 文件 | 说明 |
|---|---|---|---|
| 1.1 | 下载 DFN3 ONNX + 管线参考实现 | `app/algorithms/snr/` | 从 Xing 管线抽 `df_features_py.py`（自包含）+ `dfnsnr_steps.py` 的推理段 |
| 1.2 | 封装 `DfnSNR` 类 | `app/algorithms/snr/dfn_snr.py` | `load()` / `get_mos(files)`，签名对齐现有 `models['dnsmos']` |
| 1.3 | 注册指标 | `app/core/calculator/mos_calculator.py` | `NO_REF_METRICS` + `metric_defaults` + 闭包 |
| 1.4 | 报告接入 | `backend/app/api/mos.py` | `metric_name_map['dfn_snr']='DFN-SNR(dB)'` + `metric_groups` |
| 1.5 | 验证 | scripts/ | 用管线同款音频对比分数一致性（±0.01 dB） |
| 1.6 | 阈值标定（可选） | docs/ | 用现有主观听音试验数据补测 DFN-SNR 与主观 MOS 的 |Pearson r|，若 >0.5 可考虑加入 `METRIC_RELIABILITY`（但注意单位不是 MOS，需先归一化） |

### M2：demucs_snr 移植（3 天）

| # | 任务 | 文件 | 说明 |
|---|---|---|---|
| 2.1 | HTDemucs 权重 + 分离器封装 | `app/algorithms/snr/demucs_snr.py` | 含"假分离对齐流水线"（原样移植 `separate_wav_tensor`），单测：纯人声文件残差能量应 < 1% 信号能量 |
| 2.2 | 组合计算 | 同上 | `get_mos(files)`: 每文件 → 分离人声 → 对齐混合 → 残差 SNR → 一个分数 |
| 2.3 | 性能护栏 | 同上 | 文件 > 10 分钟告警日志；Demucs 放独立线程（现共享池 8 workers，避免单文件长任务饿死其他指标——考虑给 demucs 单独 executor） |
| 2.4 | 注册 + 报告接入 | 同 M1 模式 | `demucs_snr` → 'Demucs-SNR(dB)' |
| 2.5 | 对照验证 | scripts/ | 构造已知配比：clean 人声 + 已知增益 BGM，验证分数随 BGM 增益单调下降；与 Xing 管线分数一致性 |
| 2.6 | 许可决策 | docs/ | 见 §5——商用场景需换 bytesep 后端或获得授权 |

### M3：报告语义与文档（0.5 天）

- 报告中两指标列注释单位（dB，越高越干净）
- `docs/` 补一页说明：两指标互补关系、失真场景矩阵（音乐残留 demucs 抓/噪声残留 dfn 抓/重叠人声 demucs 抓）
- CHANGELOG

**合计约 5 个工作日**（不含 M1.6 标定实验）。

---

## 4. 验证清单

| # | 验证项 | 通过标准 |
|---|---|---|
| V1 | dfn_snr 与 Xing 管线分数一致性 | 同一批音频分数差 ≤ 0.01 dB |
| V2 | demucs_snr 单调性 | BGM 增益 -20dB → 0dB 扫描，分数单调下降 |
| V3 | demucs_snr 纯人声上限 | 无 BGM 干净人声，残差能量占比 < 1%，分数 > 30 dB |
| V4 | 短音频边界 | < 0.49s 文件返回 None/0 且不崩（对齐现有 0 值兜底） |
| V5 | 采样率核对 | DFN3 推理采样率（管线 `init_df` 参数）与平台 16k 缓存的兼容性——若 DFN 要求 48k，加 resample 层 |
| V6 | 并发回归 | 8 worker 共享池下两新指标与现有指标并行，无死锁、显存无泄漏 |
| V7 | 报告端到端 | 前端勾选 → 计算 → Excel/PDF 列出现，空值显示"—" |

---

## 5. 许可风险（重要）

| 组件 | 许可 | 商用判定 |
|---|---|---|
| DeepFilterNet3 | MIT | ✅ 可商用 |
| HTDemucs（demucs 权重） | MIT（代码）+ 权重**非商用条款** | ❌ 产品化需替换 |
| Xing 管线参考代码 | Apache 2.0 | ✅ 移植合法，保留 NOTICE |

**demucs_snr 商用替代路径**（按优先级）：
1. 换 `bytesep` 后端（ResUNet143 子带时域，Apache 2.0 + CC BY 4.0 可商用）——管线本身就是双后端设计，切换成本 1 天
2. 授权 HTDemucs 商用（Meta 方向）
3. 内部测试平台非发布产品 → 非商用条款大概率适用（**需法务确认**，内部质量测评工具是否算"商用"）

当前 AudioMOS 是内部测试平台，M2 先用 HTDemecs 跑通，**产品化前必须走 §5 决策**。

---

## 6. 风险与开放问题

| 风险 | 影响 | 缓解 |
|---|---|---|
| Demucs 对中文对讲窄带（8k 升 16k）音频分离质量未验证 | demucs_snr 失真 | M2.5 验证用例必须包含 IPC 实录素材 |
| DFN3 的 SNR 头在电话窄带语音上的分布漂移 | 阈值不可迁移 | V5 之外补一轮 IPC 素材分布摸底，再定筛选阈值 |
| 丢包类失真（round2 实验素材）两指标都不敏感 | 覆盖不了丢包场景 | 明确文档定位：SNR 双指标测"环境残留"，丢包失真仍靠 WER/DNSMOS；不承诺全场景 |
| 8 worker 池被 Demucs 长任务占满 | 其他指标延迟 | demucs_snr 用独立 executor（M2.3） |

---

## 附录 A：源码分析备忘（移植时的关键参考）

### stage42_demucs SNR 核心公式
```python
def _cal_snr(self, label, est):
    # label = 人声轨道（Demucs 分离），est = 混合音频（同链路处理后）
    y = 10.0 * np.log10(np.sum(label**2) / (np.sum((est - label)**2) + EPS) + EPS)
```

### 对齐流水线常量
```python
_SEGMENT_LENGTH = 343980   # HTDemucs 感受野
_OVERLAP = 0.25            # 块重叠
_TRANSITION_POWER = 1.0    # 三角窗幂次
# 采样率路径：44.1kHz 输入 → 分离/透传 → 重采样 24kHz → 单声道均值
```

### stage44 DFN SNR 推理
```python
spec, feat_erb, feat_spec = df_features(seg_wav, df_state, 96)
inputs = {"feat_erb": feat_erb.numpy(), "feat_spec": feat_spec.transpose(1,4).squeeze(4).numpy()}
score = np.mean(onnx_session.run(None, inputs)[-1])   # 输出张量最后一项 = SNR 回归头
```

### 平台接入点速查
- 指标注册：`app/core/calculator/mos_calculator.py:770`（NO_REF_METRICS）、`compute_all_no_ref()`（闭包工厂模式）
- 报告映射：`backend/app/api/mos.py:713`（metric_name_map）、`:738`（metric_groups）
- 默认勾选：`backend/app/api/mos.py:896`（selected_metrics 默认列表）
- 可靠度加权：`app/core/calculator/mos_calculator.py` METRIC_RELIABILITY 表（本计划暂不接入）
