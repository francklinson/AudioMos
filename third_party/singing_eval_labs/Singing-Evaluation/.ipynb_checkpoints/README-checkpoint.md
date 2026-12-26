# DTW v4 Pitch/Rhythm Evaluator

这个文件夹封装了当前项目使用的 MIDI 演唱评分流程：音符对齐、音高评分、节奏评分、低置信度配对后处理、逐音报告、总览图和重叠式分段可视化。

推荐放置路径：

```bash
/root/byd_pitch/dtw_v4_pitch_rhythm_evaluator
```

## 文件说明

```text
dtw_v4_pitch_rhythm_evaluator/
├── dtw_v4_loose_tau050.py           # 核心对齐与评分算法
├── generate_detailed_dtw_report.py  # 逐音报告与重叠式分段可视化
├── run_dtw_scoring.py               # 一键运行入口
├── requirements.txt                 # Python 依赖列表
└── README.md                        # 本说明文档
```

## 环境依赖

远程机器上当前可用环境是：

```bash
/root/miniconda3/envs/ros/bin/python
```

该环境已经具备本工具需要的依赖。若在新环境安装，依赖见 `requirements.txt`：

```bash
pip install -r requirements.txt
```

## 快速使用

进入工具目录：

```bash
cd /root/byd_pitch/dtw_v4_pitch_rhythm_evaluator
```

运行一个原唱 MIDI 对两个翻唱 MIDI 的评分：

```bash
/root/miniconda3/envs/ros/bin/python run_dtw_scoring.py \
  --ref /root/byd_pitch/test/ry_test/ry_org_60s_rosvot.mid \
  --perf /root/byd_pitch/test/ry_test/ry_cover_1_60s_rosvot.mid /root/byd_pitch/test/ry_test/ry_cover_2_60s_rosvot.mid \
  --outdir /root/byd_pitch/test/ry_test_packaged \
  --case-names ry_cover_1 ry_cover_2
```

如果希望清空旧输出后重跑，加 `--clean`：

```bash
/root/miniconda3/envs/ros/bin/python run_dtw_scoring.py \
  --ref REF.mid \
  --perf COVER_1.mid COVER_2.mid \
  --outdir OUTPUT_DIR \
  --clean
```

## 输出结构

假设输出目录是 `OUTPUT_DIR`，每个翻唱会有一个子目录：

```text
OUTPUT_DIR/
├── README.md
├── scores_summary.csv
├── scores_summary.json
├── cover_1/
│   ├── summary.json
│   ├── aligned_events.csv
│   ├── detailed_note_report.csv
│   ├── detailed_report.md
│   ├── detailed_visualization.html
│   ├── cover_1_overview_alignment.png
│   └── detailed_alignment_segments/
│       ├── detailed_alignment_segment_01.png
│       └── ...
└── cover_2/
    └── ...
```

核心输出含义：

- `summary.json`：单个翻唱的总分、配置、事件统计、低置信度拆分统计。
- `aligned_events.csv`：算法最终使用的逐事件对齐结果。
- `detailed_note_report.csv`：用户可筛选的逐音明细表。
- `detailed_report.md`：人可读逐音报告。
- `*_overview_alignment.png`：上下两行的全曲总览图。
- `detailed_visualization.html`：分段可视化索引。
- `detailed_alignment_segments/*.png`：给用户看的重叠式分段图。

## 可视化说明

### 总览图

`*_overview_alignment.png` 用上下两行显示原唱和翻唱的 MIDI 音符，并用连线表示 DTW 配对关系。它适合快速看全曲对齐走势。

### 用户分段图

`detailed_alignment_segments/*.png` 是更适合用户查看的图：

- 先用全局起音偏移把翻唱 MIDI 平移到原唱时间轴。
- 原唱 note 用蓝色。
- 翻唱 note 用橙色。
- 时值不写数字，用横线长度表达。
- 唱准的音只标一个音高，例如 `B3`。
- 没唱准的音标两个音高，例如 `B3/C4`，前者为原唱，后者为翻唱。
- 漏唱标为 `x 音高`。
- 多唱标为 `+ 音高`。

这样可以尽量减少文字，只保留用户判断准不准所需的信息。

## 对齐算法详解

### 1. MIDI 读取与音符标准化

算法使用 `partitura.load_performance_midi` 读取原唱 MIDI 和翻唱 MIDI，并转换为 note array。每个音符至少包含：

- `id`
- `onset_sec`
- `duration_sec`
- `pitch`
- `onset_tick`
- `duration_tick`

为了避免极短音符导致时值比例异常，算法把所有音符时值裁到最小值：

```text
min_duration_sec = 0.03
```

### 2. 第一音强制对齐

在进入 DTW 前，算法先把翻唱 MIDI 的第一个音移动到和原唱第一个音一致：

```text
first_note_shift_sec = ref_first_onset - perf_first_onset
```

这个步骤是粗粒度对齐，用来消除文件起点差异。

### 3. Parangonar DualDTW 粗对齐

核心匹配使用：

```python
DualDTWNoteMatcher()
```

它会输出三类基础标签：

- `match`：原唱音与翻唱音配对。
- `deletion`：原唱音没有对应翻唱音。
- `insertion`：翻唱音没有对应原唱音。

算法随后把配对音进一步分成：

- `match`：MIDI pitch 相同。
- `substitution`：已配对，但 MIDI pitch 不同。

### 4. 局部 deletion + insertion 合并

DTW 有时会把一个相近但音高不同的音拆成 `deletion + insertion`。为了更符合“唱错音”的解释，算法会尝试把局部相近的 deletion 和 insertion 合并为 substitution。

合并条件：

```text
merge_onset_tol_sec = 0.5
merge_duration_ratio_tol = 2.50
```

合并代价：

```text
cost =
  0.70 * onset_cost
+ 0.15 * duration_cost
+ 0.15 * pitch_cost
```

其中：

- `onset_cost = onset_error / merge_onset_tol_sec`
- `duration_cost = abs(log(ref_duration / perf_duration))`
- `pitch_cost = abs(perf_pitch - ref_pitch) / 12`

### 5. 全局起音偏移校正

歌唱评分中，录音或 MIDI 提取常会产生固定延迟。为了不把固定延迟当成节奏能力问题，算法估计一个全局起音偏移。

估计方法：

1. 取所有 `match/substitution` 配对音。
2. 对它们的 `onset_error_sec = perf_onset - ref_onset` 做加权中位数。
3. 权重使用原唱音符时值。
4. 校正幅度裁剪在：

```text
rhythm_global_offset_max_abs_sec = 0.50
```

校正后的节奏起音误差：

```text
corrected_onset_error = onset_error_sec - global_offset
```

注意：这里只做常数平移，不做 tempo scaling。因此如果一个人真的越唱越慢或越唱越快，残余误差仍会保留并扣分。

### 6. 低置信度配对拆分

DTW 为了保持路径连续，有时会把时间差很大或音高差很大的两个音硬配成 match/substitution。为了避免报告误导用户，算法会把低置信度配对拆成：

```text
deletion + insertion
```

触发条件：

```text
corrected_onset_error_abs >= 0.65s
```

或：

```text
pitch_error_abs >= 3 st
and corrected_onset_error_abs >= 0.35s
```

或：

```text
pitch_error_abs >= 1 st
and corrected_onset_error_abs >= 0.45s
```

拆分后，原来的配对信息会保存在这些列里：

- `alignment_confidence`
- `low_confidence_reason`
- `split_from_event_type`
- `split_pair_ref_id`
- `split_pair_performance_id`
- `split_pair_pitch_error_semitone`
- `split_pair_onset_error_sec`
- `split_pair_duration_log_error`

### 7. 尾部多唱忽略

如果翻唱在原唱结束后还有额外音符，且超过阈值：

```text
tail_ignore_after_ref_end_sec = 0.50
```

这些尾部 insertion 会标记为 `ignore_from_scoring = True`，不参与评分。

## 打分算法详解

### 1. 音符权重

每个原唱音符按时值加权：

```text
weight = max(ref_duration_sec, 0.08) ** 1.0
```

也就是说较长音符权重更高，极短音符至少按 `0.08s` 计算。

### 2. 哪些事件参与评分

- `match`：参与音高分和节奏分。
- `substitution`：参与音高分和节奏分。
- `deletion`：音高分和节奏分都记 0。
- `insertion`：不参与音高分和节奏分，也不额外惩罚。
- `ignore_from_scoring=True`：完全忽略。

这里的设计是假设多唱的短杂音不应强行拉低主旋律评分；但漏唱原唱音符会明确扣分。

### 3. 音高分

音高误差单位是半音：

```text
pitch_error = abs(perf_pitch - ref_pitch)
```

单音音高得分：

```text
pitch_note_score = exp(- (pitch_error / 0.65) ^ 2)
```

特点：

- 完全唱准得分接近 1。
- 误差 1 个半音会明显扣分。
- 大音高误差会快速接近 0。

总音高分：

```text
pitch_score = 100 * weighted_average(pitch_note_score)
```

### 4. 节奏分

节奏分由起音误差和时值误差组成。

起音误差：

```text
onset_error = abs(corrected_onset_error)
```

时值误差：

```text
duration_error = abs(log(ref_duration / perf_duration))
```

起音子分：

```text
s_onset = 1 / (1 + (onset_error / 0.50) ^ 1.50)
```

时值子分：

```text
s_duration = 1 / (1 + (duration_error / 0.60) ^ 1.50)
```

单音节奏得分：

```text
rhythm_note_score =
  0.80 * s_onset
+ 0.20 * s_duration
```

这版算法提高了起音权重，因为听感上起音通常比音符时值更影响“节奏准不准”。

总节奏分：

```text
rhythm_score = 100 * weighted_average(rhythm_note_score)
```

### 5. 总分解释

当前工具分别输出：

- `pitch_score`：音高准确度。
- `rhythm_score`：节奏准确度。

没有强行合成一个总分。业务侧如果需要总分，可以按需求加权，例如：

```text
final_score = 0.6 * pitch_score + 0.4 * rhythm_score
```

## 参数位置

所有主要参数都集中在 `dtw_v4_loose_tau050.py` 的 `EvalConfig` 中：

```python
@dataclass
class EvalConfig:
    ...
```

常调参数包括：

- `rhythm_w_onset`
- `rhythm_w_duration`
- `rhythm_global_offset_max_abs_sec`
- `low_confidence_onset_error_hard_sec`
- `low_confidence_pitch_error_hard_semitone`
- `merge_onset_tol_sec`
- `merge_duration_ratio_tol`
- `tail_ignore_after_ref_end_sec`

## 注意事项

1. 输入必须是 MIDI，不是 WAV。
2. 原唱和翻唱最好来自同一种 MIDI 提取方法，否则音符密度差异可能影响对齐。
3. 全局 offset 只消除固定延迟，不修正整体速度变慢或变快。
4. 分段可视化中的时值由横线长度表示，不再写数字；精确数值请看 `detailed_note_report.csv`。
5. 如果某个结果出现大量低置信度拆分，说明 MIDI 提取质量或旋律对齐本身可能存在明显问题。
