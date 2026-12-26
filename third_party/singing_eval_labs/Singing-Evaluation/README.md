# Pitch/Rhythm Evaluator

这是一个基于 MIDI 的演唱评分工具，用于比较“原唱/标准 MIDI”和一个或多个“翻唱/演唱 MIDI”，输出音高分、节奏分、逐音对齐明细、总览图和分段可视化。


## 文件结构

```text
pitch_rhythm_evaluator/
├── eval.py            # 核心对齐与评分算法
├── report.py          # 逐音报告和可视化生成
├── run.py             # 批量运行入口
├── requirements.txt   # Python 依赖
└── README.md          # 使用说明
```

## 安装依赖

建议使用 Python 3.9 或更新版本。

```bash
pip install -r requirements.txt
```

依赖包括：

- `numpy`
- `pandas`
- `matplotlib`
- `partitura`
- `parangonar`
- `Pillow`

## 快速开始

单个参考 MIDI 对多个翻唱 MIDI：

```bash
python run.py \
  --ref path/to/reference.mid \
  --perf path/to/cover_1.mid path/to/cover_2.mid \
  --outdir path/to/output_dir \
  --case-names cover_1 cover_2
```

如果要清空旧输出后重新运行：

```bash
python run.py \
  --ref path/to/reference.mid \
  --perf path/to/cover_1.mid path/to/cover_2.mid \
  --outdir path/to/output_dir \
  --case-names cover_1 cover_2 \
  --clean
```

参数说明：

- `--ref`：参考 MIDI，也就是原唱或标准旋律。
- `--perf`：一个或多个待评分 MIDI。
- `--outdir`：输出目录。
- `--case-names`：可选，给每个待评分 MIDI 指定输出子目录名。数量必须和 `--perf` 一致。
- `--clean`：可选，运行前删除旧输出目录。

## 输出内容

运行后，输出目录会包含：

```text
output_dir/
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

主要文件含义：

- `scores_summary.csv/json`：所有演唱 MIDI 的汇总分数。
- `summary.json`：单个演唱 MIDI 的分数、配置、事件统计和低置信度配对统计。
- `aligned_events.csv`：最终对齐事件表，是所有报告和可视化的基础。
- `detailed_note_report.csv`：逐音明细表，适合筛选、二次分析或导入表格软件。
- `detailed_report.md`：人可读的 Markdown 报告。
- `*_overview_alignment.png`：全曲总览图，显示上下两行 MIDI 和配对连线。
- `detailed_visualization.html`：分段可视化索引页。
- `detailed_alignment_segments/*.png`：给用户查看的重叠式分段图。

## 可视化说明

### 总览图

总览图用上下两行展示参考 MIDI 和演唱 MIDI，并用连线表示 DTW 配对关系。它适合快速检查全曲是否出现整体错位、大片漏唱或错误配对。

### 分段重叠图

分段图会先用全局起音偏移把演唱 MIDI 平移到参考 MIDI 的时间轴上，再将两条 MIDI 旋律重叠显示：

- 参考 note 使用蓝色。
- 演唱 note 使用橙色。
- 时值不写数字，而是通过横线长度体现。
- 唱准的音只标一个音高，例如 `B3`。
- 没唱准的音标两个音高，例如 `B3/C4`，前者为参考音高，后者为演唱音高。
- 漏唱标为 `x 音高`。
- 多唱标为 `+ 音高`。

## 对齐算法

### 1. MIDI 读取与标准化

算法使用 `partitura.load_performance_midi` 读取 MIDI，并提取 note array。每个音符至少包含：

- `id`
- `onset_sec`
- `duration_sec`
- `pitch`
- `onset_tick`
- `duration_tick`

为了避免极短音符导致时值比例异常，所有音符时值会先裁到最小值：

```text
min_duration_sec = 0.03
```

### 2. 第一音粗对齐

进入 DTW 前，算法先把演唱 MIDI 的第一个音移动到参考 MIDI 第一个音的位置：

```text
first_note_shift_sec = ref_first_onset - perf_first_onset
```

这一步用于消除文件开头留白、导出延迟等粗粒度时间差。

### 3. DualDTW note matching

核心对齐使用 `parangonar.match.DualDTWNoteMatcher`，得到三类基础事件：

- `match`：参考音与演唱音配对。
- `deletion`：参考音没有对应演唱音。
- `insertion`：演唱音没有对应参考音。

配对后会继续区分：

- `match`：MIDI pitch 相同。
- `substitution`：已配对，但 MIDI pitch 不同。

### 4. 局部 deletion/insertion 合并

DTW 有时会把一个“唱错音”拆成 `deletion + insertion`。算法会尝试把时间和时值都比较接近的 deletion/insertion 合并为 substitution。

合并阈值：

```text
merge_onset_tol_sec = 0.75
merge_duration_ratio_tol = 3.00
```

合并代价：

```text
cost =
  0.70 * onset_cost
+ 0.15 * duration_cost
+ 0.15 * pitch_cost
```

### 5. 全局起音偏移校正

录音、MIDI 提取或导出流程可能带来固定延迟。算法会估计一个全局起音偏移，避免把固定延迟误判为节奏能力问题。

估计方式：

1. 取所有 `match/substitution` 配对音。
2. 计算 `onset_error_sec = perf_onset - ref_onset`。
3. 对起音误差做加权中位数，权重为参考音符时值。
4. 将偏移裁剪到：

```text
rhythm_global_offset_max_abs_sec = 0.75
```

节奏评分使用校正后的起音误差：

```text
corrected_onset_error = onset_error_sec - global_offset
```

注意：这里只做常数平移，不做 tempo scaling。如果演唱真的越唱越慢或越唱越快，残余误差仍会保留并扣分。

### 6. 低置信度配对拆分

DTW 为了保持路径连续，偶尔会把时间差很大或音高差很大的两个音硬配成 match/substitution。为避免误导用户，算法会把低置信度配对拆成：

```text
deletion + insertion
```

触发条件：

```text
abs(corrected_onset_error) >= 0.90s
```

或：

```text
abs(pitch_error) >= 4 semitones
and abs(corrected_onset_error) >= 0.50s
```

或：

```text
abs(pitch_error) >= 2 semitones
and abs(corrected_onset_error) >= 0.65s
```

拆分后的事件会保留原配对信息，方便追踪原因。

### 7. 尾部多唱忽略

如果演唱 MIDI 在参考 MIDI 结束后仍有额外音符，且超过：

```text
tail_ignore_after_ref_end_sec = 0.75
```

这些尾部 insertion 会被标记为 `ignore_from_scoring = True`，不参与评分。

## 打分算法

当前版本使用更宽松的评价标准：音高评分的半音容忍度、节奏起音/时值容忍度、局部错配合并范围和低置信度拆分阈值都已上调。这样可以减少轻微跑调、固定延迟、MIDI 提取抖动造成的过度扣分，同时漏唱和明显唱错仍会被记录并扣分。

### 1. 音符权重

每个参考音按时值加权：

```text
weight = max(ref_duration_sec, 0.08) ** 1.0
```

较长音符权重更高，极短音符至少按 `0.08s` 计算。

### 2. 参与评分的事件

- `match`：参与音高分和节奏分。
- `substitution`：参与音高分和节奏分。
- `deletion`：音高分和节奏分都记 0。
- `insertion`：不参与音高分和节奏分，也不额外惩罚。
- `ignore_from_scoring=True`：完全忽略。

### 3. 音高分

音高误差单位是半音：

```text
pitch_error = abs(perf_pitch - ref_pitch)
```

单音音高得分使用高斯型衰减：

```text
pitch_note_score = exp(- (pitch_error / pitch_tau_semitone) ^ 2)
```

当前参数：

```text
pitch_tau_semitone = 3.35
```

这个参数比早期版本更宽松：

- 0 半音误差：约 100 分。
- 1 半音误差：约 91 分。
- 2 半音误差：约 70 分。
- 3 半音误差：约 45 分。

也就是说，轻微跑调会保留较高分，2 半音左右的中等音高误差仍保留约 70 分，较大的音高错误仍会明显扣分。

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
s_onset = 1 / (1 + (onset_error / 0.75) ^ 1.35)
```

时值子分：

```text
s_duration = 1 / (1 + (duration_error / 0.90) ^ 1.35)
```

单音节奏得分：

```text
rhythm_note_score =
  0.80 * s_onset
+ 0.20 * s_duration
```

总节奏分：

```text
rhythm_score = 100 * weighted_average(rhythm_note_score)
```

## 可调参数

主要参数集中在 `eval.py` 的 `EvalConfig` 中：

- `pitch_tau_semitone`：音高评分宽松程度，越大越宽松。
- `rhythm_w_onset`：节奏分中起音误差权重。
- `rhythm_w_duration`：节奏分中时值误差权重。
- `rhythm_global_offset_max_abs_sec`：全局起音偏移最大校正幅度。
- `low_confidence_onset_error_hard_sec`：低置信度配对的硬起音阈值。
- `low_confidence_pitch_error_hard_semitone`：低置信度配对的硬音高阈值。
- `merge_onset_tol_sec`：局部 deletion/insertion 合并的起音容差。
- `tail_ignore_after_ref_end_sec`：尾部额外演唱忽略阈值。

## 注意事项

1. 输入必须是 MIDI 文件。
2. 参考 MIDI 和演唱 MIDI 最好来自同一种 MIDI 提取方法。
3. 如果低置信度拆分数量很多，通常说明 MIDI 提取质量、歌曲段落选择或对齐本身存在问题。
4. 分段可视化只保留必要音高标注；精确时值、起音误差和单音得分请看 `detailed_note_report.csv`。
5. 本工具输出音高分和节奏分，不强制合成总分。如果业务需要总分，可自行加权，例如 `0.6 * pitch_score + 0.4 * rhythm_score`。
