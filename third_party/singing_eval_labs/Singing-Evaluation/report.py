#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import ConnectionPatch


PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def is_missing(value: Any) -> bool:
    return pd.isna(value)


def fmt(value: Any, digits: int = 3) -> str:
    if is_missing(value):
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def pitch_name(value: Any) -> str:
    if is_missing(value):
        return ""
    midi = int(round(float(value)))
    return f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}"


def pitch_label(value: Any) -> str:
    if is_missing(value):
        return ""
    return f"{pitch_name(value)}({int(round(float(value)))})"


def signed(value: Any, digits: int = 3, suffix: str = "") -> str:
    if is_missing(value):
        return ""
    number = float(value)
    return f"{number:+.{digits}f}{suffix}"


def event_type_cn(row: pd.Series) -> str:
    event_type = str(row.get("event_type", ""))
    is_low_confidence_split = str(row.get("alignment_confidence", "")) == "low_confidence_split"
    if event_type == "match":
        if bool(row.get("same_pitch", False)):
            return "唱准"
        return "音高不同"
    if event_type == "substitution":
        return "音高不同"
    if event_type == "deletion":
        return "低置信度拆分-漏唱" if is_low_confidence_split else "漏唱"
    if event_type == "insertion":
        return "低置信度拆分-多唱" if is_low_confidence_split else "多唱"
    return event_type


def event_color(row: pd.Series) -> str:
    event_type = str(row.get("event_type", ""))
    if bool(row.get("ignore_from_scoring", False)):
        return "#8a8f98"
    if event_type == "match" and bool(row.get("same_pitch", False)):
        return "#17803b"
    if event_type == "substitution":
        err = abs(float(row.get("pitch_error_semitone", 0.0)))
        return "#d97706" if err <= 1.0 else "#dc2626"
    if event_type == "deletion":
        return "#dc2626"
    if event_type == "insertion":
        return "#7c3aed"
    return "#334155"


def duration_diff(row: pd.Series) -> float:
    if is_missing(row.get("ref_duration_sec")) or is_missing(row.get("performance_duration_sec")):
        return float("nan")
    return float(row["performance_duration_sec"]) - float(row["ref_duration_sec"])


def duration_ratio(row: pd.Series) -> float:
    if is_missing(row.get("ref_duration_sec")) or is_missing(row.get("performance_duration_sec")):
        return float("nan")
    ref = float(row["ref_duration_sec"])
    if ref == 0:
        return float("nan")
    return float(row["performance_duration_sec"]) / ref


def make_detailed_rows(events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for idx, row in events.iterrows():
        diff_sec = duration_diff(row)
        ratio = duration_ratio(row)
        rows.append(
            {
                "event_index": idx + 1,
                "event_type": row.get("event_type", ""),
                "event_type_cn": event_type_cn(row),
                "alignment_confidence": row.get("alignment_confidence", ""),
                "low_confidence_reason": row.get("low_confidence_reason", ""),
                "split_from_event_type": row.get("split_from_event_type", ""),
                "split_pair_ref_id": row.get("split_pair_ref_id", ""),
                "split_pair_performance_id": row.get("split_pair_performance_id", ""),
                "split_pair_pitch_error_semitone": row.get("split_pair_pitch_error_semitone", ""),
                "split_pair_onset_error_sec": row.get("split_pair_onset_error_sec", ""),
                "split_pair_duration_log_error": row.get("split_pair_duration_log_error", ""),
                "same_pitch": row.get("same_pitch", ""),
                "ref_note_id": row.get("ref_id", ""),
                "ref_onset_sec": row.get("ref_onset_sec", ""),
                "ref_pitch_midi": row.get("ref_pitch", ""),
                "ref_pitch_name": pitch_name(row.get("ref_pitch")),
                "ref_duration_sec": row.get("ref_duration_sec", ""),
                "cover_note_id": row.get("performance_id", ""),
                "cover_onset_sec": row.get("performance_onset_sec", ""),
                "cover_pitch_midi": row.get("performance_pitch", ""),
                "cover_pitch_name": pitch_name(row.get("performance_pitch")),
                "cover_duration_sec": row.get("performance_duration_sec", ""),
                "pitch_error_semitone": row.get("pitch_error_semitone", ""),
                "onset_error_raw_sec": row.get("onset_error_sec", ""),
                "onset_error_corrected_sec": row.get("rhythm_onset_error_corrected_sec", row.get("onset_error_sec", "")),
                "duration_diff_sec": diff_sec,
                "duration_ratio_cover_over_ref": ratio,
                "duration_log_error": row.get("duration_log_error", ""),
                "rhythm_note_score_0_100": float(row["rhythm_note_score"]) * 100.0
                if not is_missing(row.get("rhythm_note_score"))
                else "",
                "rhythm_note_weight": row.get("rhythm_note_weight", ""),
                "ignore_from_scoring": row.get("ignore_from_scoring", ""),
            }
        )
    return pd.DataFrame(rows)


def note_records(events: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if prefix == "ref":
        cols = ["ref_id", "ref_onset_sec", "ref_duration_sec", "ref_pitch", "event_type", "same_pitch"]
        out = events[pd.notna(events["ref_id"])][cols].drop_duplicates("ref_id").copy()
        out = out.rename(columns={"ref_id": "id", "ref_onset_sec": "onset", "ref_duration_sec": "duration", "ref_pitch": "pitch"})
    else:
        cols = ["performance_id", "performance_onset_sec", "performance_duration_sec", "performance_pitch", "event_type", "same_pitch"]
        out = events[pd.notna(events["performance_id"])][cols].drop_duplicates("performance_id").copy()
        out = out.rename(
            columns={
                "performance_id": "id",
                "performance_onset_sec": "onset",
                "performance_duration_sec": "duration",
                "performance_pitch": "pitch",
            }
        )
    out["offset"] = out["onset"].astype(float) + out["duration"].astype(float)
    return out.sort_values(["onset", "pitch"]).reset_index(drop=True)


def draw_notes(ax, notes: pd.DataFrame, start: float, end: float, *, is_ref: bool) -> None:
    for i, row in notes.iterrows():
        onset = max(float(row["onset"]), start)
        offset = min(float(row["offset"]), end)
        pitch = float(row["pitch"])
        if offset <= start or onset >= end:
            continue
        event_type = str(row.get("event_type", ""))
        if is_ref:
            color = "#dc2626" if event_type == "deletion" else "#2563eb"
        else:
            fake = pd.Series(row)
            color = event_color(fake)
        ax.plot([onset, offset], [pitch, pitch], color=color, linewidth=4.2, solid_capstyle="butt", zorder=3)
        label_y = pitch + (0.45 if i % 2 == 0 else -0.75)
        label = f"{pitch_label(pitch)}\n{float(row['duration']):.2f}s"
        ax.text(
            (onset + offset) / 2.0,
            label_y,
            label,
            ha="center",
            va="center",
            fontsize=6,
            color="#111827",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": color, "lw": 0.45, "alpha": 0.86},
            clip_on=True,
            zorder=5,
        )


def row_in_window(row: pd.Series, start: float, end: float) -> bool:
    spans: list[tuple[float, float]] = []
    if not is_missing(row.get("ref_onset_sec")):
        spans.append((float(row["ref_onset_sec"]), float(row["ref_onset_sec"]) + float(row["ref_duration_sec"])))
    if not is_missing(row.get("performance_onset_sec")):
        spans.append((float(row["performance_onset_sec"]), float(row["performance_onset_sec"]) + float(row["performance_duration_sec"])))
    return any(span_start < end and span_end > start for span_start, span_end in spans)


def annotate_events(fig, ref_ax, perf_ax, events: pd.DataFrame, start: float, end: float) -> None:
    shown = events[events.apply(lambda row: row_in_window(row, start, end), axis=1)].copy()
    paired = shown[shown["event_type"].isin(["match", "substitution"]) & pd.notna(shown["ref_id"]) & pd.notna(shown["performance_id"])]
    for i, row in paired.iterrows():
        ref_center = float(row["ref_onset_sec"]) + 0.5 * float(row["ref_duration_sec"])
        perf_center = float(row["performance_onset_sec"]) + 0.5 * float(row["performance_duration_sec"])
        if not (start <= min(ref_center, perf_center) <= end or start <= max(ref_center, perf_center) <= end):
            continue
        color = event_color(row)
        connector = ConnectionPatch(
            xyA=(ref_center, float(row["ref_pitch"])),
            xyB=(perf_center, float(row["performance_pitch"])),
            coordsA="data",
            coordsB="data",
            axesA=ref_ax,
            axesB=perf_ax,
            color=color,
            linewidth=0.7,
            alpha=0.55,
            zorder=1,
        )
        fig.add_artist(connector)
        pitch_error = row.get("pitch_error_semitone", np.nan)
        onset_error = row.get("rhythm_onset_error_corrected_sec", row.get("onset_error_sec", np.nan))
        dur_delta = duration_diff(row)
        text = f"dp {signed(pitch_error, 0, 'st')}\ndt {signed(onset_error, 2, 's')} dd {signed(dur_delta, 2, 's')}"
        label_y = float(row["performance_pitch"]) + (-1.15 if i % 2 else 1.15)
        perf_ax.text(
            perf_center,
            label_y,
            text,
            ha="center",
            va="center",
            fontsize=5.4,
            color=color,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": color, "lw": 0.45, "alpha": 0.78},
            clip_on=True,
            zorder=6,
        )

    deletions = shown[shown["event_type"] == "deletion"]
    for _, row in deletions.iterrows():
        if is_missing(row.get("ref_onset_sec")):
            continue
        center = float(row["ref_onset_sec"]) + 0.5 * float(row["ref_duration_sec"])
        ref_ax.text(center, float(row["ref_pitch"]) + 1.1, "missing", color="#dc2626", fontsize=6, ha="center", va="center")

    insertions = shown[shown["event_type"] == "insertion"]
    for _, row in insertions.iterrows():
        if is_missing(row.get("performance_onset_sec")):
            continue
        center = float(row["performance_onset_sec"]) + 0.5 * float(row["performance_duration_sec"])
        perf_ax.text(center, float(row["performance_pitch"]) + 1.1, "extra", color="#7c3aed", fontsize=6, ha="center", va="center")


def segment_bounds(events: pd.DataFrame) -> list[tuple[float, float]]:
    starts: list[float] = []
    ends: list[float] = []
    for onset_col, dur_col in [("ref_onset_sec", "ref_duration_sec"), ("performance_onset_sec", "performance_duration_sec")]:
        mask = pd.notna(events[onset_col]) & pd.notna(events[dur_col])
        starts.extend(events.loc[mask, onset_col].astype(float).tolist())
        ends.extend((events.loc[mask, onset_col].astype(float) + events.loc[mask, dur_col].astype(float)).tolist())
    if not starts:
        return []
    start = math.floor(min(starts))
    end = math.ceil(max(ends))
    duration = max(end - start, 1.0)
    note_count = max(len(events), 1)
    density = note_count / duration
    target_notes = 34.0
    seg_len = target_notes / max(density, 0.1)
    seg_len = min(max(seg_len, 8.0), 18.0)
    n_segments = max(1, math.ceil(duration / seg_len))
    seg_len = duration / n_segments
    return [(start + i * seg_len, min(end, start + (i + 1) * seg_len)) for i in range(n_segments)]


def shift_performance_time_for_visualization(events: pd.DataFrame, summary: dict[str, Any]) -> pd.DataFrame:
    out = events.copy()
    offset = float(summary.get("rhythm_global_onset_offset_sec", 0.0))
    mask = pd.notna(out["performance_onset_sec"])
    out.loc[mask, "performance_onset_sec"] = out.loc[mask, "performance_onset_sec"].astype(float) - offset
    return out


def draw_overlay_notes(ax, notes: pd.DataFrame, start: float, end: float, *, source: str) -> None:
    if source == "ref":
        color = "#2563eb"
        y_shift = 0.10
        zorder = 3
    else:
        color = "#f97316"
        y_shift = -0.10
        zorder = 4

    for _, row in notes.iterrows():
        onset = max(float(row["onset"]), start)
        offset = min(float(row["offset"]), end)
        if offset <= start or onset >= end:
            continue
        pitch = float(row["pitch"]) + y_shift
        ax.plot(
            [onset, offset],
            [pitch, pitch],
            color=color,
            linewidth=5.2,
            alpha=0.82,
            solid_capstyle="butt",
            zorder=zorder,
        )


def annotate_overlay_events(ax, events: pd.DataFrame, start: float, end: float) -> None:
    shown = events[events.apply(lambda row: row_in_window(row, start, end), axis=1)].copy()

    paired = shown[
        shown["event_type"].isin(["match", "substitution"])
        & pd.notna(shown["ref_id"])
        & pd.notna(shown["performance_id"])
    ]
    for i, row in paired.iterrows():
        ref_center = float(row["ref_onset_sec"]) + 0.5 * float(row["ref_duration_sec"])
        perf_center = float(row["performance_onset_sec"]) + 0.5 * float(row["performance_duration_sec"])
        label_x = 0.5 * (ref_center + perf_center)
        if label_x < start or label_x > end:
            continue

        ref_pitch = float(row["ref_pitch"])
        perf_pitch = float(row["performance_pitch"])
        same_pitch = bool(row.get("same_pitch", False))
        if same_pitch:
            text = pitch_name(ref_pitch)
            color = "#15803d"
            label_y = ref_pitch + 0.70
        else:
            text = f"{pitch_name(ref_pitch)}/{pitch_name(perf_pitch)}"
            color = "#dc2626"
            label_y = max(ref_pitch, perf_pitch) + 0.85

        ax.text(
            label_x,
            label_y,
            text,
            ha="center",
            va="center",
            fontsize=6.2,
            color=color,
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": color, "lw": 0.45, "alpha": 0.82},
            clip_on=True,
            zorder=8,
        )

    deletions = shown[shown["event_type"] == "deletion"]
    for _, row in deletions.iterrows():
        if is_missing(row.get("ref_onset_sec")):
            continue
        center = float(row["ref_onset_sec"]) + 0.5 * float(row["ref_duration_sec"])
        if not start <= center <= end:
            continue
        ax.text(
            center,
            float(row["ref_pitch"]) + 0.75,
            f"x {pitch_name(row['ref_pitch'])}",
            color="#dc2626",
            fontsize=6.0,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "#dc2626", "lw": 0.4, "alpha": 0.78},
            clip_on=True,
            zorder=8,
        )

    insertions = shown[shown["event_type"] == "insertion"]
    for _, row in insertions.iterrows():
        if is_missing(row.get("performance_onset_sec")):
            continue
        center = float(row["performance_onset_sec"]) + 0.5 * float(row["performance_duration_sec"])
        if not start <= center <= end:
            continue
        ax.text(
            center,
            float(row["performance_pitch"]) - 0.85,
            f"+ {pitch_name(row['performance_pitch'])}",
            color="#7c3aed",
            fontsize=6.0,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "#7c3aed", "lw": 0.4, "alpha": 0.78},
            clip_on=True,
            zorder=8,
        )


def plot_segments(events: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> list[Path]:
    segment_dir = out_dir / "detailed_alignment_segments"
    if segment_dir.exists():
        shutil.rmtree(segment_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)

    visual_events = shift_performance_time_for_visualization(events, summary)
    ref_notes = note_records(visual_events, "ref")
    perf_notes = note_records(visual_events, "perf")
    all_pitches = pd.concat([ref_notes["pitch"], perf_notes["pitch"]], ignore_index=True).dropna().astype(float)
    global_low = float(all_pitches.min() - 3) if len(all_pitches) else 40.0
    global_high = float(all_pitches.max() + 3) if len(all_pitches) else 80.0
    image_paths: list[Path] = []

    bounds = segment_bounds(visual_events)
    for idx, (start, end) in enumerate(bounds, start=1):
        seg_ref = ref_notes[(ref_notes["onset"] < end) & (ref_notes["offset"] > start)]
        seg_perf = perf_notes[(perf_notes["onset"] < end) & (perf_notes["offset"] > start)]
        seg_pitches = pd.concat([seg_ref["pitch"], seg_perf["pitch"]], ignore_index=True).dropna().astype(float)
        if len(seg_pitches):
            low = max(global_low, float(seg_pitches.min() - 4))
            high = min(global_high, float(seg_pitches.max() + 4))
        else:
            low, high = global_low, global_high

        width = min(max((end - start) * 1.55, 15.0), 28.0)
        fig, ax = plt.subplots(1, 1, figsize=(width, 5.8), dpi=190)

        draw_overlay_notes(ax, seg_ref, start, end, source="ref")
        draw_overlay_notes(ax, seg_perf, start, end, source="perf")
        annotate_overlay_events(ax, visual_events, start, end)

        ax.set_ylim(low, high)
        ax.set_xlim(start, end)
        ax.set_ylabel("MIDI pitch")
        ax.set_xlabel("Aligned time")
        ax.grid(True, axis="x", alpha=0.22)
        ax.grid(True, axis="y", alpha=0.14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)

        ax.plot([], [], color="#2563eb", linewidth=5.2, label="Original")
        ax.plot([], [], color="#f97316", linewidth=5.2, label="Cover")
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_title(f"Segment {idx}/{len(bounds)}", fontsize=11, loc="left", pad=8)
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.12, top=0.92)

        path = segment_dir / f"detailed_alignment_segment_{idx:02d}.png"
        fig.savefig(path)
        plt.close(fig)
        image_paths.append(path)
    return image_paths


def write_markdown(report: pd.DataFrame, summary: dict[str, Any], out_dir: Path, image_paths: list[Path]) -> Path:
    path = out_dir / "detailed_report.md"
    lines: list[str] = []
    lines.append("# DTW detailed report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Reference MIDI: `{summary.get('ref_midi', '')}`")
    lines.append(f"- Cover MIDI: `{summary.get('performance_midi', '')}`")
    lines.append(f"- Pitch score: `{float(summary.get('pitch_score', 0.0)):.2f}`")
    lines.append(f"- Rhythm score: `{float(summary.get('rhythm_score', 0.0)):.2f}`")
    lines.append(f"- First-note shift: `{float(summary.get('first_note_shift_sec', 0.0)):+.4f}s`")
    lines.append(f"- Global rhythm onset offset: `{float(summary.get('rhythm_global_onset_offset_sec', 0.0)):+.4f}s`")
    lines.append(f"- Events: `{summary.get('n_events', '')}`, scored: `{summary.get('n_scored_events', '')}`, ignored: `{summary.get('n_ignored_events', '')}`")
    postprocess = summary.get("alignment_postprocess", {})
    if postprocess:
        lines.append(f"- Low-confidence splits: `{postprocess.get('n_low_confidence_splits', 0)}`")
        reasons = postprocess.get("low_confidence_reasons", {})
        for reason, count in reasons.items():
            lines.append(f"  - `{reason}`: `{count}`")
    lines.append("")
    lines.append("## Outputs")
    lines.append("")
    lines.append("- Overview visualization: generated by `run.py` as `*_overview_alignment.png`")
    lines.append("- Full note table: `detailed_note_report.csv`")
    lines.append("- Detailed visualization index: `detailed_visualization.html`")
    lines.append("- Detailed segment images:")
    for image_path in image_paths:
        lines.append(f"  - `{image_path.relative_to(out_dir)}`")
    lines.append("")
    lines.append("## Legend")
    lines.append("")
    lines.append("- `唱准`: pitch is the same as the reference note.")
    lines.append("- `音高不同`: aligned note exists, but pitch differs; `音高差` is in semitones, positive means the cover is higher.")
    lines.append("- `漏唱`: reference note has no aligned cover note.")
    lines.append("- `多唱`: cover note has no aligned reference note.")
    lines.append("- `低置信度拆分`: the original DTW pair had weak timing/pitch confidence and was split into missing + extra notes.")
    lines.append("- `校正后起音差`: onset difference after global offset correction; positive means later than reference.")
    lines.append("- `时值差`: cover duration minus reference duration; positive means longer than reference.")
    lines.append("")
    lines.append("## Per-note Details")
    lines.append("")
    headers = [
        "序号",
        "类型",
        "对齐置信度",
        "低置信度原因",
        "原唱起音",
        "原唱音高",
        "原唱时值",
        "翻唱起音",
        "翻唱音高",
        "翻唱时值",
        "音高差",
        "校正后起音差",
        "时值差",
        "时值比例",
        "单音节奏分",
    ]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for _, row in report.iterrows():
        values = [
            str(row["event_index"]),
            str(row["event_type_cn"]),
            str(row["alignment_confidence"]) if not is_missing(row["alignment_confidence"]) else "",
            str(row["low_confidence_reason"]) if not is_missing(row["low_confidence_reason"]) else "",
            fmt(row["ref_onset_sec"], 3),
            f"{row['ref_pitch_name']}({fmt(row['ref_pitch_midi'], 0)})" if not is_missing(row["ref_pitch_midi"]) else "",
            fmt(row["ref_duration_sec"], 3),
            fmt(row["cover_onset_sec"], 3),
            f"{row['cover_pitch_name']}({fmt(row['cover_pitch_midi'], 0)})" if not is_missing(row["cover_pitch_midi"]) else "",
            fmt(row["cover_duration_sec"], 3),
            signed(row["pitch_error_semitone"], 0, "st"),
            signed(row["onset_error_corrected_sec"], 3, "s"),
            signed(row["duration_diff_sec"], 3, "s"),
            fmt(row["duration_ratio_cover_over_ref"], 2),
            fmt(row["rhythm_note_score_0_100"], 1),
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_html(summary: dict[str, Any], out_dir: Path, image_paths: list[Path]) -> Path:
    path = out_dir / "detailed_visualization.html"
    ref_name = Path(str(summary.get("ref_midi", ""))).stem
    perf_name = Path(str(summary.get("performance_midi", ""))).stem
    page_title = f"{perf_name} vs {ref_name}" if ref_name or perf_name else out_dir.name
    parts = [
        "<!doctype html>",
        "<html><head><meta charset='utf-8'>",
        f"<title>{html.escape(page_title)}</title>",
        "<style>",
        "body{font-family:Arial,Helvetica,sans-serif;margin:24px;background:#f8fafc;color:#111827}",
        "h1{font-size:22px;margin:0 0 8px}",
        ".summary{margin:0 0 18px;color:#334155}",
        ".segment{margin:24px 0;padding:14px;background:white;border:1px solid #dbe3ef;border-radius:8px}",
        ".segment h2{font-size:16px;margin:0 0 10px}",
        "img{width:100%;height:auto;display:block}",
        "a{color:#1d4ed8}",
        "</style></head><body>",
        f"<h1>{html.escape(page_title)}</h1>",
        "<div class='summary'>",
        f"Pitch score {float(summary.get('pitch_score', 0.0)):.2f}, rhythm score {float(summary.get('rhythm_score', 0.0)):.2f}, "
        f"global onset offset {float(summary.get('rhythm_global_onset_offset_sec', 0.0)):+.4f}s, "
        f"low-confidence splits {summary.get('alignment_postprocess', {}).get('n_low_confidence_splits', 0)}. ",
        "Open each image in a new tab to inspect at full resolution.",
        "</div>",
    ]
    for idx, image_path in enumerate(image_paths, start=1):
        rel = html.escape(str(image_path.relative_to(out_dir)).replace("\\", "/"))
        parts.append("<div class='segment'>")
        parts.append(f"<h2>Segment {idx:02d} - <a href='{rel}' target='_blank'>full image</a></h2>")
        parts.append(f"<a href='{rel}' target='_blank'><img src='{rel}' alt='segment {idx:02d}'></a>")
        parts.append("</div>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="eval_output", help="Directory containing aligned_events.csv and summary.json")
    args = parser.parse_args()

    out_dir = Path(args.outdir).resolve()
    events_path = out_dir / "aligned_events.csv"
    summary_path = out_dir / "summary.json"
    events = pd.read_csv(events_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    report = make_detailed_rows(events)
    csv_path = out_dir / "detailed_note_report.csv"
    report.to_csv(csv_path, index=False, encoding="utf-8-sig")

    image_paths = plot_segments(events, summary, out_dir)
    markdown_path = write_markdown(report, summary, out_dir, image_paths)
    html_path = write_html(summary, out_dir, image_paths)

    print(f"Wrote {csv_path}")
    print(f"Wrote {markdown_path}")
    print(f"Wrote {html_path}")
    print(f"Wrote {len(image_paths)} detailed segment images")


if __name__ == "__main__":
    main()
