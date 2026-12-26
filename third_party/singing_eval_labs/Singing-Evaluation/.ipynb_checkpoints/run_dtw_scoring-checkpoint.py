#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import ConnectionPatch


TOOL_DIR = Path(__file__).resolve().parent
ALGO_PATH = TOOL_DIR / "dtw_v4_loose_tau050.py"
REPORT_PATH = TOOL_DIR / "generate_detailed_dtw_report.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def safe_case_name(path: Path) -> str:
    name = path.stem
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
    return name or "performance"


def line_segments(notes_df: pd.DataFrame, prefix: str):
    segments = []
    for _, row in notes_df.iterrows():
        onset = float(row[f"{prefix}_onset_sec"])
        duration = float(row[f"{prefix}_duration_sec"])
        pitch = float(row[f"{prefix}_pitch"])
        segments.append([(onset, pitch), (onset + duration, pitch)])
    return segments


def overview_event_color(row: pd.Series) -> str:
    if bool(row.get("ignore_from_scoring", False)):
        return "#9ca3af"
    event_type = str(row.get("event_type", ""))
    if event_type == "match":
        return "#15803d"
    if event_type == "substitution":
        err = abs(float(row.get("pitch_error_semitone", 0.0)))
        return "#d97706" if err <= 1.0 else "#dc2626"
    if event_type == "insertion":
        return "#7c3aed"
    if event_type == "deletion":
        return "#dc2626"
    return "#334155"


def plot_overview(events_csv: Path, summary: dict[str, Any], output_path: Path) -> None:
    events = pd.read_csv(events_csv)

    ref_notes = (
        events[pd.notna(events["ref_id"])][
            ["ref_id", "ref_onset_sec", "ref_duration_sec", "ref_pitch"]
        ]
        .drop_duplicates("ref_id")
        .sort_values(["ref_onset_sec", "ref_pitch"])
    )
    perf_notes = (
        events[pd.notna(events["performance_id"])][
            ["performance_id", "performance_onset_sec", "performance_duration_sec", "performance_pitch"]
        ]
        .drop_duplicates("performance_id")
        .sort_values(["performance_onset_sec", "performance_pitch"])
    )

    duration = 0.0
    if len(ref_notes):
        duration = max(duration, float((ref_notes["ref_onset_sec"] + ref_notes["ref_duration_sec"]).max()))
    if len(perf_notes):
        duration = max(duration, float((perf_notes["performance_onset_sec"] + perf_notes["performance_duration_sec"]).max()))

    fig, (ref_ax, perf_ax) = plt.subplots(
        2,
        1,
        figsize=(45, 8),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.08},
    )

    ref_ax.add_collection(
        LineCollection(
            line_segments(ref_notes, "ref"),
            colors="#2563eb",
            linewidths=4.0,
            alpha=0.90,
            capstyle="butt",
        )
    )
    perf_ax.add_collection(
        LineCollection(
            line_segments(perf_notes, "performance"),
            colors="#f97316",
            linewidths=4.0,
            alpha=0.90,
            capstyle="butt",
        )
    )

    paired = events[
        events["event_type"].isin(["match", "substitution"])
        & pd.notna(events["ref_id"])
        & pd.notna(events["performance_id"])
    ].copy()
    for _, row in paired.iterrows():
        ref_center = float(row["ref_onset_sec"]) + 0.5 * float(row["ref_duration_sec"])
        perf_center = float(row["performance_onset_sec"]) + 0.5 * float(row["performance_duration_sec"])
        connection = ConnectionPatch(
            xyA=(ref_center, float(row["ref_pitch"])),
            xyB=(perf_center, float(row["performance_pitch"])),
            coordsA="data",
            coordsB="data",
            axesA=ref_ax,
            axesB=perf_ax,
            color=overview_event_color(row),
            linewidth=0.65,
            alpha=0.34,
            zorder=1,
        )
        fig.add_artist(connection)

    all_pitches = []
    if len(ref_notes):
        all_pitches.extend(ref_notes["ref_pitch"].astype(float).tolist())
    if len(perf_notes):
        all_pitches.extend(perf_notes["performance_pitch"].astype(float).tolist())
    if all_pitches:
        low = min(all_pitches) - 2
        high = max(all_pitches) + 2
        ref_ax.set_ylim(low, high)
        perf_ax.set_ylim(low, high)

    ref_name = Path(str(summary["ref_midi"])).stem
    perf_name = Path(str(summary["performance_midi"])).stem
    counts = summary.get("event_type_counts_scored", {})
    title = (
        f"{perf_name} vs {ref_name} | pitch {summary['pitch_score']:.2f}, "
        f"rhythm {summary['rhythm_score']:.2f} | "
        f"match/sub/del/ins {counts.get('match', 0)}/{counts.get('substitution', 0)}/"
        f"{counts.get('deletion', 0)}/{counts.get('insertion', 0)}"
    )
    fig.suptitle(title, fontsize=12)
    ref_ax.set_ylabel("Reference\nMIDI pitch")
    perf_ax.set_ylabel("Performance\nMIDI pitch")
    perf_ax.set_xlabel("Aligned time (s)")
    perf_ax.set_xlim(0, duration)

    for ax in (ref_ax, perf_ax):
        ax.grid(True, axis="x", alpha=0.25)
        ax.grid(True, axis="y", alpha=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.08, top=0.92, hspace=0.08)
    fig.savefig(output_path)
    plt.close(fig)


def generate_detailed_outputs(report_module, out_dir: Path) -> dict[str, str]:
    events_path = out_dir / "aligned_events.csv"
    summary_path = out_dir / "summary.json"
    events = pd.read_csv(events_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    report = report_module.make_detailed_rows(events)
    csv_path = out_dir / "detailed_note_report.csv"
    report.to_csv(csv_path, index=False, encoding="utf-8-sig")

    image_paths = report_module.plot_segments(events, summary, out_dir)
    markdown_path = report_module.write_markdown(report, summary, out_dir, image_paths)
    html_path = report_module.write_html(summary, out_dir, image_paths)
    return {
        "detailed_note_report": str(csv_path),
        "detailed_report": str(markdown_path),
        "detailed_visualization": str(html_path),
        "n_detailed_segments": str(len(image_paths)),
    }


def write_summary(rows: list[dict[str, Any]], out_root: Path, ref_path: Path) -> None:
    csv_path = out_root / "scores_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_root / "scores_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# DTW scoring summary",
        "",
        f"Reference MIDI: `{ref_path}`",
        "",
        "| case | pitch | rhythm | events | low-conf splits | output |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {float(row['pitch_score']):.2f} | {float(row['rhythm_score']):.2f} | "
            f"{row['n_events']} | {row['low_confidence_splits']} | `{row['output_dir']}` |"
        )
    (out_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DTW pitch/rhythm scoring and visualization.")
    parser.add_argument("--ref", required=True, help="Reference/original MIDI path")
    parser.add_argument("--perf", required=True, nargs="+", help="One or more cover/performance MIDI paths")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--case-names", nargs="*", help="Optional output case names, same count as --perf")
    parser.add_argument("--clean", action="store_true", help="Remove the output directory before running")
    args = parser.parse_args()

    ref_path = Path(args.ref).resolve()
    perf_paths = [Path(p).resolve() for p in args.perf]
    out_root = Path(args.outdir).resolve()

    if args.case_names and len(args.case_names) != len(perf_paths):
        raise ValueError("--case-names must have the same number of items as --perf")
    if args.clean and out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    algo = load_module(ALGO_PATH, "dtw_v4_loose_tau050")
    report_module = load_module(REPORT_PATH, "generate_detailed_dtw_report")

    rows: list[dict[str, Any]] = []
    for idx, perf_path in enumerate(perf_paths):
        case = args.case_names[idx] if args.case_names else safe_case_name(perf_path)
        case_dir = out_root / case
        case_dir.mkdir(parents=True, exist_ok=True)

        algo.evaluate_midi_pair(str(ref_path), str(perf_path), str(case_dir), algo.CONFIG)
        summary_path = case_dir / "summary.json"
        events_csv = case_dir / "aligned_events.csv"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        overview_path = case_dir / f"{case}_overview_alignment.png"
        plot_overview(events_csv, summary, overview_path)
        detailed = generate_detailed_outputs(report_module, case_dir)

        row = {
            "case": case,
            "reference_midi": str(ref_path),
            "performance_midi": str(perf_path),
            "output_dir": str(case_dir),
            "pitch_score": summary["pitch_score"],
            "rhythm_score": summary["rhythm_score"],
            "first_note_shift_sec": summary["first_note_shift_sec"],
            "rhythm_global_onset_offset_sec": summary["rhythm_global_onset_offset_sec"],
            "n_events": summary["n_events"],
            "n_scored_events": summary["n_scored_events"],
            "n_ignored_events": summary["n_ignored_events"],
            "event_type_counts_scored": json.dumps(summary["event_type_counts_scored"], ensure_ascii=False),
            "low_confidence_splits": summary.get("alignment_postprocess", {}).get("n_low_confidence_splits", 0),
            "overview_plot": str(overview_path),
            **detailed,
        }
        rows.append(row)
        print(
            f"{case}: pitch={summary['pitch_score']:.2f} rhythm={summary['rhythm_score']:.2f} "
            f"events={summary['n_events']} low_conf={row['low_confidence_splits']} out={case_dir}"
        )

    write_summary(rows, out_root, ref_path)
    print(f"Wrote {out_root}")


if __name__ == "__main__":
    main()
