import os
import json
import math
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
import partitura as pt
from numpy.lib import recfunctions as rfn
from parangonar.match import DualDTWNoteMatcher


# ============================================================
# 所有可调参数都集中在这里
# ============================================================
@dataclass
class EvalConfig:
    # ---------- 第一个音强制对齐 ----------
    force_align_first_note: bool = True

    # ---------- deletion + insertion -> substitution ----------
    merge_onset_tol_sec: float = 0.5
    merge_duration_ratio_tol: float = 2.50
    merge_cost_onset: float = 0.70
    merge_cost_duration: float = 0.15
    merge_cost_pitch: float = 0.15

    # ---------- 音高评分 ----------
    pitch_tau_semitone: float = 0.65
    # 使用高斯型衰减: exp(-(error / tau)^2)
    # 小误差保留更高分，大误差下降更快
    pitch_exact_match_boost: float = 1.0
    # 对完全唱准的音（match）给予轻微额外奖励

    # ---------- 节奏评分 ----------
    rhythm_onset_tau_sec: float = 0.50
    rhythm_duration_tau_log: float = 0.60
    rhythm_w_onset: float = 0.80
    rhythm_w_duration: float = 0.20
    rhythm_shape_gamma: float = 1.50
    rhythm_global_offset_correction: bool = True
    rhythm_global_offset_max_abs_sec: float = 0.50
    rhythm_global_offset_min_pairs: int = 8
    # 使用更宽松的有理型衰减: 1 / (1 + (error / tau)^gamma)

    # ---------- 对齐后处理 ----------
    low_confidence_relabel_enabled: bool = True
    low_confidence_onset_error_hard_sec: float = 0.65
    low_confidence_pitch_error_hard_semitone: float = 3.0
    low_confidence_pitch_error_hard_min_onset_sec: float = 0.35
    low_confidence_pitch_error_soft_semitone: float = 1.0
    low_confidence_onset_error_soft_sec: float = 0.45

    # ---------- 插入音符 ----------
    # 按需求：音高和节奏算法都不计算 insertion 音符
    pitch_insertion_penalty: float = 0.00
    rhythm_insertion_penalty: float = 0.00

    # ---------- 尾部额外内容忽略 ----------
    tail_ignore_after_ref_end_sec: float = 0.50
    # performance-only 的 insertion 如果 onset > ref_end + 这个阈值，就不参与评分

    # ---------- 权重 ----------
    ref_weight_min_duration_sec: float = 0.08
    ref_weight_power: float = 1.00

    # ---------- 其他 ----------
    min_duration_sec: float = 0.03


CONFIG = EvalConfig()


# ============================================================
# 基础工具
# ============================================================
def safe_log_ratio(a: float, b: float, eps: float = 1e-8) -> float:
    a = max(float(a), eps)
    b = max(float(b), eps)
    return abs(math.log(a / b))


def note_weight(duration_sec: float, cfg: EvalConfig) -> float:
    return max(float(duration_sec), cfg.ref_weight_min_duration_sec) ** cfg.ref_weight_power


def pitch_score_func(pitch_error_semitone: float, cfg: EvalConfig) -> float:
    # 高斯型：对小误差更宽容，对大误差更严厉
    err = abs(float(pitch_error_semitone))
    return float(np.exp(-((err / cfg.pitch_tau_semitone) ** 2)))


def rhythm_score_func(onset_error_sec: float, duration_log_error: float, cfg: EvalConfig) -> float:
    # 更宽松：有理型衰减，较中等误差不会像指数那样迅速掉分
    onset_err = abs(float(onset_error_sec))
    dur_err = abs(float(duration_log_error))

    s_onset = 1.0 / (1.0 + (onset_err / cfg.rhythm_onset_tau_sec) ** cfg.rhythm_shape_gamma)
    s_dur = 1.0 / (1.0 + (dur_err / cfg.rhythm_duration_tau_log) ** cfg.rhythm_shape_gamma)
    return float(cfg.rhythm_w_onset * s_onset + cfg.rhythm_w_duration * s_dur)


def weighted_median(values, weights) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return 0.0

    values = values[mask]
    weights = weights[mask]
    order = np.argsort(values)
    values = values[order]
    weights = weights[order]
    cutoff = 0.5 * float(np.sum(weights))
    return float(values[np.searchsorted(np.cumsum(weights), cutoff, side="left")])


def estimate_rhythm_global_onset_offset(scored_df: pd.DataFrame, cfg: EvalConfig) -> Tuple[float, float, int]:
    if not cfg.rhythm_global_offset_correction:
        return 0.0, 0.0, 0

    paired = scored_df[scored_df["event_type"].isin(("match", "substitution"))].copy()
    paired = paired[pd.notna(paired["onset_error_sec"]) & pd.notna(paired["ref_duration_sec"])]
    n_pairs = int(len(paired))
    if n_pairs < cfg.rhythm_global_offset_min_pairs:
        return 0.0, 0.0, n_pairs

    weights = paired["ref_duration_sec"].map(lambda x: note_weight(float(x), cfg)).to_numpy()
    raw_offset = weighted_median(paired["onset_error_sec"].to_numpy(), weights)
    applied_offset = float(np.clip(
        raw_offset,
        -cfg.rhythm_global_offset_max_abs_sec,
        cfg.rhythm_global_offset_max_abs_sec,
    ))
    return applied_offset, float(raw_offset), n_pairs


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def event_display_time(e: Dict[str, Any]) -> float:
    if pd.notna(e.get("ref_onset_sec")):
        return float(e["ref_onset_sec"])
    if pd.notna(e.get("performance_onset_sec")):
        return float(e["performance_onset_sec"])
    return 0.0


def event_sort_key(e: Dict[str, Any]):
    event_order = {
        "deletion": 0,
        "match": 1,
        "substitution": 1,
        "insertion": 2,
    }
    pitch = e.get("ref_pitch")
    if pd.isna(pitch):
        pitch = e.get("performance_pitch")
    if pd.isna(pitch):
        pitch = 0.0
    return (
        event_display_time(e),
        event_order.get(str(e.get("event_type")), 9),
        float(pitch),
        str(e.get("ref_id") or ""),
        str(e.get("performance_id") or ""),
    )


def sort_events_df(events_df: pd.DataFrame) -> pd.DataFrame:
    if len(events_df) == 0:
        return events_df
    out = events_df.copy()
    out["_event_sort_time"] = out.apply(lambda row: event_display_time(row.to_dict()), axis=1)
    out["_event_sort_order"] = out["event_type"].map({
        "deletion": 0,
        "match": 1,
        "substitution": 1,
        "insertion": 2,
    }).fillna(9)
    out["_event_sort_pitch"] = out["ref_pitch"].where(pd.notna(out["ref_pitch"]), out["performance_pitch"]).fillna(0.0)
    out = out.sort_values(
        by=["_event_sort_time", "_event_sort_order", "_event_sort_pitch", "ref_id", "performance_id"],
        na_position="last",
    ).drop(columns=["_event_sort_time", "_event_sort_order", "_event_sort_pitch"])
    return out.reset_index(drop=True)


# ============================================================
# 读 MIDI + 第一个音强制对齐
# ============================================================
def load_note_arrays(ref_midi: str, perf_midi: str, cfg: EvalConfig):
    ref_p = pt.load_performance_midi(ref_midi)
    perf_p = pt.load_performance_midi(perf_midi)

    ref_na = ref_p.note_array().copy()
    perf_na = perf_p.note_array().copy()

    # 统一最小时值
    ref_na["duration_sec"] = np.maximum(ref_na["duration_sec"].astype(float), cfg.min_duration_sec)
    perf_na["duration_sec"] = np.maximum(perf_na["duration_sec"].astype(float), cfg.min_duration_sec)

    first_note_shift_sec = 0.0
    if cfg.force_align_first_note and len(ref_na) > 0 and len(perf_na) > 0:
        ref_first = float(np.min(ref_na["onset_sec"]))
        perf_first = float(np.min(perf_na["onset_sec"]))
        first_note_shift_sec = ref_first - perf_first
        perf_na["onset_sec"] = perf_na["onset_sec"].astype(float) + first_note_shift_sec

    return ref_na, perf_na, first_note_shift_sec


def note_array_to_df(na) -> pd.DataFrame:
    df = pd.DataFrame({
        "id": [str(x) for x in na["id"]],
        "onset_sec": na["onset_sec"].astype(float),
        "duration_sec": na["duration_sec"].astype(float),
        "pitch": na["pitch"].astype(int),
    })
    df["offset_sec"] = df["onset_sec"] + df["duration_sec"]
    df = df.sort_values(["onset_sec", "pitch", "id"]).reset_index(drop=True)
    return df


# ============================================================
# Parangonar DTW 匹配
# ============================================================
def build_ref_extended_note_array(ref_na):
    ref_na_ext = rfn.append_fields(
        ref_na,
        names=["onset_beat", "duration_beat", "is_grace"],
        data=[
            ref_na["onset_tick"],
            ref_na["duration_tick"],
            np.zeros_like(ref_na, dtype=np.bool_),
        ],
        dtypes=["f4", "f4", "b"],
        usemask=False,
    )
    return ref_na_ext


def run_parangonar_alignment(ref_na, perf_na):
    matcher = DualDTWNoteMatcher()
    ref_na_ext = build_ref_extended_note_array(ref_na)
    pred_alignment = matcher(ref_na_ext, perf_na)
    return pred_alignment


# ============================================================
# 事件构建
# ============================================================
def make_pair_event(event_type: str, ref_row: pd.Series, perf_row: pd.Series) -> Dict[str, Any]:
    pitch_error = abs(float(perf_row["pitch"]) - float(ref_row["pitch"]))
    onset_error = float(perf_row["onset_sec"]) - float(ref_row["onset_sec"])
    dur_log_error = safe_log_ratio(float(ref_row["duration_sec"]), float(perf_row["duration_sec"]))

    return {
        "segment_pair_id": 0,
        "ref_seg_idx": 0,
        "perf_seg_idx": 0,

        "event_type": event_type,
        "same_pitch": bool(int(ref_row["pitch"]) == int(perf_row["pitch"])),

        "ref_id": str(ref_row["id"]),
        "ref_onset_sec": float(ref_row["onset_sec"]),
        "ref_duration_sec": float(ref_row["duration_sec"]),
        "ref_pitch": int(ref_row["pitch"]),
        "ref_local_onset_sec": float(ref_row["onset_sec"]),

        "performance_id": str(perf_row["id"]),
        "performance_onset_sec": float(perf_row["onset_sec"]),
        "performance_duration_sec": float(perf_row["duration_sec"]),
        "performance_pitch": int(perf_row["pitch"]),
        "performance_local_onset_sec": float(perf_row["onset_sec"]),

        "pitch_error_semitone": float(pitch_error),
        "onset_error_sec": float(onset_error),
        "duration_log_error": float(dur_log_error),

        "global_shift_detected": False,
        "global_shift_median_sec": 0.0,
        "global_shift_mad_sec": 0.0,
        "ignore_from_scoring": False,
    }


def make_ref_only_event(ref_row: pd.Series) -> Dict[str, Any]:
    return {
        "segment_pair_id": 0,
        "ref_seg_idx": 0,
        "perf_seg_idx": 0,

        "event_type": "deletion",
        "same_pitch": False,

        "ref_id": str(ref_row["id"]),
        "ref_onset_sec": float(ref_row["onset_sec"]),
        "ref_duration_sec": float(ref_row["duration_sec"]),
        "ref_pitch": int(ref_row["pitch"]),
        "ref_local_onset_sec": float(ref_row["onset_sec"]),

        "performance_id": None,
        "performance_onset_sec": np.nan,
        "performance_duration_sec": np.nan,
        "performance_pitch": np.nan,
        "performance_local_onset_sec": np.nan,

        "pitch_error_semitone": np.nan,
        "onset_error_sec": np.nan,
        "duration_log_error": np.nan,

        "global_shift_detected": False,
        "global_shift_median_sec": 0.0,
        "global_shift_mad_sec": 0.0,
        "ignore_from_scoring": False,
    }


def make_perf_only_event(perf_row: pd.Series) -> Dict[str, Any]:
    return {
        "segment_pair_id": 0,
        "ref_seg_idx": 0,
        "perf_seg_idx": 0,

        "event_type": "insertion",
        "same_pitch": False,

        "ref_id": None,
        "ref_onset_sec": np.nan,
        "ref_duration_sec": np.nan,
        "ref_pitch": np.nan,
        "ref_local_onset_sec": np.nan,

        "performance_id": str(perf_row["id"]),
        "performance_onset_sec": float(perf_row["onset_sec"]),
        "performance_duration_sec": float(perf_row["duration_sec"]),
        "performance_pitch": int(perf_row["pitch"]),
        "performance_local_onset_sec": float(perf_row["onset_sec"]),

        "pitch_error_semitone": np.nan,
        "onset_error_sec": np.nan,
        "duration_log_error": np.nan,

        "global_shift_detected": False,
        "global_shift_median_sec": 0.0,
        "global_shift_mad_sec": 0.0,
        "ignore_from_scoring": False,
    }


def convert_alignment_to_events(pred_alignment, ref_df: pd.DataFrame, perf_df: pd.DataFrame) -> List[Dict[str, Any]]:
    ref_map = {str(row["id"]): row for _, row in ref_df.iterrows()}
    perf_map = {str(row["id"]): row for _, row in perf_df.iterrows()}

    events = []

    for align_entry in pred_alignment:
        label = align_entry["label"]

        if label == "match":
            ref_row = ref_map[str(align_entry["score_id"])]
            perf_row = perf_map[str(align_entry["performance_id"])]

            same_pitch = int(ref_row["pitch"]) == int(perf_row["pitch"])
            event_type = "match" if same_pitch else "substitution"
            events.append(make_pair_event(event_type, ref_row, perf_row))

        elif label == "deletion":
            ref_row = ref_map[str(align_entry["score_id"])]
            events.append(make_ref_only_event(ref_row))

        elif label == "insertion":
            perf_row = perf_map[str(align_entry["performance_id"])]
            events.append(make_perf_only_event(perf_row))

    events.sort(key=event_sort_key)
    return events


# ============================================================
# deletion + insertion => substitution
# ============================================================
def merge_local_deletion_insertion(events: List[Dict[str, Any]], cfg: EvalConfig) -> List[Dict[str, Any]]:
    deletions = [(idx, e) for idx, e in enumerate(events) if e["event_type"] == "deletion"]
    insertions = [(idx, e) for idx, e in enumerate(events) if e["event_type"] == "insertion"]

    used_del = set()
    used_ins = set()
    del_to_merged = {}

    for del_idx, d in deletions:
        best = None

        d_ref_onset = float(d["ref_onset_sec"])
        d_ref_dur = float(d["ref_duration_sec"])
        d_ref_pitch = float(d["ref_pitch"])

        for ins_idx, ins in insertions:
            if ins_idx in used_ins:
                continue

            p_onset = float(ins["performance_onset_sec"])
            p_dur = float(ins["performance_duration_sec"])
            p_pitch = float(ins["performance_pitch"])

            onset_err = abs(p_onset - d_ref_onset)
            if onset_err > cfg.merge_onset_tol_sec:
                continue

            dur_ratio = max(d_ref_dur, p_dur) / max(min(d_ref_dur, p_dur), 1e-8)
            if dur_ratio > cfg.merge_duration_ratio_tol:
                continue

            dur_cost = safe_log_ratio(d_ref_dur, p_dur)
            pitch_cost = abs(p_pitch - d_ref_pitch) / 12.0
            cost = (
                cfg.merge_cost_onset * (onset_err / cfg.merge_onset_tol_sec)
                + cfg.merge_cost_duration * dur_cost
                + cfg.merge_cost_pitch * pitch_cost
            )

            if best is None or cost < best[0]:
                best = (cost, ins_idx, ins)

        if best is not None:
            _, ins_idx, ins = best
            used_del.add(del_idx)
            used_ins.add(ins_idx)

            same_pitch = int(d["ref_pitch"]) == int(ins["performance_pitch"])
            merged_type = "match" if same_pitch else "substitution"

            merged_event = {
                "segment_pair_id": 0,
                "ref_seg_idx": 0,
                "perf_seg_idx": 0,

                "event_type": merged_type,
                "same_pitch": same_pitch,

                "ref_id": d["ref_id"],
                "ref_onset_sec": d["ref_onset_sec"],
                "ref_duration_sec": d["ref_duration_sec"],
                "ref_pitch": d["ref_pitch"],
                "ref_local_onset_sec": d["ref_local_onset_sec"],

                "performance_id": ins["performance_id"],
                "performance_onset_sec": ins["performance_onset_sec"],
                "performance_duration_sec": ins["performance_duration_sec"],
                "performance_pitch": ins["performance_pitch"],
                "performance_local_onset_sec": ins["performance_local_onset_sec"],

                "pitch_error_semitone": abs(float(ins["performance_pitch"]) - float(d["ref_pitch"])),
                "onset_error_sec": float(ins["performance_onset_sec"]) - float(d["ref_onset_sec"]),
                "duration_log_error": safe_log_ratio(float(d["ref_duration_sec"]), float(ins["performance_duration_sec"])),

                "global_shift_detected": False,
                "global_shift_median_sec": 0.0,
                "global_shift_mad_sec": 0.0,
                "ignore_from_scoring": False,
            }
            del_to_merged[del_idx] = merged_event

    merged_events = []
    for idx, e in enumerate(events):
        if idx in del_to_merged:
            merged_events.append(del_to_merged[idx])
        elif idx in used_del:
            continue
        elif idx in used_ins:
            continue
        else:
            merged_events.append(e)

    merged_events.sort(key=event_sort_key)
    return merged_events


def low_confidence_reason(e: Dict[str, Any], global_offset_sec: float, cfg: EvalConfig) -> str:
    if not cfg.low_confidence_relabel_enabled:
        return ""
    if e.get("event_type") not in ("match", "substitution"):
        return ""
    if pd.isna(e.get("onset_error_sec")) or pd.isna(e.get("pitch_error_semitone")):
        return ""

    corrected_onset_abs = abs(float(e["onset_error_sec"]) - float(global_offset_sec))
    pitch_abs = abs(float(e["pitch_error_semitone"]))

    if corrected_onset_abs >= cfg.low_confidence_onset_error_hard_sec:
        return f"corrected_onset_error_abs>={cfg.low_confidence_onset_error_hard_sec:.2f}s"
    if (
        pitch_abs >= cfg.low_confidence_pitch_error_hard_semitone
        and corrected_onset_abs >= cfg.low_confidence_pitch_error_hard_min_onset_sec
    ):
        return (
            f"pitch_error_abs>={cfg.low_confidence_pitch_error_hard_semitone:.1f}st "
            f"and corrected_onset_error_abs>={cfg.low_confidence_pitch_error_hard_min_onset_sec:.2f}s"
        )
    if (
        pitch_abs >= cfg.low_confidence_pitch_error_soft_semitone
        and corrected_onset_abs >= cfg.low_confidence_onset_error_soft_sec
    ):
        return (
            f"pitch_error_abs>={cfg.low_confidence_pitch_error_soft_semitone:.1f}st "
            f"and corrected_onset_error_abs>={cfg.low_confidence_onset_error_soft_sec:.2f}s"
        )
    return ""


def split_low_confidence_pair(e: Dict[str, Any], reason: str) -> List[Dict[str, Any]]:
    deletion = dict(e)
    insertion = dict(e)

    for out in (deletion, insertion):
        out["alignment_confidence"] = "low_confidence_split"
        out["low_confidence_reason"] = reason
        out["split_from_event_type"] = e.get("event_type")
        out["split_pair_ref_id"] = e.get("ref_id")
        out["split_pair_performance_id"] = e.get("performance_id")
        out["split_pair_pitch_error_semitone"] = e.get("pitch_error_semitone")
        out["split_pair_onset_error_sec"] = e.get("onset_error_sec")
        out["split_pair_duration_log_error"] = e.get("duration_log_error")

    deletion["event_type"] = "deletion"
    deletion["same_pitch"] = False
    deletion["performance_id"] = None
    deletion["performance_onset_sec"] = np.nan
    deletion["performance_duration_sec"] = np.nan
    deletion["performance_pitch"] = np.nan
    deletion["performance_local_onset_sec"] = np.nan
    deletion["pitch_error_semitone"] = np.nan
    deletion["onset_error_sec"] = np.nan
    deletion["duration_log_error"] = np.nan

    insertion["event_type"] = "insertion"
    insertion["same_pitch"] = False
    insertion["ref_id"] = None
    insertion["ref_onset_sec"] = np.nan
    insertion["ref_duration_sec"] = np.nan
    insertion["ref_pitch"] = np.nan
    insertion["ref_local_onset_sec"] = np.nan
    insertion["pitch_error_semitone"] = np.nan
    insertion["onset_error_sec"] = np.nan
    insertion["duration_log_error"] = np.nan

    return [deletion, insertion]


def relabel_low_confidence_pairs(events: List[Dict[str, Any]], cfg: EvalConfig) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not cfg.low_confidence_relabel_enabled or len(events) == 0:
        return events, {
            "enabled": bool(cfg.low_confidence_relabel_enabled),
            "n_low_confidence_splits": 0,
            "low_confidence_reasons": {},
            "rhythm_global_onset_offset_for_relabel_sec": 0.0,
        }

    events_df = pd.DataFrame(events)
    scored_df = events_df[events_df["ignore_from_scoring"] != True].copy()
    global_offset_sec, raw_global_offset_sec, offset_pairs = estimate_rhythm_global_onset_offset(scored_df, cfg)

    out = []
    reasons = {}
    n_splits = 0
    for e in events:
        e = dict(e)
        e.setdefault("alignment_confidence", "normal")
        e.setdefault("low_confidence_reason", "")
        reason = low_confidence_reason(e, global_offset_sec, cfg)
        if reason:
            out.extend(split_low_confidence_pair(e, reason))
            reasons[reason] = reasons.get(reason, 0) + 1
            n_splits += 1
        else:
            out.append(e)

    out.sort(key=event_sort_key)
    return out, {
        "enabled": True,
        "n_low_confidence_splits": int(n_splits),
        "low_confidence_reasons": reasons,
        "rhythm_global_onset_offset_for_relabel_sec": float(global_offset_sec),
        "rhythm_global_onset_offset_for_relabel_raw_sec": float(raw_global_offset_sec),
        "rhythm_global_onset_offset_for_relabel_pairs": int(offset_pairs),
    }


# ============================================================
# 尾部额外内容剔除
# ============================================================
def mark_tail_insertions_to_ignore(events: List[Dict[str, Any]], ref_end_sec: float, cfg: EvalConfig) -> List[Dict[str, Any]]:
    out = []
    cutoff = float(ref_end_sec) + cfg.tail_ignore_after_ref_end_sec

    for e in events:
        e = dict(e)
        if e["event_type"] == "insertion":
            perf_onset = float(e["performance_onset_sec"])
            if perf_onset > cutoff:
                e["ignore_from_scoring"] = True
        out.append(e)
    return out


# ============================================================
# 评分
# ============================================================
def compute_scores(events_df: pd.DataFrame, cfg: EvalConfig) -> Dict[str, Any]:
    if len(events_df) == 0:
        return {
            "pitch_score": 0.0,
            "rhythm_score": 0.0,
            "n_events": 0,
            "n_scored_events": 0,
            "n_ignored_events": 0,
            "rhythm_global_onset_offset_sec": 0.0,
            "rhythm_global_onset_offset_raw_sec": 0.0,
            "rhythm_global_onset_offset_pairs": 0,
        }

    scored_df = events_df[events_df["ignore_from_scoring"] != True].copy()
    global_offset_sec, raw_global_offset_sec, offset_pairs = estimate_rhythm_global_onset_offset(scored_df, cfg)

    events_df["rhythm_note_weight"] = np.nan
    events_df["rhythm_onset_error_corrected_sec"] = np.nan
    events_df["rhythm_note_score"] = np.nan

    total_ref_weight = 0.0
    pitch_num = 0.0
    rhythm_num = 0.0

    # 按需求：insertion 不参与音高和节奏计算，也不施加惩罚
    non_insertion_df = scored_df[scored_df["event_type"] != "insertion"].copy()

    for row_idx, row in non_insertion_df.iterrows():
        if pd.isna(row["ref_id"]):
            continue

        w = note_weight(float(row["ref_duration_sec"]), cfg)
        total_ref_weight += w
        events_df.at[row_idx, "rhythm_note_weight"] = w

        if row["event_type"] in ("match", "substitution"):
            p_score = pitch_score_func(float(row["pitch_error_semitone"]), cfg)

            # 对完全唱准的 match 给予额外奖励
            if row["event_type"] == "match" and bool(row.get("same_pitch", False)):
                pitch_num += (w * cfg.pitch_exact_match_boost) * p_score
            else:
                pitch_num += w * p_score

            corrected_onset_error_sec = float(row["onset_error_sec"]) - global_offset_sec
            r_score = rhythm_score_func(
                onset_error_sec=corrected_onset_error_sec,
                duration_log_error=float(row["duration_log_error"]),
                cfg=cfg
            )
            events_df.at[row_idx, "rhythm_onset_error_corrected_sec"] = corrected_onset_error_sec
            events_df.at[row_idx, "rhythm_note_score"] = r_score
            rhythm_num += w * r_score

        elif row["event_type"] == "deletion":
            # deletion 对应音高分/节奏分都记 0
            events_df.at[row_idx, "rhythm_note_score"] = 0.0
            pass

    pitch_score = 100.0 * max(0.0, min(1.0, pitch_num / max(total_ref_weight, 1e-8)))
    rhythm_score = 100.0 * max(0.0, min(1.0, rhythm_num / max(total_ref_weight, 1e-8)))

    return {
        "pitch_score": float(pitch_score),
        "rhythm_score": float(rhythm_score),
        "n_events": int(len(events_df)),
        "n_scored_events": int(len(non_insertion_df)),
        "n_ignored_events": int((events_df["ignore_from_scoring"] == True).sum()),
        "rhythm_global_onset_offset_sec": float(global_offset_sec),
        "rhythm_global_onset_offset_raw_sec": float(raw_global_offset_sec),
        "rhythm_global_onset_offset_pairs": int(offset_pairs),
    }


# ============================================================
# 主流程
# ============================================================
def evaluate_midi_pair(ref_midi: str, perf_midi: str, out_dir: str, cfg: EvalConfig):
    ensure_dir(out_dir)

    ref_na, perf_na, first_note_shift_sec = load_note_arrays(ref_midi, perf_midi, cfg)
    ref_df = note_array_to_df(ref_na)
    perf_df = note_array_to_df(perf_na)

    ref_end_sec = float(ref_df["offset_sec"].max()) if len(ref_df) > 0 else 0.0

    pred_alignment = run_parangonar_alignment(ref_na, perf_na)
    raw_events = convert_alignment_to_events(pred_alignment, ref_df, perf_df)
    merged_events = merge_local_deletion_insertion(raw_events, cfg)
    preprocessed_events = mark_tail_insertions_to_ignore(merged_events, ref_end_sec, cfg)
    relabeled_events, alignment_postprocess = relabel_low_confidence_pairs(preprocessed_events, cfg)
    final_events = mark_tail_insertions_to_ignore(relabeled_events, ref_end_sec, cfg)

    events_df = pd.DataFrame(final_events)
    if len(events_df) > 0:
        events_df = sort_events_df(events_df)

    score_summary = compute_scores(events_df, cfg)

    # 保存
    events_csv = os.path.join(out_dir, "aligned_events.csv")
    summary_json = os.path.join(out_dir, "summary.json")

    events_df.to_csv(events_csv, index=False, encoding="utf-8-sig")

    summary_obj = {
        "ref_midi": ref_midi,
        "performance_midi": perf_midi,
        "first_note_shift_sec": first_note_shift_sec,
        "ref_end_sec": ref_end_sec,
        "pitch_score": score_summary["pitch_score"],
        "rhythm_score": score_summary["rhythm_score"],
        "n_events": score_summary["n_events"],
        "n_scored_events": score_summary["n_scored_events"],
        "n_ignored_events": score_summary["n_ignored_events"],
        "rhythm_global_onset_offset_sec": score_summary["rhythm_global_onset_offset_sec"],
        "rhythm_global_onset_offset_raw_sec": score_summary["rhythm_global_onset_offset_raw_sec"],
        "rhythm_global_onset_offset_pairs": score_summary["rhythm_global_onset_offset_pairs"],
        "alignment_postprocess": alignment_postprocess,
        "event_type_counts_all": events_df["event_type"].value_counts(dropna=False).to_dict() if len(events_df) > 0 else {},
        "event_type_counts_scored": events_df[events_df["ignore_from_scoring"] != True]["event_type"].value_counts(dropna=False).to_dict() if len(events_df) > 0 else {},
        "config": asdict(cfg),
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_obj, f, ensure_ascii=False, indent=2)

    print("=" * 60)
    print(f"First-note shift (sec): {first_note_shift_sec:.4f}")
    print(f"Rhythm onset offset : {score_summary['rhythm_global_onset_offset_sec']:.4f}")
    print(f"Low-conf splits     : {alignment_postprocess['n_low_confidence_splits']}")
    print(f"Pitch score          : {score_summary['pitch_score']:.2f}")
    print(f"Rhythm score         : {score_summary['rhythm_score']:.2f}")
    print(f"Saved                : {events_csv}")
    print(f"Saved                : {summary_json}")
    print("=" * 60)


# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="参考 MIDI 路径")
    parser.add_argument("--perf", required=True, help="翻唱 / performance MIDI 路径")
    parser.add_argument("--outdir", default="eval_output_para", help="输出目录")
    args = parser.parse_args()

    evaluate_midi_pair(args.ref, args.perf, args.outdir, CONFIG)


if __name__ == "__main__":
    main()
