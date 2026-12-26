#!/usr/bin/env python3
"""
Jev 听检引擎 CLI —— 探针执行 + P4 校准

设计依据：docs/jev_audit_integration_design.md §5.3 / §6.1
调用 8391 audio.cpp 服务（model id: jev_probe）；服务不可用时明确报错退出。

用法：
  python3 scripts/jev_probe_run.py probe <audio> [--defects-only] [--json]
      # 单音频探针：默认全量（3 缺陷 + 4 元信息）
  python3 scripts/jev_probe_run.py eval-p4
      # P4 全量校准（34 条），输出各轴梯度与阈值命中
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from jev_probe_kit import (CALIBRATED_ON, DEFECT_PROBES, META_PROBES,
                           UNCOVERED_AXES, WEIGHTS, all_probes)

BASE = Path(__file__).parent.parent
AUDIOCPP = "http://127.0.0.1:8391"
MODEL_ID = "jev_probe"
GGUF = BASE / WEIGHTS["path_hint"]
TIMEOUT = 120


def check_weights():
    """权重完整性：文件名即内容 sha256 前24位（上游约定）。"""
    if not GGUF.exists():
        sys.exit(f"[Jev引擎] 权重未找到: {GGUF}")
    sha = hashlib.sha256(GGUF.read_bytes()).hexdigest()
    if not sha.startswith(WEIGHTS["sha24"]):
        sys.exit(f"[Jev引擎] 权重校验失败: sha256前24位 {sha[:24]} != {WEIGHTS['sha24']}"
                 f"（上游权重变更须重跑 eval-p4 校准）")


def run_probe(audio_path, probe_spec, timeout=TIMEOUT):
    """单个探针请求。返回 {value, hit} 或抛异常。"""
    opts = {"decision_type": probe_spec["decision_type"], "question_id": probe_spec["question"].split()[0][:12]}
    if probe_spec["decision_type"] == "choice":
        opts["criteria"] = probe_spec["criteria"]
    body = json.dumps({
        "model": MODEL_ID,
        "audio": str(Path(audio_path).resolve()),
        "text": probe_spec["question"],
        "options": opts,
    }).encode()
    req = urllib.request.Request(f"{AUDIOCPP}/v1/tasks/run", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    # 解析 custom_schema_output
    text = resp.get("text", "")
    payload = None
    for line in text.splitlines():
        if line.startswith("custom_schema_output="):
            payload = json.loads(line[len("custom_schema_output="):])
            break
    if payload is None:
        # 试试顶层字段（不同 server 版本形态）
        payload = resp.get("custom_schema_output")
    if payload is None:
        raise RuntimeError(f"无法解析输出: {text[:200]}")
    answers = payload["data"]["answers"]
    ans = answers[list(answers)[0]]
    if probe_spec["decision_type"] == "noul":
        val = float(ans["noul"])
        th = probe_spec["threshold"]
        return {"value": val, "hit": (th is not None and val >= th)}
    else:  # choice
        return {"value": ans["choice"], "hit": None}


def probe_audio(audio_path, defects_only=False):
    """全探针组（并发）。返回引擎输出 JSON（设计文档 §4.1 格式）。"""
    check_weights()
    probes = all_probes(defects_only)
    results, errors = {}, {}
    with cf.ThreadPoolExecutor(max_workers=len(probes)) as ex:
        futs = {ex.submit(run_probe, audio_path, spec): pid for pid, spec in probes.items()}
        for fut in cf.as_completed(futs):
            pid = futs[fut]
            try:
                results[pid] = fut.result()
            except Exception as e:
                errors[pid] = f"{type(e).__name__}: {str(e)[:150]}"
    out = {
        "engine": "jev_probe",
        "audio": str(audio_path),
        "probes": {pid: {"label": probes[pid]["label"],
                         "value": results[pid]["value"],
                         "hit": results[pid]["hit"],
                         **({"threshold": probes[pid]["threshold"]}
                            if probes[pid].get("threshold") is not None else {})}
                   for pid in results},
        "uncovered_by_probes": UNCOVERED_AXES,
        "calibrated_on": CALIBRATED_ON,
        "degraded": None,
    }
    if errors:
        out["degraded"] = f"{len(errors)}/{len(probes)} 探针失败"
        out["probe_errors"] = errors
    return out


# ── P4 校准 ────────────────────────────────────────────────
P4_DIR = BASE / "data" / "probe" / "p4"
AXIS_OF_PROBE = {"probe_noise": "steady_noise", "probe_dropout": "dropout",
                 "probe_clipping": "clipping"}


def eval_p4():
    """P4 全量（34 条）跑缺陷探针，输出各轴梯度与命中表。"""
    check_weights()
    manifest = json.load(open(P4_DIR / "manifest.json"))
    cache = {}
    print(f"P4 校准（calibrated_on 将刷新自本次运行）")
    print(f"{'轴':14s} {'clean':>6s} " + " ".join(f"L{i:>2d}" for i in range(1, 5)) + "   命中(阈值)")
    for pid, ax in AXIS_OF_PROBE.items():
        spec = DEFECT_PROBES[pid]
        th = spec["threshold"]
        levels, hits = {}, {}
        for lv in [0, 1, 2, 3, 4]:
            stem = "clean" if lv == 0 else f"{ax}_L{lv}"
            vals = []
            for src in ["s0", "s1"]:
                f = P4_DIR / f"{stem}_{src}.wav"
                if not f.exists():
                    continue
                key = (pid, stem, src)
                if key not in cache:
                    cache[key] = run_probe(f, spec)["value"]
                vals.append(cache[key])
            levels[lv] = sum(vals) / len(vals) if vals else float("nan")
            hits[lv] = levels[lv] >= th if lv > 0 else None
        hit_str = f"{sum(1 for lv in range(1,5) if hits[lv])}/8"
        # 每源每档命中
        per_level = []
        for lv in range(1, 5):
            stem = f"{ax}_L{lv}"
            n = sum(1 for src in ["s0","s1"]
                    if (P4_DIR/f"{stem}_{src}.wav").exists()
                    and cache.get((pid, stem, src), 0) >= th)
            per_level.append(n)
        print(f"{ax:14s} {levels[0]:6.3f} " +
              " ".join(f"{levels[lv]:5.2f}" for lv in range(1, 5)) +
              f"   {sum(per_level)}/8  档内计数 {per_level} 阈值 {th}")
    # clean 虚警
    print(f"\nclean 虚警检查（目标 0/2）：")
    for src in ["s0", "s1"]:
        f = P4_DIR / f"clean_{src}.wav"
        row = []
        for pid in DEFECT_PROBES:
            v = cache.get((pid, "clean", src))
            if v is None:
                v = run_probe(f, DEFECT_PROBES[pid])["value"]
                cache[(pid, "clean", src)] = v
            hit = v >= DEFECT_PROBES[pid]["threshold"]
            row.append(f"{DEFECT_PROBES[pid]['label']}={v:.3f}{'●' if hit else ''}")
        print(f"  clean_{src}: " + "  ".join(row))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("probe")
    pp.add_argument("audio")
    pp.add_argument("--defects-only", action="store_true")
    pp.add_argument("--json", action="store_true", default=True)
    sub.add_parser("eval-p4")
    args = ap.parse_args()

    if args.cmd == "probe":
        out = probe_audio(args.audio, args.defects_only)
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        eval_p4()


if __name__ == "__main__":
    main()
