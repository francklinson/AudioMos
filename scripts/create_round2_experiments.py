#!/usr/bin/env python
"""
创建第二轮标定 MOS 实验组（突发/密度/音乐域，平台 API 自动化）

承接第一轮（均匀丢包 Ie/Bpl）之后的三个待答问题：
  Q1: Bpl 在突发区还成立吗？        → 深度扫描 b2/b4/b8（填 Bpl<16+突发标准空格）
  Q2: BurstR 修正项要不要？         → 密度扫描 b8d50/b8d25（窗内密度 vs 连续）
  Q3: 参数能迁移到音乐播放场景吗？  → music10_z / music10_d（纯mos，方法与第一轮一致）

实验矩阵（素材全部来自 round2_manifest.csv，已生成验证）：
  突发②  MOS-深度2包    curve_id=b2    4档×4语料 + clean4 + 锚10 + QC2 = 32试次
  突发③  MOS-深度4包    curve_id=b4    同上
  突发④  MOS-深度8包    curve_id=b8    同上
  密度⑤  MOS-密度50%    curve_id=b8d50 3档×4语料 + clean4 + 锚10 + QC2 = 27试次
  密度⑥  MOS-密度25%    curve_id=b8d25 同上
  音乐⑦  MOS-音乐补零 curve_id=music10_z 7档×3曲 + QC2 = 23试次 (纯mos)
  音乐⑧  MOS-音乐前移 curve_id=music10_d 同上

分析对照（第一轮已标定的均匀丢包基线）：
  · 突发②③④ 与第一轮 pkt10_z 同丢包率点对比 → Bpl(深度) 修正表
  · 密度⑤⑥ 与突发④（同为深度8、总丢包率相同）对比 → BurstR 是否等价
  · 音乐⑦⑧ 与第一轮 pkt10_z/d 同丢包率点对比 → 跨域迁移系数
锚与 QC 沿用第一轮素材（跨轮可比性）。

用法：
  export AUDIOMOS_PWD=xxx
  .venv/bin/python scripts/create_round2_experiments.py --user 工号 --dry-run
  .venv/bin/python scripts/create_round2_experiments.py --user 工号
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
LOSSY_DIR = ROOT / "data" / "packetloss" / "lossy"
R2_MANIFEST = ROOT / "data" / "packetloss" / "round2_manifest.csv"
CAL_MANIFEST = ROOT / "data" / "packetloss" / "calibration_manifest.csv"

BASE = os.getenv("AUDIOMOS_BASE", "http://127.0.0.1:8002")

# (curve_id, 实验名, 实验类型, 说明)。倒序创建使突发②排列表最前。
# 音乐域用纯 mos（与第一轮方法一致）：平台参考为实验级全局，三首歌轮换时
# 无法逐条对照同曲 clean；且迁移系数要求两轮方法严格一致（2026-11-20 修正）。
EXPERIMENTS = [
    ("b8d25",     "【标定R2-⑥】听感打分-突发密度25%(窗内丢四分之一)→BurstR是否需要",     "mos",     "密度扫描下点"),
    ("b8d50",     "【标定R2-⑤】听感打分-突发密度50%(窗内丢一半)→BurstR是否需要",     "mos",     "密度扫描上点"),
    ("music10_d", "【标定R2-⑧】音乐打分(渡口等3曲·前移)→参数能否迁移到音乐",         "mos",     "音乐域前移PLC"),
    ("music10_z", "【标定R2-⑦】音乐打分(渡口等3曲·补零)→参数能否迁移到音乐",         "mos",     "音乐域补零PLC"),
    ("b8",        "【标定R2-④】听感打分-突发丢包(一次连丢8包)→Bpl随深度修正",           "mos",     "深度扫描上点"),
    ("b4",        "【标定R2-③】听感打分-突发丢包(一次连丢4包)→Bpl随深度修正",           "mos",     "深度扫描中点"),
    ("b2",        "【标定R2-②】听感打分-突发丢包(一次连丢2包)→Bpl随深度修正",           "mos",     "深度扫描下点"),
]


def login(user: str, pwd: str) -> str:
    r = requests.post(f"{BASE}/api/auth/login",
                      data={"username": user, "password": pwd}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]


def read_manifest(path: Path) -> list:
    if not path.exists():
        print(f"[错误] 清单不存在: {path}", file=sys.stderr)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rate_group(loss_pct: str) -> str:
    rate = float(loss_pct)
    return str(int(rate)) if rate == int(rate) else str(rate)


def build_stimuli(r2rows: list, calrows: list, curve_id: str, exp_type: str) -> list:
    """一条曲线 stimuli：曲线条件(含clean) + G.711锚(10) + QC(2)。"""
    out = []
    sid = 0

    def add(file, label, group, role="condition"):
        nonlocal sid
        sid += 1
        out.append({
            "stimulus_id": f"s{sid}",
            "label": label,
            "role": role,
            "group": group,
            "audio_path": file,
        })

    # 曲线条件（突发族清单自带 clean 行；音乐族 R000 即 clean）
    for r in r2rows:
        if r["curve_id"] == curve_id:
            add(r["file"], r["condition_id"], rate_group(r["loss_pct"]))

    if curve_id.startswith("music"):
        # 音乐域纯 mos：不加 16k 语音锚/QC（素材域须一致），QC 用音乐
        # clean 重复承担。clean 对照靠实验内 R000 三曲。
        for fn, lbl in [("m10_b1_R000__渡口.wav", "qc_music_clean"),
                        ("m10_b1_R000__青藏高原.wav", "qc_music_clean_b")]:
            add(fn, lbl, "0")
    else:
        # 语音域：G.711 锚 + 隐藏 QC（第一轮素材，跨轮对齐关键）
        for r in calrows:
            if r["family"] == "anchor":
                add(r["file"], r["condition_id"], rate_group(r["loss_pct"]))
        for r in calrows:
            if r["family"] == "qc":
                add(r["file"], r["condition_id"], "0")
    return out


def create_experiment(token, name, exp_type, config, stimuli) -> str:
    r = requests.post(f"{BASE}/api/subjective/experiments",
                      headers={"Authorization": f"Bearer {token}"},
                      json={"name": name, "type": exp_type, "config": config,
                            "stimuli": stimuli}, timeout=15)
    r.raise_for_status()
    exp = r.json()
    print(f"[创建] {exp_type:7} {exp['experiment_id'][:8]}  {name}  (stimuli={len(stimuli)})")
    return exp["experiment_id"]


def upload_files(token, exp_id, filenames):
    files_payload, opened = [], []
    for fn in filenames:
        p = LOSSY_DIR / fn
        if not p.exists():
            print(f"[错误] 文件不存在: {fn}", file=sys.stderr)
            sys.exit(1)
        fh = open(p, "rb")
        opened.append(fh)
        files_payload.append(("files", (fn, fh, "audio/wav")))
    r = requests.post(f"{BASE}/api/subjective/experiments/{exp_id}/stimuli",
                      headers={"Authorization": f"Bearer {token}"},
                      files=files_payload, timeout=600)
    for fh in opened:
        fh.close()
    r.raise_for_status()
    print(f"[上传] {exp_id[:8]}  {r.json().get('count', '?')} 个文件")


def activate(token, exp_id):
    r = requests.post(f"{BASE}/api/subjective/experiments/{exp_id}/activate",
                      headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r.raise_for_status()
    print(f"[激活] {exp_id[:8]}")


def main():
    ap = argparse.ArgumentParser(description="创建第二轮标定实验组（突发/密度/音乐域）")
    ap.add_argument("--user", required=True, help="内网账号")
    ap.add_argument("--pwd", default=os.getenv("AUDIOMOS_PWD"))
    ap.add_argument("--curve", choices=[e[0] for e in EXPERIMENTS], nargs="*",
                    default=None, help="只建指定曲线（默认全部7个）")
    ap.add_argument("--no-activate", action="store_true", help="仅建草稿不激活")
    ap.add_argument("--dry-run", action="store_true", help="只打印清单不创建")
    args = ap.parse_args()

    if not args.dry_run and not args.pwd:
        print("[错误] 缺密码：--pwd 或环境变量 AUDIOMOS_PWD", file=sys.stderr)
        sys.exit(1)

    r2rows = read_manifest(R2_MANIFEST)
    calrows = read_manifest(CAL_MANIFEST)
    exps = [e for e in EXPERIMENTS if not args.curve or e[0] in args.curve]

    if args.dry_run:
        for cid, name, etype, _desc in exps:
            stim = build_stimuli(r2rows, calrows, cid, etype)
            n_curve = sum(1 for s in stim if s["role"] == "condition")
            n_anchor = sum(1 for s in stim if s["label"].startswith("g711"))
            extra = f"锚{n_anchor} + " if n_anchor else ""
            print(f"=== {name}  ({etype})  共{len(stim)} stimuli "
                  f"(条件{n_curve} + {extra}QC2)")
            for s in stim[:5]:
                print(f"    {s['stimulus_id']}  {s['label']:26}  role={s['role']:9}  group={s['group']}")
            print(f"    ... 共 {len(stim)} 条\n")
        print("[dry-run] 未创建任何实验")
        return

    print(f"登录 {BASE} (用户 {args.user}) ...")
    token = login(args.user, args.pwd)

    created = []
    for cid, name, etype, _desc in reversed(exps):
        stim = build_stimuli(r2rows, calrows, cid, etype)
        cfg = {"randomize": True, "scale_steps": 9}
        eid = create_experiment(token, name, etype, cfg, stim)
        upload_files(token, eid, sorted({s["audio_path"] for s in stim}))
        if not args.no_activate:
            activate(token, eid)
        created.append((eid, name))

    print("\n== 第二轮实验清单 ==")
    for eid, name in created:
        print(f"  {eid}  {name}")
    print("\n听音安排（沿用第一轮组内设计）：")
    print("  · 与第一轮同一批人（至少 10 人重叠），锚与QC相同可直接跨轮对比")
    print("  · 音乐域实验单独时段（48k 音乐听感与 16k 语音不同，避免标尺干扰）")
    print("  · 分析要点：突发②③④ vs 第一轮同丢包率点 → Bpl(深度)；⑤⑥ vs ④ → BurstR")


if __name__ == "__main__":
    main()
