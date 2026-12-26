#!/usr/bin/env python3
"""
创建「音箱音质评估」主观 MOS 实验：19 段素材 × 21 档劣化 = 399 试次。

前置：先跑 degrade_speaker_materials.py 生成素材与 manifest。
CAS 已启用，须用内网账号登录（--user 你的域账号 --pwd 你的密码，
或 export AUDIOMOS_PWD=... 后只传 --user）。

用法：
  python3 scripts/create_speaker_eval_experiment.py --user zhouchenghao@tp-link.com.cn --dry-run
  python3 scripts/create_speaker_eval_experiment.py --user zhouchenghao@tp-link.com.cn
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
STIM_DIR = ROOT / "data" / "subjective" / "speaker_eval" / "stimuli"
MANIFEST = ROOT / "data" / "subjective" / "speaker_eval" / "manifest.csv"

BASE = "http://127.0.0.1:8002"
EXP_NAME = "音箱音质评估-19素材×21劣化全量"
# 9 档半档量表（1.0~5.0 步进 0.5），与丢包标定实验口径一致
CONFIG = {"randomize": True, "scale_steps": 9}


def login(user: str, pwd: str) -> str:
    r = requests.post(f"{BASE}/api/auth/login",
                      data={"username": user, "password": pwd}, timeout=15)
    r.raise_for_status()
    return r.json()["access_token"]


def build_stimuli(rows):
    """label=条件，group=损伤家族（后端按 group 归类汇总）。"""
    stim, sid = [], 0
    for r in rows:
        sid += 1
        stim.append({
            "stimulus_id": f"s{sid}",
            "label": r["condition_id"],
            "role": "condition",
            "group": r["family"],
            "audio_path": r["file"],
        })
    return stim


def create_experiment(token, name, exp_type, config, stimuli):
    r = requests.post(f"{BASE}/api/subjective/experiments",
                      headers={"Authorization": f"Bearer {token}"},
                      json={"name": name, "type": exp_type, "config": config,
                            "stimuli": stimuli}, timeout=30)
    r.raise_for_status()
    exp = r.json()
    print(f"[创建] {exp['experiment_id']}  {name}  (stimuli={len(stimuli)})")
    return exp["experiment_id"]


def upload_files(token, exp_id, filenames):
    BULK = 40  # 分批上传，避免单请求过大
    total = 0
    for i in range(0, len(filenames), BULK):
        chunk = filenames[i:i + BULK]
        files_payload, opened = [], []
        for fn in chunk:
            fh = open(STIM_DIR / fn, "rb")
            opened.append(fh)
            files_payload.append(("files", (fn, fh, "audio/wav")))
        r = requests.post(
            f"{BASE}/api/subjective/experiments/{exp_id}/stimuli",
            headers={"Authorization": f"Bearer {token}"},
            files=files_payload, timeout=600)
        for fh in opened:
            fh.close()
        r.raise_for_status()
        total += r.json().get("count", len(chunk))
        print(f"  [上传] {min(i+BULK, len(filenames))}/{len(filenames)}")
    return total


def activate(token, exp_id):
    r = requests.post(
        f"{BASE}/api/subjective/experiments/{exp_id}/activate",
        headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="内网账号（CAS 已启用）")
    ap.add_argument("--pwd", default=os.getenv("AUDIOMOS_PWD"),
                    help="密码，默认读环境变量 AUDIOMOS_PWD")
    ap.add_argument("--dry-run", action="store_true", help="只打印不创建")
    args = ap.parse_args()

    if not MANIFEST.exists():
        print(f"[错误] manifest 不存在，先跑 degrade_speaker_materials.py",
              file=sys.stderr)
        sys.exit(1)
    with open(MANIFEST, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    print(f"manifest: {len(rows)} 个试次文件")

    stim = build_stimuli(rows)
    missing = [s["audio_path"] for s in stim
               if not (STIM_DIR / s["audio_path"]).exists()]
    if missing:
        print(f"[错误] {len(missing)} 个文件缺失，如 {missing[:3]}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        fams = {}
        for s in stim:
            fams[s["group"]] = fams.get(s["group"], 0) + 1
        print(f"[dry-run] 实验名: {EXP_NAME}")
        print(f"[dry-run] 试次总数: {len(stim)}  家族分布: {fams}")
        return

    if not args.pwd:
        print("[错误] 缺密码：--pwd 或环境变量 AUDIOMOS_PWD", file=sys.stderr)
        sys.exit(1)

    print(f"登录 {BASE} (用户 {args.user}) ...")
    token = login(args.user, args.pwd)
    exp_id = create_experiment(token, EXP_NAME, "mos", CONFIG, stim)
    upload_files(token, exp_id, [s["audio_path"] for s in stim])
    exp = activate(token, exp_id)
    print("\n" + "=" * 64)
    print(f"实验创建并激活完成")
    print(f"  ID: {exp_id}")
    print(f"  试次/听音人: {len(stim)}（每人全量，随机顺序）")
    print(f"  听音链接: {BASE}/?token={quote(exp.get('access_token',''))}")


if __name__ == "__main__":
    main()
