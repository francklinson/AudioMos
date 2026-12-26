#!/usr/bin/env python
"""
创建「丢包参数标定」MOS 实验组（4 条曲线 + 1 个训练，平台 API 自动化）

研究目标：承接 docs/quality_access/09、10 号文档——标定式 7-29 的 Ie/Bpl
与 R→MOS 映射曲线。与已有 detection 实验（①~⑥，测感知阈值）互补：
detection 回答"多少丢包能被听见"，本组回答"每个损伤条件折合多少 MOS"。

实验设计（组间设计，每听音人只做一个正式实验）：
  标定① MOS-2ms包-补0(均匀)      curve_id=pkt2_z
  标定② MOS-10ms包-补0(均匀)     curve_id=pkt10_z   ← 首推试测曲线
  标定③ MOS-10ms包-直接丢弃(均匀) curve_id=pkt10_d
  标定④ MOS-2ms包-直接丢弃(均匀)  curve_id=pkt2_d
  标定⑨ 训练实验（不计数）        跨度示例 5 条

每个正式实验的 stimuli 构成（44 试次 ≈ 25 分钟）：
  A 族曲线条件   8档丢包率(0/0.1/0.2/0.5/1/2/5/10%) × 4语料 = 32
  B 族标准锚     G.711 直通+4档丢包 × 2语料 = 10   （每实验都含，跨曲线对齐的关键）
  隐藏 QC        clean 重复 ×2                      （听音人自身一致性）
  注：B 族锚的 Ie=0/Bpl=4.3 是 G.113 Table I.4 已知值，拟合时自校验方法学。

关键约定（与 detection 实验一致，后端汇总依赖）：
  - stimuli.label = condition_id（如 pkt10_b1_R050、g711_R050、qc_clean_a）
  - stimuli.group = 丢包率数值字符串（"0"/"0.5"/"5"）→ 汇总按 group 排序
  - stimuli.role = "condition"
  - config.scale_steps = 9（9 档半分制 1.0~5.0），config.randomize = True

素材来源：data/packetloss/lossy/ + data/packetloss/calibration_manifest.csv
（由 gen_calibration_materials.py 生成；0~2% 档复用 detection 已有素材）

用法：
  # 先 dry-run 看清单
  .venv/bin/python scripts/create_calibration_experiments.py --user 工号 --dry-run
  # 正式创建并激活
  .venv/bin/python scripts/create_calibration_experiments.py --user 工号
  # 仅创建草稿不激活（试测推荐）
  .venv/bin/python scripts/create_calibration_experiments.py --user 工号 --no-activate
  # 密码走环境变量（避免命令行留痕）
  export AUDIOMOS_PWD=xxx
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
LOSSY_DIR = ROOT / "data" / "packetloss" / "lossy"
CAL_MANIFEST = ROOT / "data" / "packetloss" / "calibration_manifest.csv"

BASE = os.getenv("AUDIOMOS_BASE", "http://127.0.0.1:8002")

# 曲线定义：(curve_id, 实验名)。倒序创建使标定①排列表最前（列表按 created_at 倒序）。
CURVES = [
    ("pkt2_z",  "【标定R1-①】听感打分-丢包1(2ms包·补零·均匀)→拟合Ie/Bpl"),
    ("pkt10_z", "【标定R1-②】听感打分-丢包2(10ms包·补零·均匀)→拟合Ie/Bpl"),
    ("pkt10_d", "【标定R1-③】听感打分-丢包3(10ms包·前移·均匀)→拟合Ie/Bpl"),
    ("pkt2_d",  "【标定R1-④】听感打分-丢包4(2ms包·前移·均匀)→拟合Ie/Bpl"),
]
# 训练实验：跨度示例（clean / 中度 / 重度 / G.711锚 / 2ms重度）
TRAINING_FILES = [
    ("pkt10_b1_R000__ref_003.wav", "train_clean"),
    ("pkt10_b1_R100_z__ref_003.wav", "train_1pct"),
    ("pkt10_b1_R1000_z__ref_003.wav", "train_10pct"),
    ("g711_R500__ref_001.wav", "train_g711_5pct"),
    ("pkt2_b1_R1000_z__ref_003.wav", "train_2ms_10pct"),
]


def login(user: str, pwd: str) -> str:
    r = requests.post(f"{BASE}/api/auth/login",
                      data={"username": user, "password": pwd}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]


def manifest_rows() -> list:
    if not CAL_MANIFEST.exists():
        print(f"[错误] 标定清单不存在，先跑 gen_calibration_materials.py", file=sys.stderr)
        sys.exit(1)
    with open(CAL_MANIFEST, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rate_group(loss_pct: str) -> str:
    """丢包率数值字符串（与 detection 实验约定一致："0"/"0.5"/"5"）。"""
    rate = float(loss_pct)
    return str(int(rate)) if rate == int(rate) else str(rate)


def build_stimuli(rows: list, curve_id: str) -> list:
    """一条曲线的 stimuli：曲线条件(32) + G.711锚(10) + 隐藏QC(2) = 44。"""
    out = []
    sid = 0

    def add(file, label, group):
        nonlocal sid
        sid += 1
        out.append({
            "stimulus_id": f"s{sid}",
            "label": label,
            "role": "condition",
            "group": group,
            "audio_path": file,
        })

    for r in rows:
        if r["family"] == "curve" and r["curve_id"] == curve_id:
            add(r["file"], r["condition_id"], rate_group(r["loss_pct"]))
        elif r["family"] == "anchor":
            add(r["file"], r["condition_id"], rate_group(r["loss_pct"]))
    # 隐藏 QC：clean 重复（所有曲线共用同两份文件，每实验独立 stimuli）
    for r in rows:
        if r["family"] == "qc":
            add(r["file"], r["condition_id"], "0")
    return out


def build_training_stimuli() -> list:
    return [{"stimulus_id": f"s{i+1}", "label": lab, "role": "condition",
             "group": "", "audio_path": fn}
            for i, (fn, lab) in enumerate(TRAINING_FILES)]


def create_experiment(token, name, exp_type, config, stimuli) -> str:
    r = requests.post(f"{BASE}/api/subjective/experiments",
                      headers={"Authorization": f"Bearer {token}"},
                      json={"name": name, "type": exp_type, "config": config,
                            "stimuli": stimuli}, timeout=15)
    r.raise_for_status()
    exp = r.json()
    print(f"[创建] {exp_type:6} {exp['experiment_id'][:8]}  {name}  (stimuli={len(stimuli)})")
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
                      files=files_payload, timeout=300)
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
    ap = argparse.ArgumentParser(description="创建丢包参数标定 MOS 实验组")
    ap.add_argument("--user", required=True, help="内网账号（CAS 已启用）")
    ap.add_argument("--pwd", default=os.getenv("AUDIOMOS_PWD"),
                    help="密码，默认读环境变量 AUDIOMOS_PWD")
    ap.add_argument("--curve", choices=[c[0] for c in CURVES], nargs="*",
                    default=None, help="只建指定曲线（默认全部4条+训练）")
    ap.add_argument("--no-training", action="store_true", help="不建训练实验")
    ap.add_argument("--no-activate", action="store_true", help="仅建草稿不激活")
    ap.add_argument("--dry-run", action="store_true", help="只打印 stimuli 清单不创建")
    args = ap.parse_args()

    if not args.dry_run and not args.pwd:
        print("[错误] 缺密码：--pwd 或环境变量 AUDIOMOS_PWD", file=sys.stderr)
        sys.exit(1)

    rows = manifest_rows()
    print(f"标定清单: {len(rows)} 条\n")
    curves = [(cid, name) for cid, name in CURVES if not args.curve or cid in args.curve]

    if args.dry_run:
        for cid, name in curves:
            stim = build_stimuli(rows, cid)
            n_curve = sum(1 for r in rows if r["family"] == "curve" and r["curve_id"] == cid)
            print(f"=== {name}  共{len(stim)}试次 (曲线{n_curve} + 锚10 + QC2)")
            for s in stim[:4]:
                print(f"    {s['stimulus_id']}  {s['label']:22}  group={s['group']}")
            print(f"    ... 共 {len(stim)} 条")
        print("\n[dry-run] 未创建任何实验")
        return

    print(f"登录 {BASE} (用户 {args.user}) ...")
    token = login(args.user, args.pwd)

    # 训练实验（倒序建在最后→列表中排最底）
    created = []
    if not args.no_training:
        stim = build_training_stimuli()
        cfg = {"randomize": False, "scale_steps": 9}
        eid = create_experiment(token, "【标定R1-训练】入门练习(不计数)-先听懂打分尺度", "mos", cfg, stim)
        upload_files(token, eid, [s["audio_path"] for s in stim])
        created.append((eid, "训练"))

    # 正式实验（倒序创建，标定①排最前）
    for cid, name in reversed(curves):
        stim = build_stimuli(rows, cid)
        cfg = {"randomize": True, "scale_steps": 9}
        eid = create_experiment(token, name, "mos", cfg, stim)
        upload_files(token, eid, sorted({s["audio_path"] for s in stim}))
        if not args.no_activate:
            activate(token, eid)
        created.append((eid, name))

    print("\n== 实验清单 ==")
    for eid, name in created:
        print(f"  {eid}  {name}")
    print("\n听音安排（组内设计，2026-10-31 修正，依据 docs/quality_access/06 §2.4 审计）：")
    print("  · 同一批 15~18 人做完全部 4 条曲线（一人一次坐着做一条，断点续传，四天完成）")
    print("  · 曲线顺序在人间平衡（拉丁方），抵消顺序效应")
    print("  · 必须先完成训练实验⑨，再发正式实验链接（虚警 26~36% 的教训）")
    print("  · 先派 5 人试测标定②走通流程，再铺全量")


if __name__ == "__main__":
    main()
