#!/usr/bin/env python
"""
通过平台 API 自动创建「丢包感知阈值」测评的 detection 实验（2 条曲线）。

研究目标：无线音箱在多少【丢包率】下用户能感知异常 → 反控无线质量门限。
场景：两种包配置（一个包=2ms 或 10ms 音频），本轮测【均匀丢包】（每次孤立丢一个包）。
均匀丢包下丢包率=缺失占比，横轴直接对应可控制的无线丢包率。
连续丢包（突发）另作一个实验，不在本脚本范围。

2 种包配置 × 2 种 PLC（丢包补偿）方案 = 4 条独立检出率曲线，各给一个感知阈值：
  1) 2ms 包 / 补0       孤立丢包，缺口 2ms 填静音（时长不变）
  2) 2ms 包 / 直接丢弃  孤立丢包，缺口 2ms 跳过前移（时长缩短）
  3) 10ms 包 / 补0      孤立丢包，缺口 10ms 填静音（时长不变）
  4) 10ms 包 / 直接丢弃 孤立丢包，缺口 10ms 跳过前移（时长缩短）

每条曲线含 8 个丢包率点（0/0.05/0.1/0.2/0.5/1/3/5%），其中 0% 为 clean
（用于测虚警率），每点 × N 语料 = 8N 试次/听音人/曲线。

关键约定（后端汇总依赖）：
  - stimuli.label = condition_id（如 pkt10_R050、pkt2_R100）
  - stimuli.group = 丢包率数值字符串（如 "0"、"0.5"、"1"）→ 后端按 group 排序画曲线、提取虚警
  - stimuli.role = "condition"

素材来源：data/packetloss/lossy/（由 inject_packetloss.py 生成）
用法：
  .venv/bin/python scripts/create_subjective_experiments.py
  .venv/bin/python scripts/create_subjective_experiments.py --no-activate  # 仅草稿
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
LOSSY_DIR = ROOT / "data" / "packetloss" / "lossy"
MANIFEST = ROOT / "data" / "packetloss" / "manifest.csv"

# 2026-12-08 评审修复：凭据改为环境变量注入，勿硬编码回仓库
BASE = os.environ.get("AUDIOMOS_API", "http://127.0.0.1:8002")
USER = os.environ.get("AUDIOMOS_USER", "admin")
PWD = os.environ.get("AUDIOMOS_PASS", "")

# 实验曲线定义：(pkt_ms, burst_depth, plc, 标签, 实验名, 序号)
# 两批实验，由 --mode 参数选择：
#   uniform  均匀丢包：单变量法 3 条
#     ①2ms-补0  ②10ms-补0  ③10ms-丢弃
#     ②作公共锚点：①vs②看包大小，②vs③看PLC方案
#   burst    突发丢包：固定10ms包+补0，扫突发深度2/4/8 = 3 条
#     ④深度2  ⑤深度4  ⑥深度8（深度1=均匀即②，不重复）
# 列表按 created_at 倒序显示，故按 ⑥→① 倒序创建，使①排最前。
UNIFORM_CURVES = [
    (2,  1, "zerofill", "2ms包-补0",       "① 丢包感知-2ms包-补0(均匀)"),
    (10, 1, "zerofill", "10ms包-补0",      "② 丢包感知-10ms包-补0(均匀)"),
    (10, 1, "discard",  "10ms包-直接丢弃", "③ 丢包感知-10ms包-直接丢弃(均匀)"),
]
BURST_CURVES = [
    (10, 2, "zerofill", "10ms包-补0-突发2包", "④ 突发丢包-10ms包-补0-深度2"),
    (10, 4, "zerofill", "10ms包-补0-突发4包", "⑤ 突发丢包-10ms包-补0-深度4"),
    (10, 8, "zerofill", "10ms包-补0-突发8包", "⑥ 突发丢包-10ms包-补0-深度8"),
]
# 倒序排列：列表按 created_at 倒序，先建⑥最后建① → ① created_at 最新排最前
CURVES = list(reversed(BURST_CURVES)) + list(reversed(UNIFORM_CURVES))  # 默认全部；--mode 可筛选


def login() -> str:
    if not PWD:
        print("[错误] 未设置 AUDIOMOS_PASS 环境变量（平台 admin 密码）", file=sys.stderr)
        sys.exit(1)
    r = requests.post(f"{BASE}/api/auth/login",
                      data={"username": USER, "password": PWD}, timeout=10)
    r.raise_for_status()
    return r.json()["access_token"]


def manifest_rows() -> list:
    if not MANIFEST.exists():
        print("[错误] manifest 不存在，先跑 inject_packetloss.py", file=sys.stderr)
        sys.exit(1)
    with open(MANIFEST, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_stimuli(rows: list, pkt_ms: int, burst_depth: int, plc: str) -> list:
    """构造一条曲线的 stimuli。按 (包大小, 突发深度, plc) 匹配 manifest 行。
    label=condition_id, group=丢包率数值字符串, role=condition。
    group 存丢包率（loss_pct），后端按它排序画曲线、提取 0% 虚警。
    0% clean 所有曲线共用同一文件，按首个 plc 收录。"""
    out = []
    sid = 0
    # 匹配条件：pkt_ms 和 burst_depth 一致；plc 匹配（0% 除外）
    for r in rows:
        if int(r["pkt_ms"]) != pkt_ms:
            continue
        if int(r["burst_depth"]) != burst_depth:
            continue
        rate = float(r["loss_pct"])
        # 0% clean 所有曲线同文件，只收 plc 匹配的第一份（避免重复）
        if rate > 0.0 and r["plc"] != plc:
            continue
        sid += 1
        grp = str(int(rate)) if rate == int(rate) else str(rate)
        out.append({
            "stimulus_id": f"s{sid}",
            "label": r["condition_id"],
            "role": "condition",
            "group": grp,
            "audio_path": r["file"],
        })
    return out


def create_experiment(token, name, exp_type, config, stimuli) -> str:
    r = requests.post(f"{BASE}/api/subjective/experiments",
                      headers={"Authorization": f"Bearer {token}"},
                      json={"name": name, "type": exp_type, "config": config,
                            "stimuli": stimuli}, timeout=15)
    r.raise_for_status()
    exp = r.json()
    print(f"[创建] {exp_type:10} {exp['experiment_id']}  {name}  (stimuli={len(stimuli)})")
    return exp["experiment_id"]


def upload_files(token, exp_id, filenames):
    files_payload, opened = [], []
    for fn in filenames:
        p = LOSSY_DIR / fn
        if not p.exists():
            print(f"[警告] 文件不存在: {fn}", file=sys.stderr)
            continue
        fh = open(p, "rb")
        opened.append(fh)
        files_payload.append(("files", (fn, fh, "audio/wav")))
    r = requests.post(f"{BASE}/api/subjective/experiments/{exp_id}/stimuli",
                      headers={"Authorization": f"Bearer {token}"},
                      files=files_payload, timeout=180)
    for fh in opened:
        fh.close()
    r.raise_for_status()
    print(f"[上传] {exp_id[:8]}  {r.json().get('count', '?')} 个文件")


def activate(token, exp_id) -> dict:
    r = requests.post(f"{BASE}/api/subjective/experiments/{exp_id}/activate",
                      headers={"Authorization": f"Bearer {token}"}, timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    ap = argparse.ArgumentParser(description="创建丢包感知阈值 detection 实验")
    ap.add_argument("--mode", choices=["uniform", "burst", "all"], default="all",
                    help="创建哪批实验：uniform=均匀丢包4条 / burst=突发丢包4条 / all=全部8条（默认）")
    ap.add_argument("--no-activate", action="store_true", help="仅建草稿不激活")
    args = ap.parse_args()

    print(f"登录 {BASE} ...")
    token = login()
    rows = manifest_rows()
    print(f"manifest: {len(rows)} 文件\n")

    if args.mode == "uniform":
        curves = list(reversed(UNIFORM_CURVES))   # ③→②→① 倒序建，①排最前
    elif args.mode == "burst":
        curves = list(reversed(BURST_CURVES))      # ⑥→⑤→④ 倒序建，④排最前
    else:
        curves = CURVES                             # 已是 ⑥…① 全倒序

    results = []
    for pkt_ms, burst_depth, plc, curve_label, name in curves:
        stimuli = build_stimuli(rows, pkt_ms, burst_depth, plc)
        if not stimuli:
            print(f"[跳过] {name} 无 stimuli")
            continue
        # detection 配置：随机化 + 允许无法判断
        config = {"randomize": True, "abnormal_label": "有异常", "unforced": "无法判断"}
        exp_id = create_experiment(token, name, "detection", config, stimuli)
        filenames = list({s["audio_path"] for s in stimuli})
        upload_files(token, exp_id, filenames)
        info = {"name": name, "exp_id": exp_id, "curve": curve_label, "n": len(stimuli)}
        if not args.no_activate:
            exp = activate(token, exp_id)
            info["access_token"] = exp.get("access_token")
        results.append(info)
        print()

    print("=" * 64)
    print("丢包感知阈值测评 — detection 实验创建完成")
    print("=" * 64)
    for r in results:
        print(f"\n[{r['curve']}] {r['name']}")
        print(f"   ID: {r['exp_id']}")
        print(f"   试次/听音人: {r['n']}")
        if r.get("access_token"):
            print(f"   听音链接: {BASE}/?token={quote(r['access_token'])}")
    print("\n说明：每条曲线含 0%~5% 共 8 档丢包率（含 0% clean 测虚警），")
    print("听音人逐段判断有无异常，汇总为检出率曲线 + d' 阈值。")
    print("突发实验：固定10ms包+补0，扫突发深度1/2/4/8(缺口10/20/40/80ms)。")
    print("深度1=均匀丢包；深度越大缺口越大越疏，测突发深度对感知阈值的影响。")


if __name__ == "__main__":
    main()
