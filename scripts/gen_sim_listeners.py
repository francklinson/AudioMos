#!/usr/bin/env python
"""基于 zhouchenghao 的真实单人作答，仿真生成 14 个听音人会话，用于全流程演练。

设计原则（对齐 docs/quality_access/10 号文档的采集方案）：
- 每个仿真听音人 = 真实作答 + 个体效应 + 试次级噪音
- 个体效应：整体偏移(偏严/偏松)、量表压缩(用量表宽度不一)、
  疲劳斜率(后半程更严，试测实测 -0.3 分)
- 试次级噪音：截断正态，σ 随丢包率升高略增(损伤重的条件更难稳定打分)
- 埋入 2 个预期会被 QC 剔除的异常听音人：
  * sim_L13 「乱打」：与真实作答相关但大幅加噪且打分范围异常窄(IQR 剔除线)
  * sim_L14 「反向」：与丢包率正相关(越差打分越高)，ICC 应掉到「差」
- 答案全部对齐 9 档半分制刻度 (1.0~5.0, 0.5 步进)，模拟真实点按行为
- response_time_ms 从真实作答的分布采样，保证时长特征一致

写入位置：data/subjective/experiments/<exp_id>/sessions/<session_id>.json
格式与 create_session/append_answer 产物完全一致，summary/导出/PDF 无需改动即可消费。

用法：
  .venv/bin/python scripts/gen_sim_listeners.py --apply   # 写入
  .venv/bin/python scripts/gen_sim_listeners.py           # dry-run 只打印
"""

import argparse
import copy
import glob
import json
import random
import re
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SESS_DIR = ROOT / "data" / "subjective" / "experiments"

# 实验轮次注册表：--round 1 / --round 2 选择要仿真的实验组
ROUND1 = [
    "28f4ed2c-3caf-4737-8f8d-58402597ffb6",  # R1① 2ms包·补零
    "c4aabe6b-f88b-4a40-b43f-8c95b3a57c9a",  # R1② 10ms包·补零
    "43b820e4-24a1-42c0-951d-96ffc420ce8f",  # R1③ 10ms包·前移
    "dda0a85e-e8f1-4fdf-bc4b-587ded85b136",  # R1④ 2ms包·前移
]
ROUND2 = [
    "e825eb5d-2df4-45f9-9a44-cb03a3627377",  # R2② 突发深度2包
    "d0fff05b-5535-410a-b34d-588dd04c8310",  # R2③ 突发深度4包
    "2fa41345-6b7b-4113-8786-78ab608b303f",  # R2④ 突发深度8包
    "5708fbc4-5a98-409e-8fc9-7ec48857ecc1",  # R2⑤ 密度50%
    "c25a02b9-6c29-4d71-aca1-45fc74a356a3",  # R2⑥ 密度25%
    "bfac0e00-55f3-4564-9cb8-b92bf68c9e59",  # R2⑦ 音乐补零
    "3372c4e2-e746-49c8-9c34-4c51a151270d",  # R2⑧ 音乐前移
]
ROUNDS = {"1": ROUND1, "2": ROUND2}

# ── 仿真听音人档案 ──────────────────────────────────────────
# (id, 整体偏移, 压缩系数(1=同量表), 疲劳斜率(全程漂移), 噪音σ基准)
# 偏移覆盖 ±0.6（真实人群的宽容度差异），疲劳取试测实测 -0.3 附近分布
PROFILES = [
    ("sim_L01", -0.15, 1.00, -0.20, 0.35),
    ("sim_L02", +0.20, 0.90, -0.35, 0.30),
    ("sim_L03", -0.40, 1.10, -0.10, 0.40),
    ("sim_L04", +0.45, 0.85, -0.30, 0.25),
    ("sim_L05", -0.05, 1.05, -0.40, 0.45),
    ("sim_L06", +0.30, 0.95, -0.15, 0.35),
    ("sim_L07", -0.55, 1.15, -0.25, 0.30),
    ("sim_L08", +0.10, 0.90, -0.30, 0.40),
    ("sim_L09", -0.25, 1.00, -0.20, 0.35),
    ("sim_L10", +0.35, 1.10, -0.35, 0.30),
    ("sim_L11", -0.10, 0.95, -0.10, 0.50),
    ("sim_L12", +0.15, 1.05, -0.40, 0.35),
    # ↓ 预期被 QC 剔除 ↓
    ("sim_L13", 0.00, 0.30, 0.00, 0.90),   # 乱打：压缩到窄区间+大噪音 → IQR/极差异常
    ("sim_L14", 0.00, 1.00, 0.00, 0.30),   # 反向：与丢包正相关 → ICC 掉队
]


def loss_of(label: str) -> float | None:
    # 2026-12-08 评审修复（P2）：与 fit_emodel_mapping.py 对齐——
    # 1) 正则漏掉 m10_b1_R* / pkt10_b8d*_R* 两类标签（第二轮实验）；
    # 2) 编码约定为 R后数字 × 0.01 = 丢包率%（R100=1%, R1000=10%），原 /10 错一个量级。
    m = re.match(r"(?:pkt\d+_b\d+(?:d\d+)?|m\d+_b\d+|g711)_R(\d+)", label)
    return int(m.group(1)) / 100.0 if m else None


def snap(v: float) -> float:
    """吸附到 9 档半分制刻度，限制在量表内。"""
    return round(min(5.0, max(1.0, round(v * 2) / 2)), 1)


def clamp_noise(rng: random.Random, mu: float, sigma: float) -> float:
    # 截断在 ±2.5σ，避免极端尾巴把 1% 档打飞到 4.5
    # 2026-11-21 评审修复：原实现取了两个独立高斯样本（用第二个判截断、返回第一个），
    # 导致截断失效（实测越界 ±4.9σ）。改为单样本就地截断。
    if sigma <= 0:
        return mu
    d = rng.gauss(mu, sigma)
    if d > mu + 2.5 * sigma:
        return mu + 2.5 * sigma
    if d < mu - 2.5 * sigma:
        return mu - 2.5 * sigma
    return d


def simulate_session(real_session: dict, profile: tuple, order_frac: float) -> dict:
    """从真实会话派生一个仿真会话。order_frac: 该实验在听音人顺序中的位置(0~1)。"""
    lid, offset, compress, fatigue, sigma = profile
    rng = random.Random(str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{lid}:{real_session['experiment_id']}")))
    trials = real_session["trials"]
    answers = {a["trial_index"]: a for a in real_session["answers"]}

    sim = {
        "session_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"sim:{lid}:{real_session['experiment_id']}")),
        "experiment_id": real_session["experiment_id"],
        "listener_id": lid,
        "client_ip": "127.0.0.1",
        "status": "completed",
        "started_at": real_session["started_at"],
        "completed_at": real_session.get("ever_completed_at") or real_session.get("completed_at"),
        "ever_completed_at": real_session.get("ever_completed_at") or real_session.get("completed_at"),
        "trials": copy.deepcopy(trials),
        "answers": [],
        "current_trial": len(trials),
    }

    rt_pool = [a.get("response_time_ms") or 3000 for a in answers.values()]

    for t in trials:
        ra = answers.get(t["trial_index"])
        if ra is None:
            continue
        lbl = t["conditions"][0]["label"]
        L = loss_of(lbl)
        base = float(ra["score"])
        # 疲劳：按实验内位置线性漂移 + 跨实验顺序位置的整体偏移
        pos = t["trial_index"] / max(1, len(trials) - 1)
        drift = fatigue * pos + offset * (0.5 + order_frac)
        v = base + drift
        # 量表压缩：向个人中心(3.0)收拢
        v = 3.0 + (v - 3.0) * compress
        # 噪音：σ 随丢包率升（损伤重的条件更难打稳）
        s = sigma * (1.0 + (L or 0) / 100.0)
        v = v + clamp_noise(rng, 0, s) if s > 0 else v
        # 特殊：第14号听音人「反向」—— 丢包越多反而越高（QC 埋雷，跨轮通用）
        if lid.endswith("L14") and L is not None:
            v = base + (L / 100.0) * 2.5 + rng.gauss(0, 0.3)
        score = snap(v)
        sim["answers"].append({
            "session_id": sim["session_id"],
            "trial_index": t["trial_index"],
            "stimulus_id": t["conditions"][0]["stimulus_id"],
            "score": score,
            "response_time_ms": int(rng.choice(rt_pool) * rng.uniform(0.8, 1.2)),
            "answer_id": str(uuid.uuid4()),
            "submitted_at": real_session.get("completed_at"),
        })
    return sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=["1", "2"], required=True,
                    help="仿真哪一轮实验（1=均匀丢包4实验 / 2=突发密度音乐7实验）")
    ap.add_argument("--prefix", default=None,
                    help="仿真听音人ID前缀（默认 round1 用 sim_L，round2 用 sim_R2_L）")
    ap.add_argument("--apply", action="store_true", help="真正写入（默认 dry-run）")
    args = ap.parse_args()

    EXPS = ROUNDS[args.round]
    prefix = args.prefix or ("sim_L" if args.round == "1" else "sim_R2_L")
    # 重编号 profile id（sim_L01..14 保持第一轮命名，第二轮用 sim_R2_L01..14）
    profiles = [(f"{prefix}{i+1:02d}",) + p[1:] for i, p in enumerate(PROFILES)]

    # 拉丁方顺序：14 人对该轮实验数循环平衡
    n_exp = len(EXPS)
    for i, profile in enumerate(profiles):
        start = i % n_exp
        order = [EXPS[(start + k) % n_exp] for k in range(n_exp)]
        print(f"{profile[0]}: 实验顺序 {[e[:8] for e in order]}")

    plan = []
    for exp in EXPS:
        f = glob.glob(str(SESS_DIR / exp / "sessions" / "*.json"))
        real = [json.load(open(p)) for p in f
                if json.load(open(p)).get("listener_id") == "zhouchenghao"]
        if not real:
            print(f"!! 找不到 {exp[:8]} 的 zhouchenghao 会话，跳过")
            continue
        real = real[0]
        for i, profile in enumerate(profiles):
            start = i % n_exp
            order_frac = (EXPS.index(exp) - start) % n_exp / (n_exp - 1) if n_exp > 1 else 0.5
            sim = simulate_session(real, profile, order_frac)
            plan.append((exp, sim))

    print(f"\n共 {len(plan)} 个仿真会话待写入")
    if not args.apply:
        print("dry-run 结束（--apply 写入）")
        return
    n = 0
    for exp, sim in plan:
        p = SESS_DIR / exp / "sessions" / f"{sim['session_id']}.json"
        p.write_text(json.dumps(sim, ensure_ascii=False, indent=2))
        n += 1
    print(f"已写入 {n} 个会话文件")


if __name__ == "__main__":
    main()
