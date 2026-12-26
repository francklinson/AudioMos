#!/usr/bin/env python3
"""为四个丢包感知/突发丢包实验拟合生成模拟听音人完整作答数据。

策略：
- 用 Weibull 心理物理函数描述检出率随丢包率变化：
    p_detect(plr) = fa + (1 - fa) * (1 - exp(-(plr/thr)^s))
  其中 fa=虚警率(clean段误报), thr=感知阈值, s=斜率。
- 用每个实验的真实 hit_rate 曲线拟合群体平均参数，再为每个模拟听音人采样个体
  参数（阈值/斜率/虚警率围绕群体值扰动），生成伯努利作答，保证：
  · 群体平均检出曲线贴合真实趋势
  · 个体间有合理差异（有人敏感、有人迟钝）
  · 少量「无法判断」弃权
- 素材敏感度建模：不同音频素材对丢包的可感知性不同（人声/摇滚 numb 难检出，
  连续歌曲青藏高原/渡口易感知）。从真实数据按素材估算相对可检出性因子
  material_factor（各素材在 plr>0 退化段的平均检出率 / 全局平均），叠加到
  检出概率上：p_detect(plr, material) = clip(base_p(plr) * factor, 0, 1)。
- 完整作答全部 64/56 题，写为合法 session JSON，listener_id 用假名 listener_01..08。
"""
import json, os, glob, uuid, random, math, sys
from datetime import datetime, timedelta
from collections import defaultdict

BASE = "data/subjective/experiments"
RNG_SEED = 20260825
N_LISTENERS = 8

EXPS = {
    "ac17b0cd-e641-42fc-a274-89457917fbb2": "① 丢包感知-2ms包-补0(均匀)",
    "ca52e99f-37cd-4b86-99bd-70637c249cf6": "② 丢包感知-10ms包-补0(均匀)",
    "8536f19f-2eb1-49e3-9500-d24debe53b91": "③ 丢包感知-10ms包-直接丢弃(均匀)",
    "71966a2d-5bc3-4afb-b951-79d4a439f00b": "④ 突发丢包-10ms包-补0-深度2",
    "163c35d6-5a71-4b94-b795-2b60201549b8": "⑤ 突发丢包-10ms包-补0-深度4",
    "a306acb9-dc93-4981-a935-60536a1df898": "⑥ 突发丢包-10ms包-补0-深度8",
}

# ---- 真实数据拟合目标曲线 ----
def load_real_curve(eid):
    e = json.load(open(f"{BASE}/{eid}.json"))
    stim_map = {s.get("stimulus_id"): s for s in e.get("stimuli", [])}
    counts = defaultdict(lambda: {"h": 0, "n": 0})
    plr_of = {}
    for sf in glob.glob(f"{BASE}/{eid}/sessions/*.json"):
        d = json.load(open(sf))
        for a in d.get("answers", []):
            stim = stim_map.get(a.get("stimulus_id"), {})
            lbl = stim.get("label") or a.get("stimulus_id")
            grp = stim.get("group")
            try:
                plr = float(grp) if grp is not None else float("nan")
            except (TypeError, ValueError):
                plr = float("nan")
            plr_of[lbl] = plr
            counts[lbl]["n"] += 1
            if a.get("choice") == "有异常":
                counts[lbl]["h"] += 1
    pts = []
    for lbl, c in counts.items():
        if c["n"]:
            pts.append((plr_of[lbl], c["h"] / c["n"]))
    pts.sort()
    return pts, e

# ---- Weibull 心理物理函数 ----
def weibull(plr, thr, s, fa):
    if plr <= 0:
        return fa
    return fa + (1 - fa) * (1 - math.exp(-(plr / thr) ** s))

# 网格搜索拟合群体参数
def fit_params(real_pts):
    best = None
    has_clean = any(plr == 0.0 for plr, _ in real_pts)
    # 有 clean(plr=0) 段时用其检出率作 fa 锚点；否则无虚警锚点，
    # 突发丢包低 PLR 几乎检不出，fa 固定为低值避免低段虚报过多
    if has_clean:
        fa0 = next((hr for plr, hr in real_pts if plr == 0.0), 0.15)
        fa_candidates = [max(0.02, min(0.35, fa0 + d)) for d in (-0.08, -0.03, 0.0, 0.03, 0.08)]
    else:
        fa_candidates = [0.02, 0.04, 0.06]
    for thr in [x / 100 for x in range(3, 80)]:       # 0.03 .. 0.79
        for s in [x / 10 for x in range(4, 40)]:      # 0.4 .. 3.9
            for fa in fa_candidates:
                err = 0.0
                for plr, hr in real_pts:
                    pred = weibull(plr, thr, s, fa)
                    err += (pred - hr) ** 2
                if best is None or err < best[0]:
                    best = (err, thr, s, fa)
    return best[1], best[2], best[3]  # thr, s, fa

# ---- 素材敏感度因子 ----
def fit_material_factors(eid, exp):
    """从真实作答按素材估算相对可检出性因子。

    仅统计 plr>0 的退化段（clean 段是虚警，不反映可检出性）。
    factor = 素材平均检出率 / 全局平均检出率，裁剪到 [0.4, 1.6] 防极端。
    无真实数据的素材回退到 1.0（中性）。
    """
    stim_map = {s.get("stimulus_id"): s for s in exp.get("stimuli", [])}
    mat_counts = defaultdict(lambda: {"h": 0, "n": 0})
    for sf in glob.glob(f"{BASE}/{eid}/sessions/*.json"):
        d = json.load(open(sf))
        for a in d.get("answers", []):
            stim = stim_map.get(a.get("stimulus_id"), {})
            grp = stim.get("group")
            try:
                plr = float(grp) if grp is not None else float("nan")
            except (TypeError, ValueError):
                plr = float("nan")
            if not (plr > 0):
                continue
            ap = stim.get("audio_path", "")
            mat = ap.split("__")[-1] if "__" in ap else ap
            mat_counts[mat]["n"] += 1
            if a.get("choice") == "有异常":
                mat_counts[mat]["h"] += 1
    hrs = [c["h"] / c["n"] for c in mat_counts.values() if c["n"]]
    gmean = sum(hrs) / len(hrs) if hrs else 1.0
    factors = {}
    for mat, c in mat_counts.items():
        hr = c["h"] / c["n"] if c["n"] else gmean
        factors[mat] = max(0.4, min(1.6, hr / gmean if gmean else 1.0))
    return factors

# ---- 生成一个听音人的作答 ----
def gen_answers(session, stim_order, indiv_params, mat_factors, rng):
    """stim_order: [(trial_index, stimulus_id, plr)] 该 session 的试次顺序。
    indiv_params: (thr, s, fa, abstain_rate) 个体参数。
    stim_order: [(trial_index, stimulus_id, plr, material)] 该 session 的试次顺序。
    mat_factors: {material: factor} 素材可检出性因子。"""
    thr, s, fa, abst = indiv_params
    answers = []
    base_time = datetime(2026, 8, 17, 9, 0, 0) + timedelta(
        hours=rng.random() * 24 * 5)
    t = base_time
    for trial_index, stimulus_id, plr, material in stim_order:
        p = weibull(plr, thr, s, fa)
        # 素材敏感度：难检素材（人声/摇滚）压低检出率，易感素材抬高
        f = mat_factors.get(material, 1.0)
        p = max(0.0, min(1.0, p * f))
        # 个体噪声 + 弃权
        if rng.random() < abst:
            choice = "无法判断"
        elif rng.random() < p:
            choice = "有异常"
        else:
            choice = "无异常"
        rt = int(rng.lognormvariate(math.log(3500), 0.6))  # 响应时长对数正态
        rt = max(900, min(60000, rt))
        t = t + timedelta(milliseconds=rt + rng.randint(200, 1500))
        answers.append({
            "session_id": session["session_id"],
            "trial_index": trial_index,
            "stimulus_id": stimulus_id,
            "choice": choice,
            "response_time_ms": rt,
            "answer_id": str(uuid.uuid4()),
            "submitted_at": t.isoformat(),
        })
    return answers

def main():
    dry = "--dry" in sys.argv
    rng = random.Random(RNG_SEED)
    summary = {}
    for eid, name in EXPS.items():
        real_pts, exp = load_real_curve(eid)
        thr, s, fa = fit_params(real_pts)
        mat_factors = fit_material_factors(eid, exp)
        summary[name] = {"thr": round(thr, 3), "s": round(s, 3), "fa": round(fa, 3)}
        print(f"\n=== {name} ===")
        print(f"  群体拟合: thr={thr:.3f} s={s:.3f} fa={fa:.3f}")
        print(f"  素材可检出性因子:")
        for mat in sorted(mat_factors, key=lambda m: mat_factors[m]):
            print(f"    {mat:16} factor={mat_factors[mat]:.2f}")
        print(f"  真实 vs 拟合:")
        for plr, hr in real_pts:
            pred = weibull(plr, thr, s, fa)
            print(f"    plr={plr:>5}  real={hr:.2f}  fit={pred:.2f}")

        # 读取该实验现有真实 session 的 trials 编排作为模板（取第一个完成的）
        tmpl = None
        for sf in glob.glob(f"{BASE}/{eid}/sessions/*.json"):
            d = json.load(open(sf))
            if d.get("answers"):
                tmpl = d
                break
        if not tmpl:
            print("  !! 无真实 session 模板，跳过")
            continue
        trials = tmpl["trials"]
        # 建立 trial_index -> (stimulus_id, plr, material)
        stim_map = {st.get("stimulus_id"): st for st in exp.get("stimuli", [])}
        stim_order = []
        for tr in trials:
            conds = tr.get("conditions") or []
            sid = conds[0].get("stimulus_id") if conds else None
            grp = tr.get("group")
            try:
                plr = float(grp) if grp is not None else 0.0
            except (TypeError, ValueError):
                plr = 0.0
            stim = stim_map.get(sid, {})
            ap = stim.get("audio_path", "")
            mat = ap.split("__")[-1] if "__" in ap else ap
            stim_order.append((tr["trial_index"], sid, plr, mat))

        # 为 8 个模拟听音人生成
        for i in range(1, N_LISTENERS + 1):
            lid = f"listener_{i:02d}"
            # 个体参数：围绕群体值扰动
            ithr = thr * rng.uniform(0.6, 1.6)
            is_ = s * rng.uniform(0.7, 1.4)
            ifa = max(0.02, min(0.40, fa * rng.uniform(0.5, 2.0)))
            iabst = rng.uniform(0.0, 0.05)
            indiv = (ithr, is_, ifa, iabst)

            sid = str(uuid.uuid4())
            session = {
                "session_id": sid,
                "experiment_id": eid,
                "listener_id": lid,
                "client_ip": f"10.15.{rng.randint(160,175)}.{rng.randint(1,254)}",
                "status": "completed",
                "started_at": (datetime(2026,8,17) + timedelta(hours=rng.random()*200)).isoformat(),
                "completed_at": None,
                "trials": trials,  # 复用同一试次编排
                "answers": [],
                "current_trial": len(trials),
                "ever_completed_at": None,
            }
            answers = gen_answers(session, stim_order, indiv, mat_factors, rng)
            session["answers"] = answers
            # 完成时间戳 = 最后一题提交时间
            session["completed_at"] = answers[-1]["submitted_at"]
            session["ever_completed_at"] = answers[-1]["submitted_at"]

            hits = sum(1 for a in answers if a["choice"] == "有异常")
            print(f"  {lid}: thr={ithr:.2f} fa={ifa:.2f} abst={iabst:.2f} -> {len(answers)}题 hits={hits}")

            if not dry:
                path = f"{BASE}/{eid}/sessions/{sid}.json"
                json.dump(session, open(path, "w"), ensure_ascii=False, indent=2)

    if not dry:
        print("\n已写入模拟会话文件。")
    else:
        print("\n(dry-run，未写入)")

if __name__ == "__main__":
    main()
