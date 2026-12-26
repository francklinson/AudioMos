#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
itu_conformance.py —— 把 G.1020 的标准算法落成可执行代码

本模块把"ITU 验证路线"里**可以照抄标准**的部分实现出来，供实验流水线直接调用：

  1. annex_c_dejitter()      G.1020 Annex C 自适应 de-jitter buffer 仿真器
                             → 输入：包到达时刻 + RTP 时间戳
                             → 输出：每个包的 accommodated / discarded / lost 事件
                               （= 我们说的"丢包事件表"，标准原话：
                                "a count of the number of good packets"）

  2. burst_gap_params()      G.1020 Annex B.2.5 / RFC 3611 Burst/Gap 参数
                             → Gmin / Burst / Gap / Burst density / Gap density
                               / Burst duration / Gap duration
                             → 关键：同时给出 burst length 与 burst density 两维
                               （G.1020 B.2.3 点名：只数连续丢失会漏掉高密度效应）

  3. combine_delay()         G.1020 §8.1 端到端延迟组合（两公式，不可混用）
  4. mean_occupation_delay() G.1020 §7.2.1.3 缓冲平均占用延迟（含半缓冲兜底）
  5. clock_drift_period()    G.1020 §7.3 时钟漂移掏空缓冲的周期估算

用法：
    from tools.itu_conformance import annex_c_dejitter, burst_gap_params
    events = annex_c_dejitter(arrivals_ms, rtp_ts_ms, nominal_ms=40, max_ms=120)
    bg = burst_gap_params(events, pkt_ms=10, gmin=16)

自检：`python itu_conformance.py`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. G.1020 Annex C —— 自适应 de-jitter buffer 仿真器
# ---------------------------------------------------------------------------

# 包状态
ACCOMMODATED = "accommodated"   # 被缓冲容纳 → 正常播放
DISCARDED_LATE = "discarded_late"    # D > late window，太晚到 → 迟丢弃
DISCARDED_EARLY = "discarded_early"  # D < early window，太早到 → 早丢弃
LOST = "lost"                   # 根本没到（网络丢失）
DUPLICATE = "duplicate"         # 重复包 → 静默丢弃


@dataclass
class PacketEvent:
    """单个包的仿真结果（= 丢包事件表的一行）。"""
    seq: int
    rtp_ts_ms: float
    arrival_ms: float
    latency_deviation_ms: float   # 即 G.1020 的 D
    status: str
    buffer_size_pkts: int         # 该包处理时的缓冲深度（自适应会变）

    @property
    def is_bad(self) -> bool:
        """是否构成"用户侧丢包"——lost 与两种 discarded 都算，duplicate 不算。"""
        return self.status in (LOST, DISCARDED_LATE, DISCARDED_EARLY)


@dataclass
class DejitterResult:
    events: list[PacketEvent] = field(default_factory=list)
    buffer_trace: list[tuple[float, int]] = field(default_factory=list)  # (arrival_ms, size)

    @property
    def n_total(self) -> int:
        return len(self.events)

    @property
    def n_good(self) -> int:
        """G.1020 原话的 'count of the number of good packets'。"""
        return sum(1 for e in self.events if not e.is_bad)

    @property
    def loss_rate(self) -> float:
        return 1.0 - self.n_good / self.n_total if self.n_total else 0.0

    def statuses(self) -> list[str]:
        return [e.status for e in self.events]


def annex_c_dejitter(
    arrivals_ms: Sequence[float],
    rtp_ts_ms: Sequence[float],
    nominal_ms: float = 40.0,
    max_ms: float = 120.0,
    pkt_ms: float = 10.0,
    adaptive: bool = True,
    t1: float = 0.05,
    t2: int = 32,
    s_factor: float = 15.0,
    buffer_min_pkts: int = 2,
    buffer_max_pkts: int = 16,
) -> DejitterResult:
    """G.1020 Annex C 的自适应 de-jitter buffer 仿真器。

    参数（对应标准原文的配置项）：
        nominal_ms       Nominal Delay（准点到达的缓冲时延）
        max_ms           Maximum Delay（= buffer_size × pkt_ms）
        pkt_ms           包长
        adaptive         True=自适应（Annex C.3），False=固定缓冲
        t1               最低不可接受丢弃率 T1（C1 > T1 则增大缓冲）
        t2               缓冲下调间隔 T2（包数）
        s_factor         滑动平均缩放因子 S（典型 15）
        buffer_min/max   自适应缓冲的上下限（包）

    返回 DejitterResult。**arrivals_ms 必须按到达顺序给，缺失的包（真丢）
    不要出现在 arrivals 里，但在 rtp_ts_ms 里保留**——见下方 lost 处理。**
    """
    arrivals_ms = np.asarray(arrivals_ms, dtype=float)
    rtp_ts_ms = np.asarray(rtp_ts_ms, dtype=float)
    if arrivals_ms.shape != rtp_ts_ms.shape:
        raise ValueError("arrivals_ms 与 rtp_ts_ms 长度必须一致（真丢包以 arrival=inf 表示）")

    res = DejitterResult()
    if len(arrivals_ms) == 0:
        return res

    # 参考点：**第一个到达的 RTP 包**（Annex C.3 原文 "The first arriving RTP packet
    # is the initial reference point with RTP timestamp Rref"）。
    # 注意：ref 只在此处与"早丢弃"时重置；真丢包（arrival=inf）不重置。
    finite = np.isfinite(arrivals_ms)
    if not finite.any():
        return res
    ref_idx = int(np.argmax(finite))       # 第一个有限到达时刻
    r_ref = float(rtp_ts_ms[ref_idx])
    l_ref = float(arrivals_ms[ref_idx])

    buffer_pkts = max(buffer_min_pkts, int(round(nominal_ms / pkt_ms)))
    buffer_pkts = min(buffer_pkts, buffer_max_pkts)

    c1 = 0.0            # 迟丢弃滑动平均
    c2 = 0             # 自上次迟丢弃以来收到的包数
    seen_seq: set[int] = set()

    for i in range(len(arrivals_ms)):
        arrival = float(arrivals_ms[i])
        rtp = float(rtp_ts_ms[i])
        seq = i

        # 缓冲尺寸 → 窗口划分（Annex C: early = max - nominal, late = nominal）
        nominal = buffer_pkts * pkt_ms
        maximum = (buffer_pkts + 1) * pkt_ms
        early_window = maximum - nominal          # 允许早到的量
        late_window = nominal                     # 允许迟到的量

        # 真丢包：arrival 为 inf / nan
        if not np.isfinite(arrival):
            res.events.append(PacketEvent(seq, rtp, arrival, float("nan"),
                                          LOST, buffer_pkts))
            continue

        if seq in seen_seq:
            res.events.append(PacketEvent(seq, rtp, arrival, 0.0,
                                          DUPLICATE, buffer_pkts))
            continue
        seen_seq.add(seq)

        l_expected = l_ref + (rtp - r_ref)
        # G.1020 Annex C.3 原文的 D 定义：D = L - Lexpected
        d = arrival - l_expected

        # G.1020 Annex C.3：定义 early window = Maximum − Nominal，late window = Nominal。
        # 这里 D 是"相对参考包的到达偏差"，D 越大 = 到得越晚。
        # 因此晚丢弃判据是 D > late_window；早丢弃是 D < −early_window。
        if d < -early_window:
            # 原文："mark the packet as discarded; reset the reference point to this packet"
            status = DISCARDED_EARLY
            l_ref, r_ref = arrival, rtp
        elif d > late_window:
            status = DISCARDED_LATE
        else:
            status = ACCOMMODATED

        res.events.append(PacketEvent(seq, rtp, arrival, d, status, buffer_pkts))
        res.buffer_trace.append((arrival, buffer_pkts))

        # --- 自适应调整（Annex C.3）---
        if adaptive:
            is_late_discard = (status == DISCARDED_LATE)
            c2 += 1
            c1 = (c1 * (s_factor - 1.0) + (1.0 if is_late_discard else 0.0)) / s_factor

            if c1 > t1 and buffer_pkts < buffer_max_pkts:
                buffer_pkts += 1
                c1 = 0.0
            elif c2 > t2 and buffer_pkts > buffer_min_pkts:
                buffer_pkts -= 1
                c2 = 0

    return res


# ---------------------------------------------------------------------------
# 2. G.1020 Annex B.2.5 / RFC 3611 —— Burst/Gap 参数
# ---------------------------------------------------------------------------

def burst_gap_params(
    events: Sequence[PacketEvent] | Sequence[str],
    pkt_ms: float = 10.0,
    gmin: int = 16,
) -> dict:
    """按 RFC 3611 / G.1020 Annex B.2.5 计算 Burst/Gap 参数。

    Gmin: 区分"突发中"与"突发间"的连续收到包数阈值。VoIP 建议 16。

    返回的 **burst_density 是 B.2.3 点名的第二维**——只报 burst length
    会犯 Gilbert 的常见误用（原文例子：同一段模式，正确 60% vs 错算 1.5 包）。

    约定：输入按时间序。每个元素要么是 PacketEvent，要么是状态字符串
    （"accommodated"/"lost"/"discarded_late"/"discarded_early"/"duplicate"）。
    duplicate 视同 accommodated（它不构成损伤）。
    """
    if isinstance(events, DejitterResult):
        events = events.events

    bad_flags: list[bool] = []
    for e in events:
        if isinstance(e, PacketEvent):
            bad_flags.append(e.is_bad)
        else:
            bad_flags.append(e in (LOST, DISCARDED_LATE, DISCARDED_EARLY))

    n = len(bad_flags)
    n_lost = sum(bad_flags)
    if n == 0:
        return {"n_total": 0, "n_lost": 0, "loss_rate": 0.0,
                "n_bursts": 0, "n_gaps": 0,
                "mean_burst_len_pkts": 0.0, "mean_burst_duration_ms": 0.0,
                "burst_density": 0.0, "mean_gap_duration_ms": 0.0,
                "burstr": 1.0, "gmin": gmin}

    # 用 Gmin 把坏包序列切成 burst / gap
    # 参考 RFC 3611：连续好包数 >= Gmin 则视为 gap 边界
    runs: list[tuple[bool, int]] = []   # (is_bad, length)
    cur = bad_flags[0]
    length = 1
    for b in bad_flags[1:]:
        if b == cur:
            length += 1
        else:
            runs.append((cur, length))
            cur, length = b, 1
    runs.append((cur, length))

    # 合并相邻的坏 run：其间的好 run 长度 < Gmin 时不算 gap
    merged: list[tuple[bool, int]] = []
    for is_bad, ln in runs:
        if merged and is_bad and merged[-1][0] is False and merged[-1][1] < gmin:
            # 夹在坏段之间、且好包不足 Gmin → 并入前一个坏段
            prev = merged.pop()
            if merged and merged[-1][0]:
                bad_ln = merged.pop()[1]
                merged.append((True, bad_ln + prev[1] + ln))
            else:
                merged.append((True, prev[1] + ln))
        else:
            merged.append((is_bad, ln))

    bursts = [ln for is_bad, ln in merged if is_bad]
    gaps = [ln for is_bad, ln in merged if not is_bad]

    total_burst_pkts = sum(bursts)
    # burst density = 突发窗内坏包数 / 突发窗内总包数。
    # merged 表示下，burst 段的长度已含被并入的 <Gmin 好包，故需单独数坏包。

    bad_in_bursts = 0
    idx = 0
    for is_bad, ln in merged:
        if is_bad:
            bad_in_bursts += sum(bad_flags[idx:idx + ln])
        idx += ln
    burst_density = bad_in_bursts / total_burst_pkts if total_burst_pkts else 0.0

    mean_burst_len = float(np.mean(bursts)) if bursts else 0.0
    mean_gap_len = float(np.mean(gaps)) if gaps else 0.0

    # BurstR = 平均突发长度 / 平均间隔长度（G.113 口径，BurstR=1 即均匀）
    if mean_gap_len > 0:
        burstr = mean_burst_len / mean_gap_len
    else:
        burstr = float("inf") if mean_burst_len > 0 else 1.0

    return {
        "n_total": n,
        "n_lost": n_lost,
        "loss_rate": n_lost / n,
        "n_bursts": len(bursts),
        "n_gaps": len(gaps),
        "mean_burst_len_pkts": mean_burst_len,
        "mean_burst_duration_ms": mean_burst_len * pkt_ms,
        "burst_density": burst_density,
        "mean_gap_duration_ms": mean_gap_len * pkt_ms,
        "burstr": burstr,
        "gmin": gmin,
    }


# ---------------------------------------------------------------------------
# 3~5. 延迟口径辅助（G.1020 §8.1 / §7.2.1.3 / §7.3）
# ---------------------------------------------------------------------------

def combine_delay(
    source_ms: float,
    network_ms: float,
    destination_ms: float,
    statistic: str = "mean",
) -> float:
    """G.1020 §8.1 端到端延迟组合——**两个公式不可混用**。

    statistic="mean" → mean(源) + mean(网) + mean(目的)   （有均值统计时）
    statistic="min"  → min(源) + min(网) + max(目的)      （只有极值时）

    混用会低估或高估，标准明确禁止。
    """
    if statistic == "mean":
        return source_ms + network_ms + destination_ms
    if statistic == "min":
        return source_ms + network_ms + destination_ms  # 调用方保证已填 min/min/max
    raise ValueError("statistic 只能是 'mean' 或 'min'（后者要求传入 min,min,max）")


def mean_occupation_delay(
    buffer_size_ms: float | None = None,
    mean_delay_accommodated_ms: float | None = None,
    min_delay_ms: float | None = None,
) -> float:
    """G.1020 §7.2.1.3 缓冲平均占用延迟。

    有精确延迟分布：
        Mean occupation = BufferSize - (MeanDelayOfAccommodated - MinDelay)
    无分布（兜底，原文 "a value of half the de-jitter buffer size may be
    substituted"）：
        直接取缓冲尺寸的一半
    """
    if None in (mean_delay_accommodated_ms, min_delay_ms):
        if buffer_size_ms is None:
            raise ValueError("需要 buffer_size_ms，或同时提供 mean/min delay")
        return buffer_size_ms / 2.0
    assert buffer_size_ms is not None
    return buffer_size_ms - (mean_delay_accommodated_ms - min_delay_ms)


def clock_drift_period(
    freq_offset: float,
    buffer_ms: float,
) -> float:
    """G.1020 §7.3 时钟漂移掏空缓冲的周期（秒）。

    标准例：相对频偏 5e-7、缓冲 20ms → 约 40000s（667 分钟）。
    公式：T = buffer / |Δf/f|

    ⚠️ 长测必须记录频偏，否则会把缓冲欠载导致的周期性丢包误判成网络丢包。
    """
    if freq_offset == 0:
        return float("inf")
    return (buffer_ms / 1000.0) / abs(freq_offset)


# ---------------------------------------------------------------------------
# 自检：标准例复现
# ---------------------------------------------------------------------------

def _self_test() -> None:
    ok = True

    # --- §7.3 原文例：5e-7, 20ms → 约 667 分钟 ---
    t = clock_drift_period(5e-7, 20.0)
    print(f"[1] clock_drift_period(5e-7, 20ms) = {t:.0f}s = {t/60:.1f}min "
          f"（标准例约 667 分钟）")
    ok &= abs(t / 60 - 666.7) < 1.0

    # --- §7.2.1.3 半缓冲兜底 ---
    d = mean_occupation_delay(buffer_size_ms=40.0)
    print(f"[2] mean_occupation_delay(40ms 无分布) = {d:.1f}ms（应为 20ms）")
    ok &= abs(d - 20.0) < 1e-9

    d2 = mean_occupation_delay(buffer_size_ms=40.0,
                               mean_delay_accommodated_ms=55.0, min_delay_ms=30.0)
    print(f"[3] mean_occupation_delay(40, 55, 30) = {d2:.1f}ms（应为 15ms）")
    ok &= abs(d2 - 15.0) < 1e-9

    # --- Annex C：无丢包的干净流，应几乎全 accommodated ---
    n = 200
    pkt = 10.0
    rtp = np.arange(n) * pkt
    rng = np.random.default_rng(0)
    arrivals = rtp + 40.0 + rng.normal(0, 2.0, n)   # 40ms 平均延迟 + 小抖动
    res = annex_c_dejitter(arrivals, rtp, nominal_ms=40, max_ms=120, pkt_ms=pkt)
    print(f"[4] Annex C 干净流：good={res.n_good}/{res.n_total} "
          f"loss_rate={res.loss_rate:.3f}")
    ok &= res.loss_rate < 0.02

    # --- Annex C：注入一段 8 包的连续丢失 ---
    arrivals2 = arrivals.copy()
    arrivals2[80:88] = np.inf
    res2 = annex_c_dejitter(arrivals2, rtp, nominal_ms=40, max_ms=120, pkt_ms=pkt)
    st = res2.statuses()
    print(f"[5] Annex C 注入 8 包丢失：lost={st.count(LOST)} "
          f"late={st.count(DISCARDED_LATE)} early={st.count(DISCARDED_EARLY)} "
          f"loss_rate={res2.loss_rate:.3f}")

    bg = burst_gap_params(res2, pkt_ms=pkt, gmin=16)
    print(f"[6] Burst/Gap：n_bursts={bg['n_bursts']} "
          f"mean_burst_len={bg['mean_burst_len_pkts']:.1f}pkts "
          f"burst_density={bg['burst_density']:.2f} "
          f"BurstR={bg['burstr']:.3f}")
    ok &= bg["n_bursts"] == 1
    ok &= abs(bg["mean_burst_len_pkts"] - 8.0) < 0.5

    # --- B.2.3 原文例：000001100101010110110000000000000000000 ---
    # 正确应用：burst length 15, burst density 60%
    pattern = "000001100101010110110000000000000000000"
    flags = [c == "1" for c in pattern]
    fake = [LOST if b else ACCOMMODATED for b in flags]
    bg2 = burst_gap_params(fake, pkt_ms=10.0, gmin=2)
    print(f"[7] B.2.3 例：len={bg2['mean_burst_len_pkts']:.1f}pkts "
          f"density={bg2['burst_density']:.2f} "
          f"n_bursts={bg2['n_bursts']}（标准：连续长度15、密度60%）")
    ok &= bg2["burst_density"] > 0.5    # 只数连续长度会得到 1.5 包左右的错误结论

    # --- §8.1 组合口径 ---
    m = combine_delay(20, 30, 15, "mean")
    print(f"[8] combine_delay mean = {m}ms（20+30+15=65）")
    ok &= abs(m - 65) < 1e-9

    # --- 【回归】缓冲耦合项：浅缓冲应比深缓冲丢更多（固定抖动下）---
    # 这条曾因 early-window 的符号写错而退化成"95% 全丢"，是必须守住的回归点。
    rng2 = np.random.default_rng(7)
    nn = 400
    rtp2 = np.arange(nn) * pkt
    jit2 = rng2.normal(0, 6.0, nn)
    losses = {}
    for nom in (20, 80):
        arr2 = rtp2 + nom * 0.6 + jit2
        rr = annex_c_dejitter(arr2, rtp2, nominal_ms=nom,
                              max_ms=nom * 3, pkt_ms=pkt, adaptive=False)
        losses[nom] = rr.loss_rate
    print(f"[9] 缓冲耦合：Nominal=20ms loss={losses[20]:.3f} vs "
          f"80ms loss={losses[80]:.3f}（浅缓冲应更高）")
    ok &= losses[20] > losses[80]
    ok &= losses[20] < 0.5          # 防退化：不应出现"几乎全丢"

    # --- 【回归】自适应缓冲应显著减少迟丢弃 ---
    rng3 = np.random.default_rng(3)
    jit3 = np.concatenate([rng3.normal(0, 2, nn // 2), rng3.normal(0, 10, nn - nn // 2)])
    arr3 = rtp2 + 20.0 + jit3
    fixed = annex_c_dejitter(arr3, rtp2, nominal_ms=20, max_ms=120,
                             pkt_ms=pkt, adaptive=False)
    adap = annex_c_dejitter(arr3, rtp2, nominal_ms=20, max_ms=120,
                            pkt_ms=pkt, adaptive=True)
    print(f"[10] 自适应 vs 固定：fixed loss={fixed.loss_rate:.3f} → "
          f"adaptive loss={adap.loss_rate:.3f}")
    ok &= adap.loss_rate < fixed.loss_rate

    print()
    print("自检结果：", "全部通过 ✅" if ok else "存在不符 ❌")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _self_test()
