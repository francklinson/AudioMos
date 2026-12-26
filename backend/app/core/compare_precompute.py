"""
带参考 MOS 音频特征对比 · 后台预计算管理器

激活 mos_ref 实验时，逐个预计算 condition 样本 vs reference 的对比特征，
落盘到 experiments/{exp_id}/compare/{stimulus_id}.json。
评测时 /compare 端点优先读盘（秒回），读不到再现场算（降级保底）。

后台管理要点：
  - 异步：kickoff 立即返回，不阻塞激活接口
  - 串行：模块级 asyncio.Lock 保证同一时刻只跑一个实验（避免多实验抢 GPU）
  - 幂等：每个样本先查盘上是否已有匹配 feature 的结果，有则跳过
  - 容错：单个样本失败记日志继续，不中断整体（partial 状态）
  - 可查：status() 返回进度，供 admin 轮询
  - 可恢复：recover() 在服务启动时扫描中断的任务，标记 partial
"""
import asyncio
from datetime import datetime
from typing import Dict, Optional

from app.core.logging_config import logger


class ComparePrecomputeManager:
    """单例：mos_ref 实验的音频特征预计算后台管理。"""

    def __init__(self):
        # exp_id -> 状态 dict
        self._states: Dict[str, dict] = {}
        # exp_id -> 活跃协程（用于判断是否真在跑）
        self._tasks: Dict[str, asyncio.Task] = {}
        # 全局串行锁：一次只跑一个实验的预计算
        self._run_lock = asyncio.Lock()

    # ── 状态工具 ──────────────────────────────────────────
    def _now_iso(self) -> str:
        return datetime.now().isoformat()

    def _init_state(self, exp_id: str, total: int, feature: str,
                    done_count: int = 0, status: str = "pending") -> dict:
        return {
            "exp_id": exp_id,
            "status": status,
            "total": total,
            "done_count": done_count,
            "feature": feature,
            "started_at": self._now_iso(),
            "finished_at": None if status in ("pending", "running") else self._now_iso(),
            "error": None,
        }

    @staticmethod
    def _condition_stimuli(exp: dict):
        """返回实验中所有非 reference 角色的 stimuli（含 stimulus_id）。"""
        return [s for s in (exp.get("stimuli") or [])
                if s.get("role") != "reference" and s.get("stimulus_id")]

    async def _count_disk_results(self, store, exp_id: str, exp: dict, feature: str) -> int:
        """统计盘上已有且 feature 匹配、可用的对比结果数。"""
        n = 0
        for s in self._condition_stimuli(exp):
            cached = await store.get_compare_result(exp_id, s.get("stimulus_id"))
            if cached and cached.get("feature") == feature and cached.get("available"):
                n += 1
        return n

    def status(self, exp_id: str) -> dict:
        """返回某实验的预计算进度（无记录返回 idle 占位）。"""
        st = self._states.get(exp_id)
        if not st:
            return {"exp_id": exp_id, "status": "idle", "total": 0, "done_count": 0}
        return dict(st)

    # ── 提交 ──────────────────────────────────────────────
    async def kickoff(self, exp_id: str, store) -> dict:
        """启动（或补算）某实验的预计算。立即返回初始状态，不阻塞。

        幂等：若该实验已有活跃协程，直接返回当前状态；
        否则收集所有 condition 样本，跳过盘上已有匹配结果者，入后台串行执行。
        """
        exp = await store.get_experiment(exp_id)
        if not exp:
            return {"exp_id": exp_id, "status": "idle", "total": 0, "done_count": 0}
        if exp.get("type") != "mos_ref":
            return {"exp_id": exp_id, "status": "idle", "total": 0, "done_count": 0}

        cfg = exp.get("config") or {}
        feature = cfg.get("compare_feature", "mfcc")
        if cfg.get("show_compare") is False:
            # 关闭了对比面板，无需预计算
            self._states[exp_id] = {
                "exp_id": exp_id, "status": "disabled", "total": 0, "done_count": 0,
                "feature": feature, "started_at": self._now_iso(),
                "finished_at": self._now_iso(), "error": None,
            }
            return dict(self._states[exp_id])

        # 收集需计算的样本（非 reference 角色）
        from app.core.audio_compare import resolve_reference, _find_stimulus_path
        ref_path = resolve_reference(exp, store, exp_id)
        all_conds = self._condition_stimuli(exp)
        total = len(all_conds)
        if not ref_path:
            self._states[exp_id] = {
                "exp_id": exp_id, "status": "skipped", "total": total, "done_count": 0,
                "feature": feature, "started_at": self._now_iso(),
                "finished_at": self._now_iso(), "error": "无参考音频",
            }
            return dict(self._states[exp_id])

        targets = []
        disk_count = 0
        for s in all_conds:
            sid = s.get("stimulus_id")
            test_path = _find_stimulus_path(exp, store, exp_id, sid)
            if not test_path:
                continue
            # 幂等：盘上已有匹配 feature 的结果则跳过
            cached = await store.get_compare_result(exp_id, sid)
            if cached and cached.get("feature") == feature and cached.get("available"):
                disk_count += 1
                continue
            targets.append((sid, test_path))

        # 全部已算好（或无条件样本）
        if not targets:
            self._states[exp_id] = self._init_state(
                exp_id, total, feature, done_count=disk_count, status="done")
            return dict(self._states[exp_id])

        # 若已有活跃协程，不重复启动
        prev = self._tasks.get(exp_id)
        if prev and not prev.done():
            return dict(self._states.get(exp_id, self._init_state(exp_id, total, feature, disk_count)))

        # done_count 起点 = 盘上已有数；_run 每算完一个递增到 total
        st = self._init_state(exp_id, total, feature, done_count=disk_count)
        self._states[exp_id] = st
        # 创建后台协程（持有 targets 副本与 ref_path）
        self._tasks[exp_id] = asyncio.create_task(
            self._run(exp_id, store, ref_path, feature, targets, disk_count)
        )
        logger.info(f"[precompute] 启动 {exp_id} feature={feature} 待算={len(targets)} 已缓存={disk_count}")
        return dict(st)

    # ── 执行 ──────────────────────────────────────────────
    async def _run(self, exp_id: str, store, ref_path: str,
                   feature: str, targets, initial_done: int = 0):
        """串行执行：逐样本 compute_comparison → 落盘 → 更新进度。

        done_count 从 initial_done（盘上已有数）起累加，最终 = 全部 condition 数。"""
        async with self._run_lock:
            st = self._states[exp_id]
            st["status"] = "running"
            from app.core.audio_compare import compute_comparison

            for sid, test_path in targets:
                try:
                    result = await asyncio.to_thread(
                        compute_comparison, test_path, ref_path, feature
                    )
                    await store.save_compare_result(exp_id, sid, result)
                    st["done_count"] += 1
                    logger.info(
                        f"[precompute] {exp_id} {sid} 完成 "
                        f"({st['done_count']}/{st['total']})"
                    )
                except Exception as e:
                    st["error"] = str(e)[:200]
                    logger.warning(
                        f"[precompute] {exp_id} {sid} 失败: {e}", exc_info=True
                    )
                    # 失败也计入已处理，避免进度卡住（盘上无结果，评测时降级现场算）
                    st["done_count"] += 1

            st["finished_at"] = self._now_iso()
            # 有 error 记录则 partial，否则 done
            st["status"] = "partial" if st["error"] else "done"
            logger.info(
                f"[precompute] {exp_id} 结束 status={st['status']} "
                f"done={st['done_count']}/{st['total']}"
            )

    # ── 启动恢复 ──────────────────────────────────────────
    async def recover(self, store):
        """服务启动时扫描所有 active 的 mos_ref 实验。

        按盘上已有结果数恢复状态：
          - 全部就绪 → 标记 done（done_count/total 满分），不重跑
          - 部分就绪 → 调 kickoff 自动补算缺失项（不占额外 GPU：只算缺的）
          - 无结果   → 同上，kickoff 全量算
        不再无脑标记 partial 0/N——那会让已完成的实验显示成「特征部分就绪 0/N」。"""
        try:
            exps = await store.list_experiments()
        except Exception as e:
            logger.warning(f"[precompute] recover 扫描失败: {e}")
            return
        for exp in exps:
            if exp.get("status") != "active" or exp.get("type") != "mos_ref":
                continue
            exp_id = exp.get("experiment_id")
            if not exp_id:
                continue
            cfg = exp.get("config") or {}
            if cfg.get("show_compare") is False:
                continue
            feature = cfg.get("compare_feature", "mfcc")
            total = len(self._condition_stimuli(exp))
            disk_count = await self._count_disk_results(store, exp_id, exp, feature)
            if total and disk_count >= total:
                # 全部就绪：标记 done，避免误显 partial
                self._states[exp_id] = self._init_state(
                    exp_id, total, feature, done_count=disk_count, status="done")
                logger.info(f"[precompute] recover {exp_id} 已全部就绪 {disk_count}/{total} → done")
            else:
                # 有缺失：补算（kickoff 只算缺的，幂等跳过已有）
                logger.info(f"[precompute] recover {exp_id} 补算缺失 {disk_count}/{total}")
                await self.kickoff(exp_id, store)


# ── 模块级单例 ────────────────────────────────────────────
_manager: Optional[ComparePrecomputeManager] = None


def get_precompute_manager() -> ComparePrecomputeManager:
    global _manager
    if _manager is None:
        _manager = ComparePrecomputeManager()
    return _manager
