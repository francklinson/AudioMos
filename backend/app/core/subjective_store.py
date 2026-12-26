"""
主观评测数据持久化层

职责：
- 管理主观评测实验（Experiment）、听音会话（Session）及作答（Answer）的存取
- 按"试次（trial）"模型编排刺激：服务端根据实验类型与 group 字段生成稳定的
  试次序列，随机化一次后写入会话，刷新不变、断点可续
- 提供结果汇总统计（均值/标准差/置信区间/听音人尺度/ABX 正确率/隐藏参考校验）

存储布局（每实体一 JSON 文件，沿用 task_store 模式）：
    {subjective_dir}/
    ├── experiments/
    │   ├── {experiment_id}.json          # 实验配置+元数据
    │   └── {experiment_id}/
    │       ├── stimuli/                  # 刺激音频文件
    │       └── sessions/
    │           └── {session_id}.json     # 单次听音会话：trials + answers

线程安全：所有写操作经 asyncio.Lock 串行化；文件 IO 走 asyncio.to_thread。
"""
import asyncio
import json
import logging
import math
import os
import random
import statistics
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger("audiomos")


def _now_iso() -> str:
    return datetime.now().isoformat()


def _new_id() -> str:
    return str(uuid.uuid4())


def _has_ever_completed(session: dict) -> bool:
    """该会话是否曾完成过至少一次。

    优先看 ever_completed_at（回改 reopen 后仍保留）；旧会话无此字段时回退到
    status==completed 或 completed_at 非空，保证向后兼容。"""
    if session.get("ever_completed_at"):
        return True
    return session.get("status") == "completed" or bool(session.get("completed_at"))


# ══════════════════════════════════════════════════════════
#  试次编排：把实验的扁平 stimuli 列表按类型/group 组织成试次
# ══════════════════════════════════════════════════════════
def _stim_order_key(s: dict):
    """稳定的刺激排序键：按 group 再按原始顺序。"""
    return (s.get("group") or "", s.get("_order", 0))


def _regular_pairs(n: int, r: int) -> List[tuple]:
    """平衡正则循环设计：从 n 个样本中选配对，使每个样本恰好被比较 reps 次。

    配对比较的全量组合 C(n,2) 随 n 平方增长，听音人疲劳会污染打分。正则循环
    设计在保证「每个样本被比较次数相等」的前提下缩减配对数：取若干循环步长
    d，生成配对 (i, (i+d) mod n)，每个步长贡献每样本 2 次比较。

    - r >= n-1 时退化为全量 C(n,2)（样本少时全量更优，信息无损）
    - 否则取 reps = r 向下取偶（每个步长贡献 2 次），从步长 1..⌊(n-1)/2⌋ 中
      取前 reps/2 个；n 为偶数时最大步长 (n/2) 仅贡献 1 次/样本，单独处理以
      精确凑足 reps（reps 为奇数时启用）
    - 保证每个样本出现次数完全相等（均衡），统计上每个样本的估计精度一致

    返回 [(a_index, b_index), ...]，调用方负责映射到实际刺激。
    """
    if n < 2:
        return []
    if r >= n - 1:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    reps = max(2, r)
    # 偶数部分：每个步长 d ∈ [1, ⌊(n-1)/2⌋] 贡献每样本 2 次
    max_d = (n - 1) // 2
    even_steps = reps // 2
    pairs: List[tuple] = []
    for d in range(1, min(even_steps, max_d) + 1):
        for i in range(n):
            pairs.append((i, (i + d) % n))
    # 奇数余 1 次：仅 n 为偶数且存在半步长 d=n/2 时可用（贡献每样本 1 次）
    if reps % 2 == 1 and n % 2 == 0 and max_d + 1 == n // 2:
        d = n // 2
        for i in range(d):
            pairs.append((i, i + d))
    # 去自环（理论不会出现，防御）
    pairs = [(a, b) for a, b in pairs if a != b]
    return pairs


def _choice_winner(choice: str, a_label: str, b_label: str) -> Optional[str]:
    """从听音人的 choice 文本解析出胜者标签（偏好/AB 模式）。

    choice 文本形如「更喜欢 A」「更喜欢 B」「选 A」「选 B」「A」「B」等。
    返回 a_label 或 b_label；无法解析时返回 None。"""
    if not choice:
        return None
    norm = choice.replace(" ", "")
    # 「更喜欢 A/B」「选 A/B」
    if norm.endswith("A"):
        return a_label
    if norm.endswith("B"):
        return b_label
    # 纯 A/B
    if norm == "A":
        return a_label
    if norm == "B":
        return b_label
    return None


def _spearman(xs: List[float], ys: List[float]) -> Optional[float]:
    """Spearman 等级相关系数（输入已是排名序数，直接算 Pearson）。

    用于判断某听音人的条件排名与群体排名是否一致。长度<2 返回 None。
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx <= 0 or dy <= 0:
        return None
    return num / (dx * dy)


def build_trials(exp: dict, rng: random.Random) -> List[dict]:
    """
    根据实验类型与 stimuli 的 group 字段编排试次列表。

    返回的每个 trial:
        {
          "trial_index": int,           # 0-based
          "type": str,                  # 与实验 type 一致
          "group": str|null,
          "reference": stimulus_view|null,   # MUSHRA/ABX 用
          "conditions": [stimulus_view],     # 待评刺激
          "x_assignment": "A"|"B"|null,      # ABX: X 等同于 A 还是 B
          "correct_choice": "A"|"B"|null,    # ABX: 正确答案
        }
    stimulus_view = {stimulus_id, label, role, group, audio_path}（不含音频URL，
    URL 在 API 层按 token 拼接）。

    编排规则：
    - MOS：每个非参考刺激单独一屏（参考若存在不单独成屏）
    - MUSHRA：若 config.per_screen>=1，条件按顺序每 N 个切一屏，每屏复用同一全局
      参考；否则按 group 分组，每组一屏，无 group 时所有非参考归为一组，
      取第一个 role==reference 作全局参考
    - ABX：组内全两两组合，A/B 为两个 condition；仅辨别模式(abx)随机生成 X
      并记录正解，偏好选择(preference)无标准答案（ab 模式已弃用，归入 preference）
    """
    exp_type = exp.get("type", "mos")
    stimuli = list(exp.get("stimuli") or [])
    # 保留原始顺序便于稳定排序
    for i, s in enumerate(stimuli):
        s.setdefault("_order", i)

    cfg = exp.get("config") or {}
    randomize = cfg.get("randomize", True)

    def view(s: dict) -> dict:
        return {
            "stimulus_id": s.get("stimulus_id"),
            "label": s.get("label"),
            "role": s.get("role", "condition"),
            "group": s.get("group"),
            "audio_path": s.get("audio_path") or s.get("filename") or "",
        }

    trials: List[dict] = []

    if exp_type == "mos":
        # 非参考刺激逐个成屏
        items = [s for s in stimuli if s.get("role") != "reference"]
        if randomize:
            rng.shuffle(items)
        for i, s in enumerate(items):
            trials.append({
                "trial_index": i,
                "type": exp_type,
                "group": s.get("group"),
                "reference": None,
                "conditions": [view(s)],
                "x_assignment": None,
                "correct_choice": None,
            })

    elif exp_type == "mos_ref":
        # 带参考 MOS：每个非参考刺激逐个成屏，每屏附带同一个全局参考
        # （参考可听，用于对照打分；对比面板另由 audio_compare 提供）
        ref = next((s for s in stimuli if s.get("role") == "reference"), None)
        items = [s for s in stimuli if s.get("role") != "reference"]
        if randomize:
            rng.shuffle(items)
        for i, s in enumerate(items):
            trials.append({
                "trial_index": i,
                "type": exp_type,
                "group": s.get("group"),
                "reference": view(ref) if ref else None,
                "conditions": [view(s)],
                "x_assignment": None,
                "correct_choice": None,
            })

    elif exp_type == "detection":
        # 异常检测：每个非参考刺激单独一屏，听音人二元判断「有异常/无异常」。
        # 编排逻辑与 mos 一致（单音频、无参考），区别在结果汇总（检出率/d'）。
        # group 字段约定存丢包率数值（如 "0.5"），供汇总按丢包率排序画心理测量曲线。
        items = [s for s in stimuli if s.get("role") != "reference"]
        if randomize:
            rng.shuffle(items)
        for i, s in enumerate(items):
            trials.append({
                "trial_index": i,
                "type": exp_type,
                "group": s.get("group"),
                "reference": None,
                "conditions": [view(s)],
                "x_assignment": None,
                "correct_choice": None,
            })

    elif exp_type == "mushra":
        per_screen = int(cfg.get("per_screen") or 0)
        ref = next((s for s in stimuli if s.get("role") == "reference"), None)
        conds = [s for s in stimuli if s.get("role") != "reference"]
        idx = 0
        if per_screen >= 1:
            # 每屏固定 N 个条件自动分屏，每屏复用同一全局参考
            if randomize:
                rng.shuffle(conds)
            for i in range(0, len(conds), per_screen):
                chunk = conds[i:i + per_screen]
                if not chunk:
                    continue
                trials.append({
                    "trial_index": idx,
                    "type": exp_type,
                    "group": f"auto-{i // per_screen}",
                    "reference": view(ref) if ref else None,
                    "conditions": [view(c) for c in chunk],
                    "x_assignment": None,
                    "correct_choice": None,
                })
                idx += 1
        else:
            # 兼容旧逻辑：按 group 分组；无 group 视为同一组
            groups: Dict[str, List[dict]] = {}
            for s in conds:
                g = s.get("group") or ""
                groups.setdefault(g, []).append(s)
            group_keys = list(groups.keys())
            if randomize:
                rng.shuffle(group_keys)
            for g in group_keys:
                members = groups[g]
                if not members:
                    continue
                if randomize:
                    rng.shuffle(members)
                trials.append({
                    "trial_index": idx,
                    "type": exp_type,
                    "group": g or None,
                    "reference": view(ref) if ref else None,
                    "conditions": [view(c) for c in members],
                    "x_assignment": None,
                    "correct_choice": None,
                })
                idx += 1

    elif exp_type == "abx":
        # 配对策略：
        # - 同一 group 内：全量两两组合（用户显式分组即意图做完整对比，不缩减）
        # - 无 group 的音频池：按 config.pairing 决定
        #     · "full"    —— 全量两两组合 C(n,2)，遍历所有对（样本少时信息无损）
        #     · "regular" —— 平衡正则循环设计，每个样本恰好被比较 pair_reps 次，
        #                    试次 = n·reps/2，均衡且显著缩减（样本多时避免疲劳）
        mode = cfg.get("mode", "preference")
        pairing = cfg.get("pairing", "regular")
        pair_reps = int(cfg.get("pair_reps", 6) or 6)
        groups: Dict[str, List[dict]] = {}
        ungrouped: List[dict] = []
        for s in stimuli:
            g = s.get("group")
            if g:
                groups.setdefault(g, []).append(s)
            else:
                ungrouped.append(s)
        pairs: List[tuple] = []
        # 显式配对列表（前端「新建指定配对」逐对选择 A/B 产生）：
        # 每项 [stimulus_id_a, stimulus_id_b]，允许同一音频出现在多个配对中
        # （如 A-B、A-C，实现「某音频与多音频对比」）。此处直接按列表生成配对，
        # 这些音频不进未分组池，避免重复计入。
        explicit_pairs = cfg.get("explicit_pairs") or []
        used_in_explicit: set = set()
        stim_by_id = {s.get("stimulus_id"): s for s in stimuli}
        for ep in explicit_pairs:
            if not (isinstance(ep, (list, tuple)) and len(ep) == 2):
                continue
            sa, sb = stim_by_id.get(ep[0]), stim_by_id.get(ep[1])
            if not sa or not sb or sa is sb:
                continue
            pairs.append((None, sa, sb))
            used_in_explicit.add(ep[0])
            used_in_explicit.add(ep[1])
        # 已被显式配对占用的音频移出分组/未分组池，避免重复生成对比
        if used_in_explicit:
            groups = {g: [s for s in m if s.get("stimulus_id") not in used_in_explicit]
                      for g, m in groups.items()}
            ungrouped = [s for s in ungrouped if s.get("stimulus_id") not in used_in_explicit]
        # 显式分组：组内全量两两组合。单成员组无法配对，回落到未分组池
        # 由配对策略处理，避免该音频被彻底漏掉（前端也会校验拦截）。
        for g, members in list(groups.items()):
            conds = [s for s in members if s.get("role") != "reference"]
            if len(conds) < 2:
                ungrouped.extend(conds)
                continue
            for j in range(len(conds)):
                for k in range(j + 1, len(conds)):
                    pairs.append((g, conds[j], conds[k]))
        # 无分组池：full 全量 / regular 平衡正则缩减
        if pairing == "regular" and len(ungrouped) > 1 and pair_reps < len(ungrouped) - 1:
            idx_pairs = _regular_pairs(len(ungrouped), pair_reps)
            for ai, bi in idx_pairs:
                pairs.append((None, ungrouped[ai], ungrouped[bi]))
        else:
            # full 或样本数不足以缩减时，全量两两组合
            for j in range(len(ungrouped)):
                for k in range(j + 1, len(ungrouped)):
                    pairs.append((None, ungrouped[j], ungrouped[k]))
        if randomize:
            rng.shuffle(pairs)
        for i, (g, a, b) in enumerate(pairs):
            # 随机化每对内 A/B 呈现位置（避免位置偏好污染）
            if randomize and rng.random() < 0.5:
                a, b = b, a
            # 仅辨别模式（abx）存在正解：X 随机等同 A 或 B，记录正解；
            # 偏好选择（preference）无标准答案，不设正解。（ab 模式已弃用，
            # 统一归入 preference；此处 else 兼容历史 ab 数据）
            if mode == "abx":
                x_is_a = rng.random() < 0.5
                x_assignment = "A" if x_is_a else "B"
                correct_choice = "A" if x_is_a else "B"
            else:
                x_assignment = None
                correct_choice = None
            trials.append({
                "trial_index": i,
                "type": exp_type,
                "group": g,
                "reference": None,
                "conditions": [view(a), view(b)],
                "x_assignment": x_assignment,
                "correct_choice": correct_choice,
            })

    return trials


class SubjectiveStore:
    """主观评测持久化仓库（单例）"""

    def __init__(self, base_dir: str):
        self._base = Path(base_dir)
        self._exp_dir = self._base / "experiments"
        self._exp_dir.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    # ── 路径工具 ─────────────────────────────────────────
    def _exp_meta_path(self, exp_id: str) -> Path:
        return self._exp_dir / f"{exp_id}.json"

    def _exp_data_dir(self, exp_id: str) -> Path:
        return self._exp_dir / exp_id

    def _stimuli_dir(self, exp_id: str) -> Path:
        d = self._exp_data_dir(exp_id) / "stimuli"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _sessions_dir(self, exp_id: str) -> Path:
        d = self._exp_data_dir(exp_id) / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _session_path(self, exp_id: str, session_id: str) -> Path:
        return self._sessions_dir(exp_id) / f"{session_id}.json"

    # ── 文件 IO 基元 ─────────────────────────────────────
    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, path)

    @staticmethod
    def _read_json(path: Path) -> Optional[dict]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _safe_remove(path: Path) -> None:
        try:
            if path.exists():
                if path.is_dir():
                    import shutil
                    shutil.rmtree(path)
                else:
                    path.unlink()
        except Exception as e:
            logger.warning(f"[SubjectiveStore] 删除失败 {path}: {e}")

    # ════════════════════════════════════════════════════
    #  实验 CRUD
    # ════════════════════════════════════════════════════
    async def create_experiment(self, data: dict) -> dict:
        """创建实验。data 需含 name/type/config/created_by/stimuli。"""
        exp_id = data.get("experiment_id") or _new_id()
        now = _now_iso()
        exp = {
            "experiment_id": exp_id,
            "name": data.get("name", "未命名实验"),
            "type": data.get("type", "mos"),
            "config": data.get("config", {}),
            "stimuli": data.get("stimuli", []),
            "status": data.get("status", "draft"),
            "created_by": data.get("created_by", "admin"),
            "created_at": now,
            "updated_at": now,
        }
        async with self._lock:
            await asyncio.to_thread(self._write_json, self._exp_meta_path(exp_id), exp)
        logger.info(f"[SubjectiveStore] 创建实验 {exp_id} ({exp['type']}/{exp['name']})")
        return exp

    async def get_experiment(self, exp_id: str) -> Optional[dict]:
        path = self._exp_meta_path(exp_id)
        if not path.exists():
            return None
        try:
            return await asyncio.to_thread(self._read_json, path)
        except Exception as e:
            logger.warning(f"[SubjectiveStore] 读取实验失败 {exp_id}: {e}")
            return None

    async def update_experiment(self, exp_id: str, updates: dict) -> Optional[dict]:
        """更新实验配置。仅允许更新 name/config/stimuli（status/access_token
        只能经由专门的 activate/close 流程修改，禁止通过通用 PUT 覆盖）。"""
        async with self._lock:
            path = self._exp_meta_path(exp_id)
            if not path.exists():
                return None
            exp = await asyncio.to_thread(self._read_json, path)
            for k in ("name", "config", "stimuli"):
                if k in updates:
                    exp[k] = updates[k]
            exp["updated_at"] = _now_iso()
            await asyncio.to_thread(self._write_json, path, exp)
            return exp

    async def list_experiments(self) -> List[dict]:
        files = await asyncio.to_thread(lambda: sorted(self._exp_dir.glob("*.json")))
        result = []
        for path in files:
            try:
                result.append(await asyncio.to_thread(self._read_json, path))
            except Exception:
                continue
        # 按 created_at 倒序
        result.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return result

    async def count_completed_sessions(self, exp_id: str) -> int:
        """统计某实验曾完成过至少一次的听音会话数（轻量：逐个读 session 文件）。

        以 ever_completed_at 是否存在为准（回改 reopen 不影响计数）；旧会话无此字段
        则回退到 status==completed 或 completed_at 非空，保证向后兼容。"""
        sdir = self._sessions_dir(exp_id)
        if not sdir.exists():
            return 0
        files = await asyncio.to_thread(lambda: list(sdir.glob("*.json")))
        n = 0
        for path in files:
            try:
                s = await asyncio.to_thread(self._read_json, path)
                if _has_ever_completed(s):
                    n += 1
            except Exception:
                continue
        return n

    async def delete_experiment(self, exp_id: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._safe_remove, self._exp_meta_path(exp_id))
            await asyncio.to_thread(self._safe_remove, self._exp_data_dir(exp_id))

    async def set_status(self, exp_id: str, status: str) -> Optional[dict]:
        """设置实验状态（仅由 activate/close 调用，写于锁内）。"""
        async with self._lock:
            path = self._exp_meta_path(exp_id)
            if not path.exists():
                return None
            exp = await asyncio.to_thread(self._read_json, path)
            exp["status"] = status
            exp["updated_at"] = _now_iso()
            await asyncio.to_thread(self._write_json, path, exp)
            return exp

    async def set_access_token(self, exp_id: str, token: str) -> Optional[dict]:
        """写入听音人访问令牌（仅由 activate 调用）。"""
        async with self._lock:
            path = self._exp_meta_path(exp_id)
            if not path.exists():
                return None
            exp = await asyncio.to_thread(self._read_json, path)
            exp["access_token"] = token
            exp["status"] = "active"
            exp["updated_at"] = _now_iso()
            await asyncio.to_thread(self._write_json, path, exp)
            return exp

    # ── 刺激音频 ─────────────────────────────────────────
    def stimulus_path(self, exp_id: str, filename: str) -> Path:
        """返回刺激音频的磁盘路径（不验证存在性）。"""
        return self._stimuli_dir(exp_id) / Path(filename).name

    async def save_stimulus_file(self, exp_id: str, filename: str, content: bytes) -> Path:
        """保存一个刺激音频文件，返回磁盘路径。"""
        path = self.stimulus_path(exp_id, filename)
        async with self._lock:
            await asyncio.to_thread(self._write_bytes, path, content)
        return path

    @staticmethod
    def _write_bytes(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(content)

    # ── 音频特征对比结果（mos_ref 预计算缓存）────────────
    def _compare_dir(self, exp_id: str) -> Path:
        d = self._exp_data_dir(exp_id) / "compare"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _compare_path(self, exp_id: str, stimulus_id: str) -> Path:
        # stimulus_id 可能含特殊字符，用 sha1 规范化文件名，避免路径问题
        import hashlib
        hid = hashlib.sha1(stimulus_id.encode("utf-8")).hexdigest()[:16]
        return self._compare_dir(exp_id) / f"{hid}.json"

    async def save_compare_result(self, exp_id: str, stimulus_id: str, data: dict) -> None:
        """保存单个样本的音频特征对比结果（预计算产物）。"""
        path = self._compare_path(exp_id, stimulus_id)
        await asyncio.to_thread(self._write_json, path, data)

    async def get_compare_result(self, exp_id: str, stimulus_id: str) -> Optional[dict]:
        """读取预计算结果；不存在返回 None。"""
        path = self._compare_path(exp_id, stimulus_id)
        if not path.exists():
            return None
        return await asyncio.to_thread(self._read_json, path)

    async def get_compare_results_batch(
        self, exp_id: str, stimulus_ids: List[str],
    ) -> Dict[str, dict]:
        """批量读取多个样本的预计算结果，返回 {stimulus_id: data}（缺失的不含键）。
        一次性读盘，避免前端逐个请求。"""
        out: Dict[str, dict] = {}

        def _read_all() -> Dict[str, dict]:
            res = {}
            for sid in stimulus_ids:
                p = self._compare_path(exp_id, sid)
                if p.exists():
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            res[sid] = json.load(f)
                    except Exception:
                        pass
            return res

        out = await asyncio.to_thread(_read_all)
        return out

    # ════════════════════════════════════════════════════
    #  会话与作答
    # ════════════════════════════════════════════════════
    async def create_session(self, exp_id: str, listener_id: Optional[str], client_ip: Optional[str] = None) -> Optional[dict]:
        """创建一个听音会话。实验须处于 active 态。
        listener_id 可空（听音人免输入，由前端省略，后端用 client_ip 自动标识）。
        会话内固化 trials 序列（含随机化结果），刷新/续答时复用同一序列。
        若同一听音人已有会话（含已完成的），优先复用，避免重复作答/丢失历史。"""
        exp = await self.get_experiment(exp_id)
        if not exp:
            return None
        if exp.get("status") != "active":
            return None
        # listener_id 为空时用 IP 派生标识（同时记录原始 IP 便于审计）
        lid = (listener_id or "").strip() or None
        if not lid and client_ip:
            lid = f"ip:{client_ip}"
        # 优先复用该听音人的已有会话（不论完成与否）
        existing = await self.find_session_by_listener(exp_id, lid or "anonymous")
        if existing:
            logger.info(f"[SubjectiveStore] 复用已有会话 {existing['session_id']} (听音人 {lid})")
            return existing
        # 用 session_id 派生随机种子，保证可复现且各听音人不同
        sid = _new_id()
        rng = random.Random(sid)
        trials = build_trials(exp, rng)
        session = {
            "session_id": sid,
            "experiment_id": exp_id,
            "listener_id": lid or "anonymous",
            "client_ip": client_ip,
            "status": "in_progress",
            "started_at": _now_iso(),
            "completed_at": None,
            "trials": trials,
            "answers": [],        # [{trial_index, stimulus_id, score/choice/dimensions, ...}]
            "current_trial": 0,
        }
        async with self._lock:
            await asyncio.to_thread(
                self._write_json, self._session_path(exp_id, sid), session
            )
        logger.info(
            f"[SubjectiveStore] 创建会话 {sid} "
            f"(实验 {exp_id}, 听音人 {lid}, ip={client_ip or '-'}, {len(trials)} 试次)"
        )
        return session

    async def find_session_by_listener(self, exp_id: str, listener_id: str) -> Optional[dict]:
        """按听音人标识查找已有会话（优先未完成，否则最近完成的）。"""
        sessions = await self.list_sessions(exp_id)
        matches = [s for s in sessions if s.get("listener_id") == listener_id]
        if not matches:
            return None
        # 优先 in_progress；否则取最近完成的
        in_prog = [s for s in matches if s.get("status") == "in_progress"]
        if in_prog:
            return in_prog[0]
        matches.sort(key=lambda s: s.get("completed_at") or s.get("started_at") or "", reverse=True)
        return matches[0]

    async def append_answer(self, exp_id: str, session_id: str, answer: dict) -> Optional[dict]:
        """向会话追加一条作答（幂等：同一 trial_index+stimulus_id 重复提交则覆盖）。"""
        path = self._session_path(exp_id, session_id)
        async with self._lock:
            if not path.exists():
                return None
            session = await asyncio.to_thread(self._read_json, path)
            ans = dict(answer)
            ans.setdefault("answer_id", _new_id())
            ans.setdefault("submitted_at", _now_iso())
            tidx = ans.get("trial_index")
            sid = ans.get("stimulus_id")
            # 幂等覆盖：同 trial+stimulus 已有则替换
            replaced = False
            for i, a in enumerate(session["answers"]):
                if a.get("trial_index") == tidx and a.get("stimulus_id") == sid:
                    ans["answer_id"] = a.get("answer_id", ans["answer_id"])
                    session["answers"][i] = ans
                    replaced = True
                    break
            if not replaced:
                session["answers"].append(ans)
            await asyncio.to_thread(self._write_json, path, session)
            return session

    async def append_answers_batch(
        self, exp_id: str, session_id: str, answers: List[dict]
    ) -> Optional[dict]:
        """批量追加作答（一次锁内完成，幂等覆盖）。"""
        path = self._session_path(exp_id, session_id)
        async with self._lock:
            if not path.exists():
                return None
            session = await asyncio.to_thread(self._read_json, path)
            for answer in answers:
                ans = dict(answer)
                ans.setdefault("answer_id", _new_id())
                ans.setdefault("submitted_at", _now_iso())
                tidx = ans.get("trial_index")
                sid = ans.get("stimulus_id")
                replaced = False
                for i, a in enumerate(session["answers"]):
                    if a.get("trial_index") == tidx and a.get("stimulus_id") == sid:
                        ans["answer_id"] = a.get("answer_id", ans["answer_id"])
                        session["answers"][i] = ans
                        replaced = True
                        break
                if not replaced:
                    session["answers"].append(ans)
            await asyncio.to_thread(self._write_json, path, session)
            return session

    async def set_current_trial(self, exp_id: str, session_id: str, trial_index: int) -> Optional[dict]:
        """记录当前试次位置（断点续传用）。"""
        path = self._session_path(exp_id, session_id)
        async with self._lock:
            if not path.exists():
                return None
            session = await asyncio.to_thread(self._read_json, path)
            session["current_trial"] = int(trial_index)
            await asyncio.to_thread(self._write_json, path, session)
            return session

    async def finish_session(self, exp_id: str, session_id: str) -> Optional[dict]:
        """标记会话完成，并刷新实验 updated_at 以反映最近作答活动。

        首次完成时额外写入 ever_completed_at（永不因回改清空），用于稳定统计
        「曾完成过的听音人数」——reopen 不会让计数回退。"""
        path = self._session_path(exp_id, session_id)
        async with self._lock:
            if not path.exists():
                return None
            session = await asyncio.to_thread(self._read_json, path)
            now = _now_iso()
            session["status"] = "completed"
            session["completed_at"] = now
            # 首次完成才落 ever_completed_at；再次完成（回改后重新提交）不覆盖
            if not session.get("ever_completed_at"):
                session["ever_completed_at"] = now
            await asyncio.to_thread(self._write_json, path, session)
            # 刷新实验元数据的 updated_at
            meta = self._exp_meta_path(exp_id)
            if meta.exists():
                exp = await asyncio.to_thread(self._read_json, meta)
                exp["updated_at"] = now
                await asyncio.to_thread(self._write_json, meta, exp)
            return session

    async def reopen_session(self, exp_id: str, session_id: str) -> Optional[dict]:
        """重新打开已完成的会话，供听音人回改。状态改回 in_progress。

        仅清空当前轮的 completed_at；ever_completed_at 保留，统计计数不回退。"""
        path = self._session_path(exp_id, session_id)
        async with self._lock:
            if not path.exists():
                return None
            session = await asyncio.to_thread(self._read_json, path)
            session["status"] = "in_progress"
            session["completed_at"] = None
            await asyncio.to_thread(self._write_json, path, session)
            return session

    async def get_session(self, exp_id: str, session_id: str) -> Optional[dict]:
        path = self._session_path(exp_id, session_id)
        if not path.exists():
            return None
        try:
            return await asyncio.to_thread(self._read_json, path)
        except Exception:
            return None

    async def list_sessions(self, exp_id: str, only_completed: bool = False) -> List[dict]:
        """列出会话。only_completed=True 时只返回曾完成过至少一次的会话
        （以 ever_completed_at 为准，回改 reopen 不影响；兼容旧会话）。"""
        sdir = self._sessions_dir(exp_id)
        files = await asyncio.to_thread(lambda: sorted(sdir.glob("*.json")))
        result = []
        for path in files:
            try:
                s = await asyncio.to_thread(self._read_json, path)
                if only_completed and not _has_ever_completed(s):
                    continue
                result.append(s)
            except Exception:
                continue
        return result

    # ════════════════════════════════════════════════════
    #  结果汇总统计
    # ════════════════════════════════════════════════════
    @staticmethod
    def _listener_label_map(listener_ids) -> Dict[str, str]:
        """把真实 listener_id（用户名/ ip:xxx）稳定映射成脱敏序号「听音人 N」。

        按 listener_id 字典序排序后从 1 编号，保证同一实验跨调用（汇总/明细/PDF）
        序号一致。展示层统一用序号，后端仍以原 listener_id 做属主校验。
        """
        uniq = sorted({lid for lid in listener_ids if lid})
        return {lid: f"听音人 {i + 1}" for i, lid in enumerate(uniq)}

    async def compute_results(self, exp_id: str) -> Optional[dict]:
        """汇总实验结果（仅统计已完成会话）。"""
        exp = await self.get_experiment(exp_id)
        if not exp:
            return None
        sessions = await self.list_sessions(exp_id, only_completed=True)
        exp_type = exp.get("type", "mos")

        # 收集所有作答，并附带所在试次元数据（ABX 按配对聚合所需）
        all_answers = []
        for s in sessions:
            trials = {t.get("trial_index"): t for t in (s.get("trials") or [])}
            for a in s.get("answers", []):
                a2 = dict(a)
                a2["listener_id"] = s.get("listener_id")
                a2["session_id"] = s.get("session_id")
                t = trials.get(a.get("trial_index"))
                if t:
                    conds = t.get("conditions") or []
                    a2["trial_group"] = t.get("group")
                    a2["trial_correct_choice"] = t.get("correct_choice")
                    a2["trial_a_label"] = conds[0].get("label") if len(conds) > 0 else None
                    a2["trial_b_label"] = conds[1].get("label") if len(conds) > 1 else None
                all_answers.append(a2)

        summary = {
            "experiment_id": exp_id,
            "type": exp_type,
            "sessions": len(sessions),
            "listeners": len({s.get("listener_id") for s in sessions}),
            "total_answers": len(all_answers),
            "per_condition": {},
            "per_listener": {},
            "extra": {},
        }

        if exp_type in ("mos", "mos_ref", "mushra"):
            self._summarize_scores(all_answers, exp, summary)
        elif exp_type == "abx":
            self._summarize_choices(all_answers, exp, summary)
        elif exp_type == "detection":
            self._summarize_detection(all_answers, exp, summary)

        # 展示层脱敏：把 per_listener 与 listener_flags 里的真实 listener_id
        # 换成「听音人 N」序号（后端属主校验仍用原 listener_id，不在此处）。
        lid_map = self._listener_label_map(
            s.get("listener_id") for s in sessions)
        if summary.get("per_listener"):
            summary["per_listener"] = {
                lid_map.get(lid, lid): st
                for lid, st in summary["per_listener"].items()
            }
        for f in (summary.get("extra", {}).get("listener_flags") or []):
            f["listener_id"] = lid_map.get(f.get("listener_id"), f.get("listener_id"))

        return summary

    @staticmethod
    def _mean_ci(values: List[float]) -> dict:
        """计算均值/标准差/95%CI/中位数/Q1/Q3/IQR/min/max/n。"""
        n = len(values)
        if n == 0:
            return {"n": 0}
        mean = statistics.fmean(values)
        std = statistics.pstdev(values) if n > 1 else 0.0
        # 95%CI ≈ mean ± 1.96 * std/sqrt(n)
        if n > 1:
            ci_half = 1.96 * (statistics.stdev(values) / math.sqrt(n))
        else:
            ci_half = 0.0
        # 四分位数（n>=2 才有意义；quantiles 需至少 2 个数据点）
        q1 = q3 = iqr = None
        if n >= 2:
            qs = statistics.quantiles(values, n=4, method="inclusive")
            q1, q3 = round(qs[0], 3), round(qs[2], 3)
            iqr = round(qs[2] - qs[0], 3)
        return {
            "n": n,
            "mean": round(mean, 3),
            "std": round(std, 3),
            "ci_low": round(mean - ci_half, 3),
            "ci_high": round(mean + ci_half, 3),
            "median": round(statistics.median(values), 3),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "min": round(min(values), 3),
            "max": round(max(values), 3),
        }

    def _summarize_scores(self, answers: List[dict], exp: dict, summary: dict) -> None:
        """汇总 MOS/MUSHRA 的分值型作答。"""
        exp_type = exp.get("type")

        # 构建 stimulus_id -> label 映射，便于结果用可读名
        label_map = {s.get("stimulus_id"): (s.get("label") or s.get("stimulus_id") or "?")
                     for s in (exp.get("stimuli") or [])}

        bucket: Dict[str, List[float]] = {}
        for a in answers:
            score = a.get("score")
            if score is None:
                continue
            sid = a.get("stimulus_id", "?")
            lbl = label_map.get(sid, sid)
            bucket.setdefault(lbl, []).append(float(score))
        for lbl, vals in bucket.items():
            summary["per_condition"][lbl] = self._mean_ci(vals)

        # 按听音人汇总个人评分尺度（均值/标准差/完成数），用于识别异常听音人
        listener_scores: Dict[str, List[float]] = {}
        listener_counts: Dict[str, int] = {}
        for a in answers:
            lid = a.get("listener_id", "?")
            v = a.get("score")
            # 上一行已保证 vals 不含 None，无需重复过滤
            vals = [float(v)] if v is not None else []
            if vals:
                listener_scores.setdefault(lid, []).extend(vals)
                listener_counts[lid] = listener_counts.get(lid, 0) + 1
        for lid, vals in listener_scores.items():
            stat = self._mean_ci(vals)
            stat["answers"] = listener_counts.get(lid, 0)
            summary["per_listener"][lid] = stat

        # MUSHRA 特有：隐藏参考得分校验（应接近上限）
        if exp_type == "mushra":
            hidden_ref_scores = []
            for a in answers:
                stim = next(
                    (s for s in exp.get("stimuli", []) if s.get("stimulus_id") == a.get("stimulus_id")),
                    None,
                )
                if stim and stim.get("role") == "hidden_reference" and a.get("score") is not None:
                    hidden_ref_scores.append(float(a["score"]))
            if hidden_ref_scores:
                summary["extra"]["hidden_reference"] = self._mean_ci(hidden_ref_scores)

        # ── 高阶统计：听音人一致性 ICC + 异常听音人标记 ──
        # 需要 listener×condition 分数矩阵；用上面已建的 label_map 把 stimulus_id 转可读名
        icc = self._compute_icc(answers, label_map)
        if icc is not None:
            summary["extra"]["icc"] = icc
        flags = self._flag_listeners(summary.get("per_listener", {}), answers, label_map)
        if flags:
            summary["extra"]["listener_flags"] = flags

    @staticmethod
    def _compute_icc(answers: List[dict], label_map: Dict[str, str]) -> Optional[dict]:
        """听音人相对一致性 ICC(C,1)：两向随机效应、单一评分、consistency 口径。

        角色：条件（被评音频）= subject（行），听音人 = rater（列）。
        衡量「不同听音人对各音频的排序/相对差异是否一致」，**忽略听音人整体偏严/偏松
        的常数偏移**——主观评测关心的是排序一致性而非绝对分数一致，故用 consistency
        而非 absolute-agreement 口径。仅用所有听音人都覆盖的条件交集（平衡子设计）；
        条件数<2 或听音人数<2 返回 None。
        """
        # 收集 (listener, condition_label) -> [scores]
        cell: Dict[tuple, List[float]] = {}
        for a in answers:
            v = a.get("score")
            if v is None:
                continue
            lid = a.get("listener_id", "?")
            sid = a.get("stimulus_id", "?")
            lbl = label_map.get(sid, sid)
            cell.setdefault((lid, lbl), []).append(float(v))
        if not cell:
            return None
        listeners = sorted({lid for lid, _ in cell})
        conditions = sorted({lbl for _, lbl in cell})
        # 取所有听音人都评了的条件交集
        common = [c for c in conditions
                  if all((lid, c) in cell for lid in listeners)]
        if len(common) < 2 or len(listeners) < 2:
            return None
        # 矩阵：行=条件(n)，列=听音人(k)，每格取该听音人对该条件的均分
        n, k = len(common), len(listeners)
        mat = []
        for c in common:
            row = []
            for lid in listeners:
                vals = cell[(lid, c)]
                row.append(sum(vals) / len(vals))
            mat.append(row)
        grand = sum(sum(r) for r in mat) / (n * k)
        row_means = [sum(r) / k for r in mat]                       # 各条件均值
        col_means = [sum(mat[i][j] for i in range(n)) / n for j in range(k)]  # 各听音人均值
        ss_r = k * sum((rm - grand) ** 2 for rm in row_means)       # 条件间（subject）
        ss_c = n * sum((cm - grand) ** 2 for cm in col_means)       # 听音人间（rater）
        ss_t = sum((mat[i][j] - grand) ** 2 for i in range(n) for j in range(k))
        # consistency 口径（ICC(C,1), McGraw & Wong）：残差仍扣除听音人主效应，
        # 使听音人整体偏严/偏松的常数偏移不进入误差项；但分母不含 MS_C 项，
        # 故只反映排序/相对差异一致性，不被绝对分偏移拉低。
        ss_e = ss_t - ss_r - ss_c
        ms_r = ss_r / (n - 1)
        ms_e = ss_e / ((n - 1) * (k - 1))
        denom = ms_r + (k - 1) * ms_e
        if denom <= 0:
            return None
        icc = (ms_r - ms_e) / denom
        return {
            "icc": round(icc, 3),
            "form": "ICC(C,1)",
            "n_listeners": k,
            "n_conditions": n,
            "rating": SubjectiveStore._icc_rating(icc),
        }

    @staticmethod
    def _icc_rating(icc: float) -> str:
        """ICC 文字评级（常用阈值）。"""
        if icc < 0.5:
            return "差"
        if icc < 0.75:
            return "中"
        if icc < 0.9:
            return "好"
        return "优"

    @staticmethod
    def _flag_listeners(
        per_listener: Dict[str, dict], answers: List[dict], label_map: Dict[str, str],
    ) -> List[dict]:
        """标记可能异常的听音人：整体偏高/低、打分极不稳定、与群体排序不一致。

        三条规则满足任一即标记。返回 [{listener_id, mean, std, flags:[原因...]}]。
        """
        if len(per_listener) < 2:
            return []
        # 全体听音人均值/std（用各听音人个人均值聚合，避免高产出听音人主导）
        means = [st.get("mean") for st in per_listener.values()
                 if isinstance(st, dict) and st.get("mean") is not None]
        if len(means) < 2:
            return []
        g_mean = statistics.fmean(means)
        g_std = statistics.pstdev(means) if len(means) > 1 else 0.0
        if g_std <= 0:
            return []  # 全体完全一致，无从判定异常

        # 群体对各条件的排名（用于一致性规则）。用中位数而非均值聚合，
        # 使群体排序对单个异常听音人鲁棒——否则异常者会污染群体排名，
        # 反把正常听音人误判为「不一致」。
        cell: Dict[tuple, List[float]] = {}
        for a in answers:
            v = a.get("score")
            if v is None:
                continue
            lid = a.get("listener_id", "?")
            sid = a.get("stimulus_id", "?")
            lbl = label_map.get(sid, sid)
            cell.setdefault((lid, lbl), []).append(float(v))
        cond_scores = {}
        for (_, lbl), vals in cell.items():
            cond_scores.setdefault(lbl, []).extend(vals)
        group_rank = {}
        if len(cond_scores) >= 3:
            order = sorted(cond_scores, key=lambda c: -statistics.median(cond_scores[c]))
            group_rank = {c: i for i, c in enumerate(order)}

        flags_list = []
        for lid, st in per_listener.items():
            if not isinstance(st, dict) or st.get("mean") is None:
                continue
            flags = []
            m, s = st["mean"], st.get("std") or 0.0
            # 规则1：整体偏高/偏低
            if abs(m - g_mean) > 1.5 * g_std:
                flags.append(f"整体均值偏离群体（{m:.2f} vs 群体 {g_mean:.2f}）")
            # 规则2：打分极不稳定
            listener_stds = [x.get("std") or 0.0 for x in per_listener.values()
                             if isinstance(x, dict)]
            g_pstd = statistics.pstdev(listener_stds) if len(listener_stds) > 1 else 0.0
            mean_std = statistics.fmean(listener_stds) if listener_stds else 0.0
            if mean_std > 0 and s > 1.5 * mean_std:
                flags.append(f"打分波动大（std={s:.2f}）")
            # 规则3：与群体排序不一致（Spearman 等级相关 < 0.3）
            if group_rank:
                this_conds = {lbl: statistics.fmean(vs) for (l2, lbl), vs in cell.items()
                              if l2 == lid and lbl in group_rank}
                if len(this_conds) >= 3:
                    this_order = sorted(this_conds, key=lambda c: -this_conds[c])
                    this_rank = {c: i for i, c in enumerate(this_order)}
                    common = sorted(group_rank, key=lambda c: group_rank[c])
                    xs = [group_rank[c] for c in common if c in this_rank]
                    ys = [this_rank[c] for c in common if c in this_rank]
                    if len(xs) >= 3:
                        rho = _spearman(xs, ys)
                        if rho is not None and rho < 0.3:
                            flags.append(f"与群体排序不一致（ρ={rho:.2f}）")
            if flags:
                flags_list.append({
                    "listener_id": lid,
                    "mean": round(m, 3),
                    "std": round(s, 3),
                    "flags": flags,
                })
        return flags_list

    def _summarize_choices(self, answers: List[dict], exp: dict, summary: dict) -> None:
        """汇总 ABX/偏好的选项计数、比例与正确率。

        聚合键取「A标签 vs B标签」（来自 trial 的 conditions，而非 trial_index——
        trial_index 因随机化在各听音人间顺序不一致，无法横向比较）。无标签信息时
        回退到 trial 的 group，再回退到 stimulus_id。

        偏好(preference)/A-B 二选一(ab) 模式额外用 Bradley-Terry 模型拟合各音频
        偏好能力值：比单纯计数更稳健，且能估计未直接配对的音频间相对偏好（缩减
        配对设计下尤其重要）。ABX 辨别模式是检测任务而非偏好，不适用 BT。"""
        cfg = exp.get("config") or {}
        mode = cfg.get("mode", "preference")

        bucket: Dict[str, Dict[str, int]] = {}
        overall_counts: Dict[str, int] = {}
        correct = 0
        total_judged = 0
        # Bradley-Terry 用：{(winner_label, loser_label): count}
        bt_wins: Dict[tuple, int] = {}
        for a in answers:
            sid = a.get("stimulus_id", "?")
            choice = a.get("choice")
            if choice is None:
                continue
            # 构建稳定的配对键：A标签 vs B标签
            a_lbl = a.get("trial_a_label")
            b_lbl = a.get("trial_b_label")
            if a_lbl and b_lbl:
                key = f"{a_lbl} vs {b_lbl}"
            elif a.get("trial_group"):
                key = f"配对 {a['trial_group']}"
            else:
                key = sid
            bucket.setdefault(key, {})
            bucket[key][choice] = bucket[key].get(choice, 0) + 1
            overall_counts[choice] = overall_counts.get(choice, 0) + 1
            # 非强制选项（如「无法判断」）是弃权，不计入正确率分母，否则会
            # 把弃权算成错误判断、拉低辨别正确率。
            unforced_label = cfg.get("unforced")
            is_unforced = bool(unforced_label) and (choice or "").replace(" ", "") == unforced_label.replace(" ", "")
            # 正确率：只用 trial 固化的 correct_choice。
            # 2026-11-21 评审修复（P1-13）：不再回落到答案自带 correct_choice——
            # 那是客户端可提交字段，听音人可自行填报正解刷正确率。历史数据中
            # 答案自带的字段不再参与正确率判定。
            cc = a.get("trial_correct_choice")
            if cc and not is_unforced:
                total_judged += 1
                norm = (choice or "").replace(" ", "")
                if norm == cc or norm == f"X与{cc}相同" or norm == f"更喜欢{cc}" or norm == f"选{cc}":
                    correct += 1
            # 收集偏好胜负对（仅 preference/ab 模式有明确胜者）
            if a_lbl and b_lbl and mode in ("preference", "ab"):
                winner = _choice_winner(choice, a_lbl, b_lbl)
                if winner:
                    loser = b_lbl if winner == a_lbl else a_lbl
                    k = (winner, loser)
                    bt_wins[k] = bt_wins.get(k, 0) + 1
        for key, counts in bucket.items():
            total = sum(counts.values())
            summary["per_condition"][key] = {
                "n": total,
                "counts": counts,
                "proportions": {k: round(v / total, 3) for k, v in counts.items()},
            }
        # 总体选择分布（所有配对合计），单一听音人时也能给出有意义的汇总
        if overall_counts:
            ot = sum(overall_counts.values())
            summary["extra"]["abx_overall"] = {
                "mode": mode,
                "counts": overall_counts,
                "proportions": {k: round(v / ot, 3) for k, v in overall_counts.items()},
            }
        if total_judged:
            summary["extra"]["abx_accuracy"] = {
                "correct": correct,
                "total": total_judged,
                "rate": round(correct / total_judged, 3),
            }
        # Bradley-Terry 偏好能力排行（仅 preference/ab 模式）
        if bt_wins:
            bt = self._fit_bradley_terry(bt_wins)
            if bt:
                summary["extra"]["bradley_terry"] = {
                    "mode": mode,
                    "ranking": bt,
                }
            # 胜率矩阵：直接对比每对音频的胜负，供前端画热力图。
            # matrix[winner][loser] = 胜次；items 按 BT 能力降序（无 BT 时按胜次降序）。
            items_order = [r["label"] for r in bt] if bt else \
                sorted({x for pair in bt_wins for x in pair},
                       key=lambda it: -sum(c for (w, l), c in bt_wins.items() if w == it))
            matrix = {a: {b: 0 for b in items_order} for a in items_order}
            for (w, l), c in bt_wins.items():
                if w in matrix and l in matrix[w]:
                    matrix[w][l] = c
            summary["extra"]["win_matrix"] = {"items": items_order, "matrix": matrix}

    def _summarize_detection(self, answers: List[dict], exp: dict, summary: dict) -> None:
        """异常检测汇总：按丢包率条件聚合检出率，并用信号检测论 d' 扣除虚警。

        约定：stimuli 的 group 字段存丢包率数值字符串（"0"/"0.1"/"0.5" 等），
        label 存 condition_id。choice 为「有异常」/「无异常」（可选「无法判断」弃权）。
        group="0"（0% 丢包/clean）条件汇总为虚警率（false alarm）。

        d' = z(hit_rate) - z(false_alarm_rate)，hit/FA 率在 [0.01, 0.99] 截断
        避免 z 变换发散。报告两个阈值：
          - threshold_50：原始检出率达 50% 的丢包率（表面感知阈值）
          - threshold_d1：d' 达 1.0 的丢包率（约 76% 检出率扣除虚警，稳健工程阈值）
        """
        cfg = exp.get("config") or {}
        abnormal_label = cfg.get("abnormal_label", "有异常")
        # label_map: stimulus_id -> (label, group/plr)
        stim_map = {s.get("stimulus_id"): s for s in (exp.get("stimuli") or [])}

        # 按条件(label)聚合检出
        bucket: Dict[str, Dict[str, int]] = {}   # label -> {有异常, 无异常, 无法判断}
        plr_of: Dict[str, float] = {}
        for a in answers:
            choice = a.get("choice")
            if choice is None:
                continue
            sid = a.get("stimulus_id", "?")
            stim = stim_map.get(sid, {})
            lbl = stim.get("label") or sid
            grp = stim.get("group")
            try:
                plr = float(grp) if grp is not None else float("nan")
            except (TypeError, ValueError):
                plr = float("nan")
            plr_of[lbl] = plr
            b = bucket.setdefault(lbl, {"有异常": 0, "无异常": 0, "无法判断": 0})
            if choice in b:
                b[choice] += 1
            elif choice == abnormal_label:
                b["有异常"] += 1
            else:
                # 兼容自定义异常文案：非异常选项归入「无异常」
                b["无异常"] += 1

        # 虚警率：取 plr==0 条件
        fa_labels = [lbl for lbl, p in plr_of.items() if p == 0.0]
        fa_total = sum(sum(bucket[l].values()) for l in fa_labels)
        fa_hits = sum(bucket[l].get("有异常", 0) for l in fa_labels)
        fa_rate = (fa_hits / fa_total) if fa_total else 0.0

        per_cond = {}
        rows_for_threshold = []  # (plr, hit_rate, d_prime)
        for lbl, counts in bucket.items():
            total = sum(counts.values())
            if total == 0:
                continue
            hits = counts.get("有异常", 0)
            hit_rate = hits / total
            dp = self._d_prime(hit_rate, fa_rate)
            plr = plr_of.get(lbl, float("nan"))
            per_cond[lbl] = {
                "n": total, "hits": hits, "hit_rate": round(hit_rate, 3),
                "plr": plr, "d_prime": round(dp, 3),
            }
            if plr == plr:  # 非 NaN
                rows_for_threshold.append((plr, hit_rate, dp))

        summary["per_condition"].update(per_cond)
        summary["extra"]["detection"] = {
            "false_alarm_rate": round(fa_rate, 3),
            "abnormal_label": abnormal_label,
            "per_condition": per_cond,
            "threshold_50": self._estimate_threshold(rows_for_threshold, target="hit", value=0.5),
            "threshold_d1": self._estimate_threshold(rows_for_threshold, target="dprime", value=1.0),
        }

    @staticmethod
    def _d_prime(hit_rate: float, fa_rate: float) -> float:
        """信号检测论 d' = z(hit) - z(fa)，率值在 [0.01,0.99] 截断防发散。"""
        from scipy.stats import norm
        def clip(p):
            return min(max(p, 0.01), 0.99)
        return float(norm.ppf(clip(hit_rate)) - norm.ppf(clip(fa_rate)))

    @staticmethod
    def _estimate_threshold(rows: List[tuple], target: str, value: float) -> Optional[dict]:
        """线性插值估算达到目标值(value)的丢包率。rows=[(plr, hit_rate, d_prime)]。
        target='hit' 用 hit_rate，'dprime' 用 d_prime。按 plr 升序找跨越 value 的相邻两点插值。"""
        if not rows:
            return None
        rows = sorted(rows, key=lambda r: r[0])
        key_idx = 1 if target == "hit" else 2
        # 若最低 plr 已超目标，阈值 < 最低点，记为 0 附近
        if rows[0][key_idx] >= value:
            return {"plr": 0.0, "note": "最低丢包率已达/超目标值"}
        for i in range(len(rows) - 1):
            y0, y1 = rows[i][key_idx], rows[i + 1][key_idx]
            if y0 < value <= y1:
                x0, x1 = rows[i][0], rows[i + 1][0]
                # 线性插值
                xp = x0 + (value - y0) * (x1 - x0) / (y1 - y0) if y1 != y0 else x0
                return {"plr": round(xp, 3)}
        return {"plr": None, "note": "最高丢包率未达目标值"}

    @staticmethod
    def _fit_bradley_terry(
        wins: Dict[tuple, int], iters: int = 500, eps: float = 1e-9,
    ) -> List[dict]:
        """Bradley-Terry 模型拟合：从成对胜负计数估计各选项的偏好能力值。

        P(i 胜 j) = exp(b_i) / (exp(b_i) + exp(b_j))。用迭代 MM 算法求解，
        归一化防漂移，输出对数能力值（均值 0）。能力值越高越受偏好。

        返回按能力值降序排列的排行：[{label, ability, wins, losses, n}, ...]。
        至少需要 2 个选项且胜负关系非退化才返回结果，否则返回 []。
        """
        items = sorted({x for pair in wins for x in pair})
        if len(items) < 2:
            return []
        win_cnt: Dict[str, float] = {it: 0.0 for it in items}
        # opp[item] = [(opponent, count)] 对该 item 出现的所有对局
        opp: Dict[str, List[tuple]] = {it: [] for it in items}
        for (w, l), c in wins.items():
            win_cnt[w] += c
            opp[w].append((l, c))
            opp[l].append((w, c))
        # 退化检查：某项全胜或全负会导致能力值发散，无法稳定估计
        if any(win_cnt[it] == 0 for it in items) or \
           any(win_cnt[it] == sum(c for _, c in opp[it]) for it in items):
            # 仍可拟合，但能力值会趋于 ±∞；这里给出基于胜率的稳健排行
            return SubjectiveStore._bt_fallback(wins, items, win_cnt, opp)
        p: Dict[str, float] = {it: 1.0 for it in items}
        for _ in range(iters):
            new: Dict[str, float] = {}
            maxd = 0.0
            for it in items:
                denom = 0.0
                for o, c in opp[it]:
                    s = p[it] + p[o]
                    if s > eps:
                        denom += c / s
                if denom < eps:
                    new[it] = p[it]
                    continue
                val = win_cnt[it] / denom
                new[it] = val
                maxd = max(maxd, abs(val - p[it]))
            # L2 归一化防漂移
            norm = math.sqrt(sum(v * v for v in new.values())) or 1.0
            p = {it: v / norm for it, v in new.items()}
            if maxd < eps:
                break
        # 转对数尺度并中心化（均值 0），便于横向比较
        log_p = {it: math.log(v) for it, v in p.items()}
        mean_lp = sum(log_p.values()) / len(log_p)
        ranking = []
        for it in items:
            w = int(round(win_cnt[it]))
            played = sum(c for _, c in opp[it])
            ranking.append({
                "label": it,
                "ability": round(log_p[it] - mean_lp, 3),
                "wins": w,
                "losses": played - w,
                "n": played,
            })
        ranking.sort(key=lambda x: x["ability"], reverse=True)
        return ranking

    @staticmethod
    def _bt_fallback(
        wins: Dict[tuple, int], items: List[str],
        win_cnt: Dict[str, float], opp: Dict[str, List[tuple]],
    ) -> List[dict]:
        """BT 退化回退：当某项全胜/全负导致能力值发散时，改用胜率排行。
        给全胜项一个上限能力、全负项一个下限能力，避免误导性的精确数值。"""
        ranking = []
        for it in items:
            w = int(round(win_cnt[it]))
            played = sum(c for _, c in opp[it])
            rate = w / played if played else 0.0
            # 用 logit 近似作能力值，全胜/全负时夹到 ±4.6（对应 ~99% 胜率）
            r = max(1e-3, min(1 - 1e-3, rate))
            ability = math.log(r / (1 - r))
            ranking.append({
                "label": it,
                "ability": round(ability, 3),
                "wins": w,
                "losses": played - w,
                "n": played,
            })
        ranking.sort(key=lambda x: x["ability"], reverse=True)
        return ranking

    async def get_detail(self, exp_id: str, only_completed: bool = True) -> Optional[dict]:
        """获取逐条作答明细（扁平化），用于导出/前端表格。
        默认仅已完成会话，与汇总口径一致。附带试次元数据（A/B 标签、正解、
        是否答对），使 ABX 明细可读。"""
        exp = await self.get_experiment(exp_id)
        if not exp:
            return None
        sessions = await self.list_sessions(exp_id, only_completed=only_completed)
        # 展示层脱敏：明细表听音人列用「听音人 N」序号，与汇总/PDF 口径一致。
        lid_map = self._listener_label_map(
            s.get("listener_id") for s in sessions)
        rows = []
        for s in sessions:
            trials = {t.get("trial_index"): t for t in (s.get("trials") or [])}
            for a in s.get("answers", []):
                t = trials.get(a.get("trial_index"))
                row = {
                    "session_id": s.get("session_id"),
                    "listener_id": lid_map.get(s.get("listener_id"), s.get("listener_id")),
                    "session_status": s.get("status"),
                    **a,
                }
                if t:
                    conds = t.get("conditions") or []
                    row["a_label"] = conds[0].get("label") if len(conds) > 0 else None
                    row["b_label"] = conds[1].get("label") if len(conds) > 1 else None
                    row["trial_group"] = t.get("group")
                    cc = t.get("correct_choice")
                    row["correct_choice"] = cc
                    unforced_label = (exp.get("config") or {}).get("unforced")
                    norm = (a.get("choice") or "").replace(" ", "")
                    is_unforced = bool(unforced_label) and norm == unforced_label.replace(" ", "")
                    row["is_unforced"] = is_unforced
                    if cc and not is_unforced:
                        row["is_correct"] = bool(
                            norm == cc
                            or norm == f"X与{cc}相同"
                            or norm == f"更喜欢{cc}"
                            or norm == f"选{cc}"
                        )
                rows.append(row)
        return {"experiment_id": exp_id, "type": exp.get("type"), "rows": rows}


# ── 全局单例 ──
_subjective_store: Optional[SubjectiveStore] = None


def init_subjective_store(base_dir: str) -> SubjectiveStore:
    global _subjective_store
    if _subjective_store is None:
        _subjective_store = SubjectiveStore(base_dir)
    return _subjective_store


def get_subjective_store() -> Optional[SubjectiveStore]:
    return _subjective_store
