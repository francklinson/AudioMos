#!/usr/bin/env python3
"""
音乐参考解析层：参考匹配 + 时间定位 + 裁剪精对齐。

为音乐质量评分的全参考指标（ViSQOL/PEAQb/分带SISDR/音符级诊断）提供统一的
"被测文件 → 对齐后的参考片段"解析，解决三个问题：
  1. 文件名不匹配（改名/无同名）→ Shazam 指纹内容匹配兜底
  2. 30s 录音是整曲参考的片段 → 指纹定位参考内偏移，参考裁剪到重叠区间
  3. 现场麦克风起始点随机 → GCC-PHAAT 互相关样本级精对齐

复用资产：
  - reference_matcher.ReferenceMatcher（Shazam 指纹，全局单例，只认已注册参考）
  - 旧版 reference_pipeline.cut_and_align 的互相关质量门槛思路

解析产物 RefPlan 中的 ref_path 已是"与被测等长、同采样率、时间对齐"的参考 wav，
各指标直接喂即可，无需再做 _match_sr / 时长处理。
"""
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger('audiomos')

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CORE_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_PROJECT_ROOT, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_ALIGN_CACHE_DIR = Path("/tmp/music_align_cache")

# 对齐互相关质量门槛与限幅（沿用旧版 cut_and_align 正常 SNR 档）
ALIGN_QUALITY_MIN = 0.25
# 精对齐 lag 搜索限幅：须覆盖裁剪余量（指纹定位误差）+ 演唱速度差余量
ALIGN_MAX_LAG_S = 2.5
# 对齐产物与被测的逐样本余弦相似度门槛：低于此值视为指纹假匹配（纯噪声
# 的随机 hash 碰撞会产生 hash 数量可观的假候选，hash 数量本身无法区分）。
# 但重度损伤（深丢包/强噪声）会真实压低逐样本相关性——指纹 hash 强度与
# 假匹配相差一个数量级（实测真匹配 247 vs 噪声碰撞 10~20），故分级：
# 强指纹（hash>=80）放宽到 0.12，中等指纹维持 0.3。
ALIGN_SIM_MIN = 0.3
ALIGN_SIM_MIN_STRONG = 0.12
ALIGN_HASH_STRONG = 80
# 指纹定位后参考裁剪窗的左右余量（秒）
TRIM_MARGIN_S = 1.0
# 参考与被测时长差在此以内视为整曲同源，无需定位/裁剪
FULLTRACK_TOL_S = 1.5


@dataclass
class RefPlan:
    """单个被测文件的参考解析结果。"""
    ref_path: str            # 可直接喂全参考指标的参考 wav（对齐+裁剪后）
    ref_file: str            # 命中的原始参考文件（绝对路径）
    method: str              # same_name_aligned / fingerprint_aligned / same_name_raw
    offset_in_ref_s: float   # 录音起点在整曲参考中的时间（诊断用；整曲直用为 0.0）
    align_quality: float     # 互相关峰值比（诊断用；整曲直用为 1.0）

    def meta(self) -> Dict:
        return {
            "match_method": self.method,
            "match_ref": os.path.basename(self.ref_file),
            "align_offset_s": round(self.offset_in_ref_s, 3),
            "align_quality": round(self.align_quality, 3),
        }


class MusicRefResolver:
    """音乐参考解析器：按任务粒度创建，resolve 结果进程内缓存。"""

    def __init__(self, ref_dirs):
        # ref_dirs 允许 str 或 List[str]（与 music_calculator._as_dirs 同口径）
        if isinstance(ref_dirs, (list, tuple)):
            self.ref_dirs = [str(d) for d in ref_dirs]
        else:
            self.ref_dirs = [str(ref_dirs)]
        self._cache: Dict[str, Optional[RefPlan]] = {}
        self._fp_matcher = None          # 全局 Shazam 匹配器（懒加载）
        self._fp_ready = False
        self._fp_lib_dir = None          # 指纹库对应的参考库目录
        self._scratch_matcher = None     # 单文件 scratch 库（同名但不匹配库内已注册参考时）

    # ---------- 同名查找（原 _find_ref 逻辑迁移） ----------

    def _find_same_name(self, test_file: str) -> Optional[str]:
        test_abs = os.path.abspath(test_file)
        base = os.path.basename(test_file)
        stem = os.path.splitext(base)[0]
        for d in self.ref_dirs:
            for cand in (os.path.join(d, base),
                         os.path.join(d, stem + ".wav"),
                         os.path.join(d, stem + ".mp3"),
                         os.path.join(d, stem + ".flac")):
                if os.path.exists(cand) and os.path.abspath(cand) != test_abs:
                    return cand
        return None

    # ---------- 指纹定位 ----------

    def _get_fp_matcher(self):
        """全局指纹匹配器（只含平台参考库中已注册的参考）。"""
        if not self._fp_ready:
            self._fp_ready = True
            try:
                from reference_matcher import get_reference_matcher
                # 平台参考库目录 = ref_dirs 中的最后一个（ref_dir 传参口径：
                # [任务上传目录, 平台参考库]；仅平台库维护指纹）
                lib_dir = None
                for d in reversed(self.ref_dirs):
                    if os.path.exists(os.path.join(d, ".metadata.json")):
                        lib_dir = d
                        break
                if lib_dir:
                    self._fp_lib_dir = lib_dir
                    self._fp_matcher = get_reference_matcher(ref_dir=lib_dir)
                    stats = self._fp_matcher.database.get_statistics()
                    logger.info(f"[MusicAlign] 指纹库就绪: {stats.get('total_references', '?')} 首")
                else:
                    logger.info("[MusicAlign] 无已注册参考库目录，指纹匹配不可用")
            except Exception as e:
                logger.warning(f"[MusicAlign] 指纹匹配器初始化失败: {e}")
        return self._fp_matcher

    def _fp_locate(self, test_file: str, snr_retry: bool = True) -> Optional[Dict]:
        """在指纹库中定位被测文件对应的参考与参考内偏移。

        Returns: {"ref_file", "offset_in_ref_s", "hash_count", "confidence"}
        """
        matcher = self._get_fp_matcher()
        if matcher is None or not matcher.database.entries:
            return None
        try:
            results = matcher.match_test_audio(test_file)
        except Exception as e:
            logger.warning(f"[MusicAlign] 指纹匹配异常: {e}")
            return None
        # 指纹库含全部类型参考；音乐任务只接受 music 类型的命中
        # （speech 参考的假命中需按类型先行拒绝）
        if results and self._fp_lib_dir:
            try:
                from reference_matcher import get_registered_ref_audio_types
                type_map = get_registered_ref_audio_types(self._fp_lib_dir)
                results = [r for r in results
                           if type_map.get(os.path.abspath(r.ref_file), "speech") == "music"]
            except Exception as e:
                # 2026-11-21 评审修复：原为 except: pass——类型过滤一旦异常，
                # speech 参考会原样混入音乐全参考指标（d792c25 想堵的洞）。
                # 与 _fp_locate 其他失败路径一致：宁可无参考也不串类型。
                logger.warning(f"[MusicAlign] 参考类型过滤失败,放弃本次指纹结果: {e}")
                return None
        if not results and snr_retry:
            # 低 SNR 自适应阈值重试（麦克风底噪场景）
            try:
                from reference_matcher import FingerprintConfig
                adaptive = FingerprintConfig().create_adaptive(snr_db=5.0)
                matcher.config = adaptive
                matcher.fingerprinter.config = adaptive
                results = matcher.match_test_audio(test_file)
                # 还原默认配置，避免影响后续匹配
                matcher.config = FingerprintConfig()
                matcher.fingerprinter.config = matcher.config
            except Exception as e:
                logger.debug(f"[MusicAlign] 自适应阈值重试失败: {e}")
        for r in results:
            offset_s = max(0.0, r.offset_in_test_frames) * \
                matcher.fingerprinter.config.hop_length / matcher.fingerprinter.config.sr
            # offset_in_test_frames = offset_ref - offset_query（帧）
            # 录音是参考片段时，该值即"录音起点在参考中的时间"近似
            return {
                "ref_file": r.ref_file,
                "offset_in_ref_s": offset_s,
                "hash_count": r.hash_matches,
                "confidence": r.confidence,
            }
        return None

    def _fp_locate_single(self, test_file: str, ref_file: str) -> Optional[Dict]:
        """对单个参考文件做指纹定位（scratch 库，不动全局库）。

        用于：同名候选存在但不在平台指纹库（如用户随任务上传的参考）。
        """
        try:
            from reference_matcher import ReferenceMatcher, FingerprintConfig
            if self._scratch_matcher is None:
                self._scratch_matcher = ReferenceMatcher(config=FingerprintConfig())
            self._scratch_matcher.database.clear()
            self._scratch_matcher.add_single_reference(
                ref_id="scratch", audio_path=ref_file)
            results = self._scratch_matcher.match_test_audio(test_file)
            for r in results:
                offset_s = max(0.0, r.offset_in_test_frames) * \
                    self._scratch_matcher.fingerprinter.config.hop_length / \
                    self._scratch_matcher.fingerprinter.config.sr
                return {
                    "ref_file": ref_file,
                    "offset_in_ref_s": offset_s,
                    "hash_count": r.hash_matches,
                    "confidence": r.confidence,
                }
        except Exception as e:
            logger.debug(f"[MusicAlign] scratch 指纹定位失败 {os.path.basename(ref_file)}: {e}")
        return None

    # ---------- 裁剪 + GCC-PHAT 精对齐 ----------

    @staticmethod
    def _gcc_phat_lag(ref_y, deg_y, sr, max_lag_s):
        """GCC-PHAT 互相关求样本级 lag。

        返回值符号约定（2026-12-12 合成信号实测确认）：
        lag>0 = deg 中信号早于 ref 出现（deg 是 ref 的前置截取）；
        lag<0 = deg 中信号晚于 ref 出现。

        2026-12-08 评审修复：原实现只做普通互相关（fftconvolve），没有 PHAT
        加权——现场录音有混响/信道染色时，幅度大的反射峰会盖过真实对齐峰。
        现按标准 GCC-PHAT：互相关谱除以自身幅度谱（白化），只保留相位信息，
        对幅度失真鲁棒（宽带音乐信号实测 ±300ms 内全部命中，混响+信道染色
        条件下误差 <2ms）。quality 仍用未白化互相关峰/自相关峰（物理相似度
        量纲，保证既有相似度阈值不漂移）。
        """
        from scipy.fft import rfft, irfft, rfftfreq
        n = min(len(ref_y), len(deg_y))
        if n < sr:  # 不足 1s 无意义
            return 0, 0.0
        a, b = ref_y[:n], deg_y[:n]
        # 频域互相关 + PHAT 白化
        nfft = 1 << (2 * n - 1).bit_length()
        A, B = rfft(a, nfft), rfft(b, nfft)
        cross_spec = A * np.conj(B)
        magnitude = np.abs(cross_spec)
        phat = cross_spec / (magnitude + 1e-10)   # PHAT：白化，只留相位
        c_full = irfft(phat, nfft)
        # irfft 产物为循环互相关，正 lag 在 [0, n)，负 lag 在 [nfft-n+1, nfft)
        lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
        cc = np.concatenate([c_full[:n], c_full[nfft - n + 1:]])
        max_lag = int(max_lag_s * sr)
        mask = np.abs(lags) <= max_lag
        ci = np.where(mask)[0]
        peak = ci[np.argmax(np.abs(cc[ci]))]
        lag = int(lags[peak])
        # 对齐质量：未白化互相关峰 / 参考能量（与原实现同口径，保证既有阈值不漂移）
        from scipy.signal import fftconvolve
        c_raw = fftconvolve(a, b[::-1], mode='full')
        lags_raw = np.arange(-n + 1, n)
        idx = np.searchsorted(lags_raw, lag)
        peak_raw = float(abs(c_raw[idx])) if 0 <= idx < len(c_raw) else 0.0
        auto = float(np.dot(a, a))
        quality = peak_raw / auto if auto > 0 else 0.0
        return lag, quality

    def _trim_align(self, test_file: str, ref_file: str,
                    offset_in_ref_s: float,
                    fp_hash: int = 0) -> Optional[Tuple[str, float]]:
        """按指纹偏移裁剪参考窗，GCC-PHAT 精对齐后产出到缓存目录。

        fp_hash: 指纹匹配 hash 数（0 表示非指纹定位，如滑窗兜底）。
        强指纹时相似度门槛放宽（深损伤会真实压低逐样本相关性）。

        Returns: (对齐后的参考 wav 路径, 逐样本余弦相似度)；失败返回 None。
        相似度是对齐正确性的最终验证——纯噪声的指纹假匹配在此被拒绝。
        """
        import librosa
        import soundfile as sf

        test_sr = sf.info(test_file).samplerate
        test_dur = sf.info(test_file).duration
        ref_dur = sf.info(ref_file).duration

        # 缓存键：参考(路径,mtime,size) + 被测(路径,mtime,size) + 偏移档
        def _fkey(p):
            st = os.stat(p)
            return f"{os.path.splitext(os.path.basename(p))[0]}_{int(st.st_mtime)}_{st.st_size}"
        cache_key = (f"{_fkey(ref_file)}__{_fkey(test_file)}"
                     f"_o{int(offset_in_ref_s * 10)}")
        out = _ALIGN_CACHE_DIR / f"{cache_key}.wav"
        meta_out = out.with_suffix(".meta.json")
        if out.exists() and meta_out.exists():
            import json
            try:
                return str(out), float(json.load(open(meta_out))["sim"])
            except Exception:
                pass

        # 参考裁剪窗：指纹定位的起点前后各留余量（帧级定位误差 ~0.1s + 演唱速度差）
        win_start = max(0.0, offset_in_ref_s - TRIM_MARGIN_S)
        win_end = min(ref_dur, offset_in_ref_s + test_dur + TRIM_MARGIN_S)
        if win_end - win_start < 2.0:
            return None

        # 16k mono 上做精对齐
        SR = 16000
        ry, _ = librosa.load(ref_file, sr=SR, mono=True,
                             offset=win_start, duration=win_end - win_start)
        dy, _ = librosa.load(test_file, sr=SR, mono=True)
        lag, gcc_q = self._gcc_phat_lag(ry, dy, SR, ALIGN_MAX_LAG_S)

        # lag 的符号（2026-12-12 经合成信号实测修正，与 smoke_test L0.6 断言互为锚点）：
        # lag>0 表示 dy 中信号早于 ry 出现（录音起点比当前参考窗更靠前）
        # → 参考窗右移 +lag 补偿；dy 滞后时 lag 为负，窗口左移。
        # 注意：旧注释的符号方向写反了，实现与补偿逻辑一直是对的。
        trim_start = win_start + lag / SR
        trim_start = max(0.0, min(trim_start, ref_dur - 0.5))
        need = test_dur
        if trim_start + need > ref_dur:
            need = max(1.0, ref_dur - trim_start)

        # 以被测采样率输出，天然完成采样率对齐（取代 _match_sr 的作用）
        ref_full, _ = librosa.load(ref_file, sr=test_sr, mono=True)
        s0 = int(trim_start * test_sr)
        s1 = min(len(ref_full), s0 + int(need * test_sr))
        seg = ref_full[s0:s1]
        if len(seg) < int(0.5 * test_sr):
            return None

        # 对齐正确性验证：产物 vs 被测 的逐样本余弦（现场麦克风有信道染色，
        # 门槛不能太高；纯噪声随机碰撞通常 <0.1）
        dy_full, _ = librosa.load(test_file, sr=test_sr, mono=True)
        m = min(len(seg), len(dy_full))
        a = seg[:m] / (np.linalg.norm(seg[:m]) + 1e-9)
        b = dy_full[:m] / (np.linalg.norm(dy_full[:m]) + 1e-9)
        sim = float(np.dot(a, b))
        sim_min = (ALIGN_SIM_MIN_STRONG if fp_hash >= ALIGN_HASH_STRONG
                   else ALIGN_SIM_MIN)
        if sim < sim_min:
            logger.info(f"[MusicAlign] 对齐相似度不足 sim={sim:.3f} "
                        f"< {sim_min}（指纹hash={fp_hash}），视为假匹配拒绝")
            return None

        _ALIGN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        sf.write(out, seg, test_sr)
        import json
        json.dump({"sim": sim, "gcc_q": gcc_q}, open(meta_out, "w"))
        logger.info(f"[MusicAlign] 参考对齐落盘: {os.path.basename(ref_file)} "
                    f"@{trim_start:.2f}s sim={sim:.3f} → {os.path.basename(out)}")
        return str(out), sim

    # ---------- 主入口 ----------

    def resolve(self, test_file: str) -> Optional[RefPlan]:
        """解析被测文件的参考计划（缓存）。全参考指标共享同一结果。"""
        key = os.path.abspath(test_file)
        if key in self._cache:
            return self._cache[key]
        plan = self._resolve_uncached(test_file)
        self._cache[key] = plan
        return plan

    def _resolve_uncached(self, test_file: str) -> Optional[RefPlan]:
        import soundfile as sf

        same_name = self._find_same_name(test_file)
        fp = self._fp_locate(test_file)

        try:
            test_dur = sf.info(test_file).duration
        except Exception:
            test_dur = 0.0

        # --- 决策矩阵 ---
        # 1) 同名 + 指纹命中同一文件 → 双保险，用指纹偏移裁剪对齐
        if same_name and fp and os.path.abspath(fp["ref_file"]) == os.path.abspath(same_name):
            aligned = self._trim_align(test_file, same_name, fp["offset_in_ref_s"], fp.get("hash_count", 0))
            if aligned:
                path, sim = aligned
                return RefPlan(path, same_name, "same_name_aligned",
                               fp["offset_in_ref_s"], sim)

        # 2) 同名存在但指纹未确认（可能未注册/库空）
        if same_name and not fp:
            ref_dur = sf.info(same_name).duration
            if abs(ref_dur - test_dur) <= FULLTRACK_TOL_S:
                # 整曲同源：维持现状直用（M3 同源场景不回归）
                return RefPlan(same_name, same_name, "same_name_raw", 0.0, 1.0)
            # 参考更长 → scratch 单文件指纹定位
            fp2 = self._fp_locate_single(test_file, same_name)
            if fp2:
                aligned = self._trim_align(test_file, same_name, fp2["offset_in_ref_s"], fp2.get("hash_count", 0))
                if aligned:
                    path, sim = aligned
                    return RefPlan(path, same_name, "same_name_aligned",
                                   fp2["offset_in_ref_s"], sim)
            else:
                # scratch 指纹也失败 → 滑窗互相关全程扫（参考从头滑到尾找最佳窗）
                aligned = self._slide_align(test_file, same_name)
                if aligned:
                    return aligned
            # 定位全失败但参考确实存在：整曲直用 + 警告（分数偏低也比 None 有参考价值，
            # 用户可通过结果表的对齐质量列识别）
            logger.warning(f"[MusicAlign] {os.path.basename(test_file)} 参考定位失败，"
                           f"整曲直用（分数可能系统性偏低）")
            return RefPlan(same_name, same_name, "same_name_raw", 0.0, 0.0)

        # 3) 无同名、指纹命中 → 内容匹配（改名场景的主路径）
        if not same_name and fp:
            aligned = self._trim_align(test_file, fp["ref_file"], fp["offset_in_ref_s"], fp.get("hash_count", 0))
            if aligned:
                path, sim = aligned
                return RefPlan(path, fp["ref_file"], "fingerprint_aligned",
                               fp["offset_in_ref_s"], sim)
            # 相似度不足被拒：假匹配，不回退（错误参考比无参考更糟）
            logger.info(f"[MusicAlign] {os.path.basename(test_file)} 指纹候选 "
                        f"未通过相似度验证，判为无参考")
            return None

        # 4) 同名与指纹命中不同文件 → 以指纹为准（内容验证强于文件名）
        if same_name and fp:
            logger.warning(f"[MusicAlign] {os.path.basename(test_file)} 同名参考 "
                           f"{os.path.basename(same_name)} 与指纹命中 "
                           f"{os.path.basename(fp['ref_file'])} 不一致，以指纹为准")
            aligned = self._trim_align(test_file, fp["ref_file"], fp["offset_in_ref_s"], fp.get("hash_count", 0))
            if aligned:
                path, sim = aligned
                return RefPlan(path, fp["ref_file"], "fingerprint_aligned",
                               fp["offset_in_ref_s"], sim)
            return None

        # 5) 都没有 → 无参考
        logger.info(f"[MusicAlign] {os.path.basename(test_file)} 未找到任何参考")
        return None

    def _slide_align(self, test_file: str, ref_file: str) -> Optional[RefPlan]:
        """指纹失败后的兜底：参考全程滑窗互相关，找与被测最匹配的窗。"""
        import librosa
        import soundfile as sf
        SR = 16000
        try:
            ry, _ = librosa.load(ref_file, sr=SR, mono=True)
            dy, _ = librosa.load(test_file, sr=SR, mono=True)
        except Exception as e:
            logger.warning(f"[MusicAlign] 滑窗对齐加载失败: {e}")
            return None
        if len(dy) >= len(ry):
            return None
        # 粗扫（hop=1s）找最优起点，再在该点邻域 GCC-PHAT 精对齐
        best_q, best_off = 0.0, 0.0
        hop = SR
        for off in range(0, max(1, len(ry) - len(dy) + 1), hop):
            win = ry[off:off + len(dy)]
            if len(win) < len(dy):
                break
            q = float(np.dot(win, dy) / (np.linalg.norm(win) * np.linalg.norm(dy) + 1e-12))
            if q > best_q:
                best_q, best_off = q, off / SR
        if best_q < 0.3:
            logger.info(f"[MusicAlign] 滑窗对齐质量不足 q={best_q:.3f}，放弃")
            return None
        logger.info(f"[MusicAlign] 滑窗粗定位 @{best_off:.2f}s q={best_q:.3f}，精对齐中")
        aligned = self._trim_align(test_file, ref_file, best_off)
        if aligned:
            path, sim = aligned
            return RefPlan(path, ref_file, "same_name_aligned", best_off, sim)
        return None
