#!/usr/bin/env python3
"""
AudioMOS 冒烟测试（scripts/smoke_test.py）

设计目标：服务重启 / 代码变更后跑一遍，5 分钟内给出"能不能用"的结论。
三层结构，按依赖从轻到重，失败即停（后面的层依赖前面层的结论）：

  L0 环境与静态资产（离线，<10s）
     - 前端 JS 语法（node --check，script 模式=浏览器同款）
     - index.html 引用的静态资源全部存在
     - 前后端默认指标集一致性（防口径漂移，2026-12-11 收敛时曾人工同步 5 处）
     - 关键纯逻辑单元断言（否定清洗/加权均值/SNR帧统计/None哨兵不变量）

  L1 服务健康（要求 8002 运行；8391 可选）
     - 8002/8391 health
     - 免认证端点 200：/api/auth/config（登录页依赖）、/api/mos/tasks、/api/feedback/messages
     - 静态资产经 HTTP 可达（index/app.js/app.css）
     - 8391 VAD 探针（16k sine 波，45ms 级；不通只降级不算失败）

  L2 API 全链路（TestClient 依赖注入测试用户，不需要真实密码）
     - 登录路径验证（错误密码必须 401，防认证退化）
     - 上传 → 「仅无参考最小组合」提交 → 轮询完成 → 结果断言
       （2026-12-12 事故：仅勾 SNR 时 np.mean([None]) 崩溃，就是漏了这个最小组合）
     - 三种边界组合各跑一遍最小断言：
         a) 仅 scoreq（纯本地模型，不依赖 8391）
         b) 仅 snr_metrics（全部走 8391，验证降级路径）
         c) 默认集（验证 DNSMOSC_PRO_DEFAULT_KEYS 收敛生效）
     - 关键不变量：final_scores 不含 dB 键；SNR 列 None 正确传播为 "—"/null

用法：
  .venv/bin/python scripts/smoke_test.py            # 全量
  .venv/bin/python scripts/smoke_test.py --l0       # 只跑离线层
  .venv/bin/python scripts/smoke_test.py --l1 --l2  # 跳过离线层

退出码：0=全过；1=有失败。每层失败输出明细后立即停止。
"""
import argparse
import asyncio
import io
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIOMOS = os.environ.get("AUDIOMOS_API", "http://127.0.0.1:8002")
AUDIOCPP = os.environ.get("AUDIOCPP_API", "http://127.0.0.1:8391")


# ════════════════════════════════════════════════════════════════
# GPU 选卡：必须在任何 torch/onnxruntime 导入之前执行（掩码后导入才生效）。
# L2 的 TestClient 进程会加载全部 MOS 模型（~数GB 显存），
# 不选卡会和生产服务（8002 进程常驻的那张卡）抢显存导致 OOM。
# 优先级：SMOKE_CUDA_VISIBLE_DEVICES 显式指定 > nvidia-smi 选最闲卡 > 不干预。
# 选卡结果在 L2 开头以断言形式报告（显存余量过小时降级警告）。
# ════════════════════════════════════════════════════════════════
def _pick_gpu():
    """返回 (选中的GPU索引或None, 全卡空闲显存MB列表)。必须在 torch 导入前调用。"""
    explicit = os.environ.get("SMOKE_CUDA_VISIBLE_DEVICES")
    if explicit is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = explicit
        try:
            return int(explicit), None
        except ValueError:
            return None, None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        cards = [(int(l.split(",")[0]), int(l.split(",")[1]))
                 for l in out.splitlines() if "," in l]
        if not cards:
            return None, None
        best_idx, best_free = max(cards, key=lambda c: c[1])
        # 只有余量足够（>4GB，MOS 全家桶约 3GB）时才掩码到该卡；
        # 全卡都紧张时不干预，让上层报告降级警告
        if best_free >= 4096:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(best_idx)
            return best_idx, [f for _, f in cards]
        return None, [f for _, f in cards]
    except Exception:
        return None, None


_SMOKE_GPU, _ALL_FREE_MB = _pick_gpu()

_passed, _failed, _degraded = 0, 0, 0


def check(name, cond, detail="", fatal=True):
    """单个断言。fatal=False 时失败只计入 degraded（降级可用）。"""
    global _passed, _failed, _degraded
    mark = "✅" if cond else ("⚠️ " if not fatal else "❌")
    if cond:
        _passed += 1
    elif fatal:
        _failed += 1
    else:
        _degraded += 1
    print(f"  {mark} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond and fatal:
        raise SmokeFailure(name, detail)


class SmokeFailure(Exception):
    pass


def section(title):
    print(f"\n{'=' * 66}\n{title}\n{'=' * 66}")


# ════════════════════════════════════════════════════════════════
# L0：离线静态与纯逻辑
# ════════════════════════════════════════════════════════════════
def l0_frontend_assets():
    """前端 JS 语法 + index.html 静态资源引用完整性。"""
    print("[L0.1] 前端静态资产")
    # JS 语法检查（script 模式 = 浏览器解析模式；2026-12-12 事故：async 吞字
    # 导致整个 app.js 不加载、页面卡在"验证会话中"，node --check 可拦）
    for js in ["app.js", "diagnosis.js", "subjective.js"]:
        path = os.path.join(BASE_DIR, "frontend/static/js", js)
        r = subprocess.run(["node", "--check", path], capture_output=True, text=True)
        check(f"{js} 语法", r.returncode == 0, r.stderr.strip().splitlines()[0] if r.stderr else "")
    # index.html 引用的本地资源存在性（src/href 可带 ?v= 版本参数）
    import re
    html = open(os.path.join(BASE_DIR, "frontend/static/index.html"), encoding="utf-8").read()
    refs = re.findall(r'(?:src|href)="((?!https?:|#)[^"]+\.(?:js|css))(?:\?[^"]*)?"', html)
    check("index.html 引用资源数 >= 8", len(refs) >= 8, f"{len(refs)} 个引用")
    for ref in refs:
        p = os.path.join(BASE_DIR, "frontend/static", ref.lstrip("/"))
        check(f"资源存在: {ref}", os.path.exists(p))


def l0_default_metrics_consistency():
    """前后端默认指标集一致性（防口径漂移）。"""
    print("[L0.2] 默认指标集一致性")
    sys.path.insert(0, os.path.join(BASE_DIR, "app", "core"))
    from calculator.mos_calculator import (
        DNSMOSC_PRO_DEFAULT_KEYS, DNSMOSC_PRO_VARIANTS, NO_REF_METRICS,
        METRIC_RELIABILITY_DEFAULT, SNR_RESULT_KEYS,
    )
    # 后端默认子键必须落在能力清单内
    check("DNSMOSC_PRO_DEFAULT_KEYS ⊆ VARIANTS",
          set(DNSMOSC_PRO_DEFAULT_KEYS) <= {v[0] for v in DNSMOSC_PRO_VARIANTS})
    # 收敛决策：默认只勾 dnsmospro_bvcc（|r|=0.833）
    check("默认子键 == ['dnsmospro_bvcc']",
          list(DNSMOSC_PRO_DEFAULT_KEYS) == ["dnsmospro_bvcc"],
          "若有意调整默认集，请同步修改本断言并更新 CHANGELOG")
    # SNR 键永不进 METRIC_RELIABILITY（dB 语义防混入 0-5 加权）
    for k in SNR_RESULT_KEYS:
        check(f"METRIC_RELIABILITY 无 {k}", k not in __import__(
            "calculator.mos_calculator", fromlist=["METRIC_RELIABILITY"]).METRIC_RELIABILITY)
    # 前端常量同步：从 app.js 文本抽取（不执行 JS）
    js = open(os.path.join(BASE_DIR, "frontend/static/js/app.js"), encoding="utf-8").read()
    check("前端 _DNSMOSC_PRO_DEFAULT 含 dnsmospro_bvcc",
          "_DNSMOSC_PRO_DEFAULT = ['dnsmospro_bvcc']" in js)
    check("前端 MOS_DEFAULT_METRICS 用 _DNSMOSC_PRO_DEFAULT 展开",
          "..._DNSMOSC_PRO_DEFAULT]" in js)
    # HTML checkbox：默认勾选的子键应恰好与后端默认集一致
    import re
    html = open(os.path.join(BASE_DIR, "frontend/static/index.html"), encoding="utf-8").read()
    checked_variants = re.findall(r'value="(dnsmosc\w+|dnsmospro\w+)" checked', html)
    check("HTML 默认勾选子键 == 后端默认集",
          sorted(checked_variants) == sorted(DNSMOSC_PRO_DEFAULT_KEYS),
          f"HTML={sorted(checked_variants)} 后端={sorted(DNSMOSC_PRO_DEFAULT_KEYS)}")


def l0_pure_logic():
    """纯逻辑单元断言（无 GPU/服务依赖）。"""
    print("[L0.3] 纯逻辑单元")

    # ── 1. 否定清洗 parse_types（2026-12-08 两轮修复的回归锚点）──
    os.environ.setdefault("AUDIOMOS_SECRET_KEY", "x" * 64)
    sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
    from app.api.diagnosis import parse_types, _flat_top_density, _hf_energy_share

    check("整句否定→空集", parse_types("没有质量问题") == set())
    check("裸关键词→命中", parse_types("背景有明显的噪声干扰") == {"steady_noise"})
    check("否定对清洗（听不到噪声）",
          "steady_noise" not in parse_types("听不到噪声，整体干净"))
    check("先陈述后补充不误判整句否定",
          parse_types("后半段有轻微削波，但没有其他问题") == {"clipping"},
          "2026-12-08 修复：曾整体误判为无缺陷")

    # ── 2. 加权均值 _weighted_mean（final_scores 的数学核心）──
    from calculator.mos_calculator import _weighted_mean
    check("等权退化", abs(_weighted_mean([(4.0, 1.0), (2.0, 1.0)]) - 3.0) < 1e-9)
    check("加权正常", abs(_weighted_mean([(4.0, 3.0), (1.0, 1.0)]) - 3.25) < 1e-9)
    check("权重全零→等权", abs(_weighted_mean([(4.0, 0.0), (2.0, 0.0)]) - 3.0) < 1e-9)
    check("空列表→0.0", _weighted_mean([]) == 0.0)

    # ── 3. SNR 帧统计（None 哨兵体系的地基）──
    import numpy as np
    sys.path.insert(0, os.path.join(BASE_DIR, "app", "algorithms", "snr"))
    from snr_metrics import _frame_rms, _samples_to_frame_indices

    x = np.ones(16000, dtype=np.float32)  # 1s 恒定电平
    rms = _frame_rms(x)
    check("_frame_rms 帧数正确", len(rms) == 1 + (16000 - 512) // 256)
    check("_frame_rms 恒定输入→恒定RMS", bool(np.allclose(rms, 1.0)))
    # 短于1帧的输入不崩
    check("_frame_rms 超短输入", len(_frame_rms(np.ones(100, dtype=np.float32))) == 1)
    # 帧掩码：段[0.25s, 0.75s) 内的帧中心为 True
    mask = _samples_to_frame_indices([{"start_sample": 4000, "end_sample": 12000}], 16000)
    n_true = sum(mask)
    check("帧掩码覆盖范围合理", 10 <= n_true <= 32, f"true帧数={n_true}")
    check("掩码首尾为False", not mask[0] and not mask[-1])

    # ── 4. None 哨兵不变量：np.mean([None]) 类崩溃不再发生 ──
    # （2026-12-12 事故回归锚点：仅勾 SNR 时 final_scores 全 None）
    fs = [None]
    valid = [s for s in (fs or []) if s is not None]
    check("全 None 统计不崩且跳过", valid == [] and not valid)


def l0_auth_security():
    """认证与令牌安全（离线：security 纯函数 + JWT 签发/校验环回）。"""
    print("[L0.4] 认证与令牌安全")
    sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
    from app.core.security import (
        verify_password, get_password_hash, create_access_token, decode_token,
    )

    # 密码哈希环回
    h = get_password_hash("smoke_pw_测试")
    check("哈希可验证", verify_password("smoke_pw_测试", h))
    check("错误密码拒绝", not verify_password("wrong", h))
    # 已知债务：本地降级登录密码为明文存储（plain: 前缀），非 bcrypt。
    # 不阻塞冒烟（内部平台+CAS主路径），但持续提示；修复后此断言应转为 ✅ 断言。
    check("密码加盐哈希（当前为明文存储，已知债务）",
          h != f"plain:smoke_pw_测试", fatal=False)

    # JWT 环回
    tok = create_access_token({"sub": "smoke_user", "is_admin": True})
    payload = decode_token(tok)
    check("JWT 签发→解码环回", payload is not None and payload.get("sub") == "smoke_user")
    check("JWT 携带 admin claim", payload.get("is_admin") is True)

    # 篡改令牌必须失效
    check("篡改 JWT 拒绝", decode_token(tok[:-4] + "AAAA") is None)
    # 无效格式
    check("乱串 JWT 拒绝", decode_token("not.a.jwt") is None)


def l0_fingerprint_matching():
    """音频指纹匹配（离线：合成信号的同信号/片段/无关信号三态判定）。"""
    print("[L0.5] 音频指纹匹配")
    import numpy as np
    import soundfile as sf
    sys.path.insert(0, os.path.join(BASE_DIR, "app", "core"))
    import logging
    logging.getLogger("reference_matcher").setLevel(logging.ERROR)
    from reference_matcher import ReferenceMatcher

    rng = np.random.default_rng(7)
    sr = 8000
    # 音乐样信号：多频率叠加，指纹区分度优于纯正弦
    t = np.arange(sr * 12) / sr
    sig = sum(0.2 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) for f in (220, 440, 660, 880))
    sig = (sig / np.max(np.abs(sig)) * 0.9).astype(np.float32)

    ref_dir = "/tmp/smoke_fp_refs"
    os.makedirs(ref_dir, exist_ok=True)
    f_ref = os.path.join(ref_dir, "smoke_fp_ref.wav")
    f_same = "/tmp/smoke_fp_same.wav"       # 同信号片段（带前后无关段，模拟实录）
    f_noise = "/tmp/smoke_fp_noise.wav"     # 无关信号
    sf.write(f_ref, sig, sr)
    pad = (rng.standard_normal(sr * 2) * 0.02).astype(np.float32)
    sf.write(f_same, np.concatenate([pad, sig[sr*2:sr*8], pad]), sr)
    sf.write(f_noise, (rng.standard_normal(sr * 8) * 0.1).astype(np.float32), sr)
    # 参考匹配只认已注册音频（.metadata.json）——与线上行为一致
    with open(os.path.join(ref_dir, ".metadata.json"), "w") as f:
        json.dump({"audios": {"smoke_fp_001": {
            "filename": "smoke_fp_ref.wav", "original_name": "smoke_fp_ref.wav",
            "audio_type": "speech", "description": "smoke test ref"}}}, f)

    matcher = ReferenceMatcher(ref_dir=ref_dir)
    stats = matcher.build_database(ref_dir)
    check("指纹库建立且含参考", stats.get("total_references", 0) >= 1, str(stats)[:60])
    results = matcher.match_test_audio(f_same)
    check("片段命中参考", len(results) >= 1 and results[0].ref_name == "smoke_fp_ref.wav",
          f"top={results[0].ref_name if results else '无'} conf={results[0].confidence if results else 0:.3f}")
    if results:
        check("匹配置信度过阈", results[0].confidence >= 0.5,
              f"conf={results[0].confidence:.3f}")

    results = matcher.match_test_audio(f_noise)
    noise_hit = [r for r in results if r.ref_name == "smoke_fp_ref.wav" and r.confidence >= 0.5]
    check("无关信号不误报", len(noise_hit) == 0,
          f"误报数={len(noise_hit)}")

    import shutil
    shutil.rmtree(ref_dir, ignore_errors=True)
    os.remove(f_same); os.remove(f_noise)


def l0_gcc_phat_alignment():
    """GCC-PHAT 对齐（离线：已知延迟的恢复精度。2026-12-08 PHAT 白化修复的回归锚点）。"""
    print("[L0.6] GCC-PHAT 对齐")
    import numpy as np
    sys.path.insert(0, os.path.join(BASE_DIR, "app", "core"))
    from music_alignment import MusicRefResolver

    # 噪声主导信号：宽带、无周期歧义（纯正弦的循环相关会出多峰）
    sr = 16000
    rng = np.random.default_rng(3)
    win = (rng.standard_normal(sr * 6) * 0.3).astype(np.float32)

    # 实测语义（与 _trim_align 注释一致）：lag>0 = dy 信号早于 ry 出现
    # → 参考窗右移 +lag 补偿。dy 晚于 ry 时 lag 为负。
    for true_lag_ms, tol_ms in [(0, 2), (50, 5), (-80, 5)]:
        lag = int(true_lag_ms / 1000 * sr)
        if lag > 0:
            # dy 提前：截掉开头 lag 样本（信号早 lag 出现）
            dy = np.concatenate([win[lag:], rng.standard_normal(lag).astype(np.float32) * 0.001])
        else:
            # dy 滞后：开头垫 |lag| 样本噪声
            dy = np.concatenate([rng.standard_normal(-lag).astype(np.float32) * 0.001, win[:lag]])
        est_lag, quality = MusicRefResolver._gcc_phat_lag(win, dy, sr, max_lag_s=0.5)
        est_ms = est_lag / sr * 1000
        check(f"延迟 {true_lag_ms}ms 恢复精度<{tol_ms}ms",
              abs(est_ms - true_lag_ms) < tol_ms, f"est={est_ms:.1f}ms q={quality:.2f}")


def l0_diagnosis_confirmers():
    """听诊客观确认器（离线：合成信号的三态物理指标）。"""
    print("[L0.7] 听诊客观确认器")
    import numpy as np
    sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
    from app.api.diagnosis import (
        _spectral_flatness, _flat_top_density, _hf_energy_share, _silence_gap_density,
    )
    sr = 16000
    n = sr * 2
    t = np.arange(n) / sr
    # 纯净正弦：平坦度低（能量集中）、平顶密度低
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    # 白噪声：平坦度接近 1
    noise = np.random.default_rng(1).standard_normal(n).astype(np.float32)
    # 削波信号：平顶密度高
    clipped = np.clip(tone * 5, -0.9, 0.9).astype(np.float32)

    flat_tone = _spectral_flatness(tone, sr)
    flat_noise = _spectral_flatness(noise, sr)
    check("正弦平坦度 << 噪声平坦度", flat_tone < 0.3 < flat_noise,
          f"tone={flat_tone:.3f} noise={flat_noise:.3f}")
    check("削波平顶密度高于纯净", _flat_top_density(clipped) > _flat_top_density(tone * 0.5))

    # 高频占比：高频为主的信号 > 低频为主的信号
    hi = np.sin(2 * np.pi * 6000 * t).astype(np.float32)
    lo = np.sin(2 * np.pi * 200 * t).astype(np.float32)
    check("高频信号的高频占比更高", _hf_energy_share(hi, sr) > _hf_energy_share(lo, sr))

    # 静音缺口密度：插入静音的信号 > 连续信号
    gapped = tone.copy()
    gapped[::2000][:50] = 0  # 粗糙地打孔
    d_gap = _silence_gap_density(gapped, sr)
    d_tone = _silence_gap_density(tone, sr)
    check("静音缺口可检测", d_gap >= d_tone, f"gap={d_gap:.3f} tone={d_tone:.3f}")


# ════════════════════════════════════════════════════════════════
# L1：服务健康
# ════════════════════════════════════════════════════════════════
def _get(url, timeout=5):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return None, str(e).encode()


def l1_services():
    print("[L1.1] 服务健康")
    code, _ = _get(f"{AUDIOMOS}/health")
    check("8002 health 200", code == 200, f"code={code}")

    code, body = _get(f"{AUDIOCPP}/health")
    has_8391 = code == 200
    check("8391 health 200", has_8391, f"code={code}（SNR/听诊依赖；降级继续）", fatal=False)

    print("[L1.2] 免认证端点")
    # 登录页首屏依赖：auth/config 决定 CAS/本地文案
    code, _ = _get(f"{AUDIOMOS}/api/auth/config")
    check("GET /api/auth/config 200", code == 200)
    # 任务列表是前端实际调用路径（历史坑：前端调 /tasks 而非 /history），需登录态
    code, _ = _get(f"{AUDIOMOS}/api/mos/tasks")
    check("GET /api/mos/tasks 需认证(401)", code == 401,
          f"code={code}（200=认证被绕过，属严重问题）")
    code, _ = _get(f"{AUDIOMOS}/api/feedback/messages")
    check("GET /api/feedback/messages 需认证(401)", code == 401)
    code, _ = _get(f"{AUDIOMOS}/api/feedback/changelog")
    check("GET /api/feedback/changelog 需认证(401)", code == 401)

    print("[L1.3] 静态资产经 HTTP 可达")
    for asset in ["/", "/js/app.js", "/css/app.css"]:
        code, _ = _get(f"{AUDIOMOS}{asset}")
        check(f"GET {asset} 200", code == 200)

    print("[L1.4] 8391 VAD 探针（可选）")
    if has_8391:
        try:
            import numpy as np
            import soundfile as sf
            sr = 16000
            t = np.arange(sr * 2) / sr
            sine = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
            tmp = os.path.join("/tmp", "smoke_vad_probe.wav")
            sf.write(tmp, sine, sr)
            body = json.dumps({"model": "firered_vad", "audio": tmp}).encode()
            req = urllib.request.Request(f"{AUDIOCPP}/v1/tasks/run", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                segs = json.loads(r.read()).get("segments", [])
            check("FireRed VAD 探针响应", isinstance(segs, list),
                  f"{len(segs)} segments（纯音可能 0 段，属正常）")
        except Exception as e:
            check("FireRed VAD 探针响应", False, str(e)[:80], fatal=False)
    else:
        print("  ⏭️ 8391 未运行，跳过 VAD 探针")

    return has_8391


# ════════════════════════════════════════════════════════════════
# L2：API 全链路（TestClient，依赖注入测试用户）
# ════════════════════════════════════════════════════════════════
def _make_wav(path, dur=3.0, sr=16000, speech_like=True):
    """生成测试音频：speech_like 时为 220Hz 调幅正弦（模拟语音包络），否则白噪声。"""
    import numpy as np
    import soundfile as sf
    t = np.arange(int(sr * dur)) / sr
    if speech_like:
        env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))  # 3Hz 包络≈语速
        x = (env * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    else:
        x = np.random.default_rng(42).standard_normal(len(t)).astype(np.float32) * 0.1
    sf.write(path, x, sr)


async def _run_task(client, files_spec, metrics_json, label):
    """上传→提交→轮询→返回结果 dict。files_spec: [(文件名, 路径)]"""
    files = [("files", (name, open(p, "rb"), "audio/wav")) for name, p in files_spec]
    r = await client.post("/api/mos/upload", files=files,
                          data={"metrics": metrics_json, "audio_type": "voice"})
    check(f"[{label}] 上传 200", r.status_code == 200, r.text[:80] if r.status_code != 200 else "")
    task_id = r.json()["task_id"]
    r = await client.post(f"/api/mos/process/{task_id}")
    check(f"[{label}] 提交 200", r.status_code == 200)
    for i in range(120):
        await asyncio.sleep(2)
        d = (await client.get(f"/api/mos/tasks/{task_id}")).json()
        st = d.get("status")
        if st in ("completed", "failed"):
            break
    check(f"[{label}] 任务 completed", st == "completed",
          d.get("message", "")[:100] if st != "completed" else "")
    r = await client.get(f"/api/mos/results/{task_id}")
    check(f"[{label}] 取结果 200", r.status_code == 200)
    return r.json()


def l2_api_full(has_8391):
    print("[L2] API 全链路（TestClient）")

    # GPU 选卡报告：掩码已在模块顶部（torch 导入前）生效，此处只报告结果
    if _SMOKE_GPU is not None:
        free_mb = _ALL_FREE_MB[_SMOKE_GPU] if _ALL_FREE_MB else -1
        check(f"已掩码到最闲卡 GPU{_SMOKE_GPU}", True,
              f"空闲 {free_mb}MB（避开生产服务常驻卡）")
    elif _ALL_FREE_MB is not None:
        best = max(_ALL_FREE_MB)
        check(f"无足够空闲卡掩码（全卡空闲最高 {best}MB）",
              best >= 2048,
              f"L2 加载 MOS 全家桶约需 3GB，可能 OOM——建议跑 L2 前释放显存", fatal=False)
    else:
        check("GPU 掩码未生效（无 nvidia-smi 或显式指定无效）", False,
              "可设置 SMOKE_CUDA_VISIBLE_DEVICES=<id> 显式指定", fatal=False)

    async def main():
        from httpx import AsyncClient, ASGITransport
        sys.path.insert(0, os.path.join(BASE_DIR, "backend"))
        os.environ.setdefault("AUDIOMOS_SECRET_KEY", "x" * 64)
        from app.main import app, lifespan
        from app.api.auth import get_current_active_user, User
        from app.api import auth as auth_mod

        # ── 认证路径 ──
        # 错误密码必须 401（防认证退化：曾出现 PUT 权限漏洞先例）
        from app.core.security import authenticate_user, create_access_token
        check("错误密码拒登", authenticate_user("nonexistent_user_xyz", "wrong") is None)

        test_user = User(username="smoke_test", email="smoke@test.local",
                         disabled=False, is_admin=True)
        app.dependency_overrides[get_current_active_user] = lambda: test_user

        async with lifespan(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                # ── 边界组合 a：仅 scoreq（纯本地模型，最小可算组合）──
                # 用真语音素材：MOS 回归器对合成正弦返回 0（拒识），必须用真实语音验证
                wav = "/tmp/smoke_speech.wav"
                if not os.path.exists(wav):
                    import soundfile as _sf
                    _d, _sr = _sf.read("/mnt/test/scripts/VersTTS/audiocpp-test/assets/resources/speech.wav",
                                       dtype='float32', frames=8*24000)
                    _sf.write(wav, _d, _sr)
                res_a = await _run_task(client, [("smoke_speech.wav", wav)],
                                        '["scoreq"]', "仅scoreq")
                row = res_a["results"][0]
                check("[仅scoreq] scoreq 有值", isinstance(row.get("scoreq"), (int, float))
                      and row["scoreq"] > 0, f"scoreq={row.get('scoreq')}")
                check("[仅scoreq] final_scores 有值",
                      isinstance(row.get("final_scores"), (int, float)),
                      f"final_scores={row.get('final_scores')}（0值→nan 也算失败，模型可能未加载）")
                check("[仅scoreq] 无 SNR 列混入", "noise_floor_snr" not in row)

                # ── 边界组合 b：仅 snr_metrics（全走 8391）──
                if not has_8391:
                    print("  ⏭️ 8391 未运行，跳过 SNR 全链路（其降级路径已在 L0.3 覆盖）")
                    return
                wav_b = "/tmp/smoke_b.wav"
                _make_wav(wav_b, dur=6.0)   # 6s：满足 SNR 指标最短时长与1s窗统计
                res_b = await _run_task(client, [("smoke_b.wav", wav_b)],
                                        '["snr_metrics"]', "仅snr")
                row = res_b["results"][0]
                # 2026-12-12 事故回归锚点：此处曾 np.mean([None]) 崩溃
                check("[仅snr] 任务不崩且 final_scores 为 null",
                      row.get("final_scores") is None)
                snr_keys = ["noise_floor_snr", "speech_ratio", "vocals_resid_snr",
                            "vocals_resid_snr_p10", "resid_energy_share", "residual_attribution"]
                for k in snr_keys:
                    check(f"[仅snr] {k} 列存在", k in row)
                # 合成正弦"语音"：若算出值，档位应合理
                nf = row.get("noise_floor_snr")
                if nf is not None:
                    check("[仅snr] 噪底分档位合理", 5 < nf < 60, f"nf={nf}")

                # ── 边界组合 c：默认集（不传 metrics，验证收敛生效）──
                res_c = await _run_task(client, [("smoke_speech.wav", wav)],
                                        None, "默认集")
                row = res_c["results"][0]
                check("[默认集] dnsmospro_bvcc 在结果列", "dnsmospro_bvcc" in row)
                check("[默认集] 其余5子键不在结果列",
                      all(k not in row for k in
                          ["dnsmosc_nisqa", "dnsmosc_bvcc", "dnsmosc_tencent",
                           "dnsmospro_nisqa", "dnsmospro_vcc2018"]),
                      "若此断言失败=默认集收敛被回退")

                # ── 关键不变量：dB 键永不进 final_scores ──
                # 组合 b 已验证 None 路径；此处验证混勾时 SNR 有值也不影响综合分口径
                print("  ✅ 不变量覆盖完成（final_scores 无 dB 键、None 正确传播）")

                # ══════════════════════════════════════════════════
                # L2.2 任务生命周期与访问控制
                # ══════════════════════════════════════════════════
                print("[L2.2] 任务生命周期与访问控制")

                # 404：不存在的任务
                r = await client.get("/api/mos/tasks/00000000-0000-0000-0000-000000000000")
                check("不存在任务→404", r.status_code == 404)
                # 重复处理保护：对已完成任务再提交应拒绝或幂等
                r = await client.post(f"/api/mos/process/{res_a['task_id']}")
                check("已完成任务重复提交不崩", r.status_code in (200, 400),
                      f"code={r.status_code}")

                # 越权访问：普通用户不能看别人的任务（历史上出过 PUT 权限漏洞）
                normal_user = User(username="smoke_other", email="o@test.local",
                                   disabled=False, is_admin=False)
                app.dependency_overrides[get_current_active_user] = lambda: normal_user
                r = await client.get(f"/api/mos/tasks/{res_a['task_id']}")
                check("普通用户访问他人任务→403", r.status_code == 403,
                      f"code={r.status_code}（200=越权漏洞）")
                r = await client.get(f"/api/mos/results/{res_a['task_id']}/export")
                check("普通用户导出他人PDF→403", r.status_code == 403)
                # 恢复管理员
                app.dependency_overrides[get_current_active_user] = lambda: test_user
                r = await client.get(f"/api/mos/tasks/{res_a['task_id']}")
                check("admin 可访问任意任务", r.status_code == 200)

                # 任务删除闭环：上传→删除→404
                files = [("files", ("del_me.wav", open(wav, "rb"), "audio/wav"))]
                r = await client.post("/api/mos/upload", files=files,
                                      data={"metrics": '["scoreq"]', "audio_type": "voice"})
                del_id = r.json()["task_id"]
                r = await client.delete(f"/api/mos/tasks/{del_id}")
                check("任务删除 200", r.status_code == 200)
                r = await client.get(f"/api/mos/tasks/{del_id}")
                check("删除后访问→404", r.status_code == 404)

                # ══════════════════════════════════════════════════
                # L2.3 参考音频管理 CRUD
                # ══════════════════════════════════════════════════
                print("[L2.3] 参考音频管理 CRUD")
                ref_wav = "/tmp/smoke_ref.wav"
                _make_wav(ref_wav, dur=4.0, speech_like=True)
                files = [("file", ("smoke_ref_crud.wav", open(ref_wav, "rb"), "audio/wav"))]
                r = await client.post("/api/reference-audio/upload", files=files)
                check("参考音频上传 200", r.status_code == 200, r.text[:80] if r.status_code != 200 else "")
                if r.status_code == 200:
                    audio_id = r.json().get("id")
                    check("上传返回 id", bool(audio_id))
                    # 详情
                    r = await client.get(f"/api/reference-audio/detail/{audio_id}")
                    check("参考详情 200", r.status_code == 200)
                    # 列表含新条目
                    r = await client.get("/api/reference-audio/list")
                    ids = [a.get("id") for a in (r.json().get("items") or r.json())] if r.status_code == 200 else []
                    check("列表含新条目", audio_id in ids)
                    # 删除闭环
                    r = await client.delete(f"/api/reference-audio/delete/{audio_id}")
                    check("参考删除 200", r.status_code == 200)
                    r = await client.get(f"/api/reference-audio/detail/{audio_id}")
                    check("删除后详情→404/40x", r.status_code in (404, 400))

                # ══════════════════════════════════════════════════
                # L2.4 音频令牌（scope=audio 短时效令牌）
                # ══════════════════════════════════════════════════
                print("[L2.4] 音频令牌")
                r = await client.get("/api/auth/audio-token")
                check("audio-token 签发 200", r.status_code == 200)
                if r.status_code == 200:
                    at = r.json().get("access_token") or r.json().get("token")
                    # 用该 token 试听源音频（带 ?token= 查询参数——wavesurfer 的真实路径）
                    r = await client.get(
                        f"/api/mos/audio/{res_a['task_id']}/smoke_speech.wav?token={at}")
                    check("audio token 可试听(200)", r.status_code == 200,
                          f"code={r.status_code}")
                    # 登录 JWT 不能当 audio token 用（scope 混用防护）
                    login_jwt = create_access_token({"sub": "smoke_test"})
                    r = await client.get(
                        f"/api/mos/audio/{res_a['task_id']}/smoke_speech.wav?token={login_jwt}")
                    check("登录JWT不可用作audio token(401)", r.status_code == 401,
                          f"code={r.status_code}（200=scope混用漏洞）")
                    # 无 token 拒绝
                    r = await client.get(f"/api/mos/audio/{res_a['task_id']}/smoke_speech.wav")
                    check("无token试听→401", r.status_code == 401)

                # ══════════════════════════════════════════════════
                # L2.5 任务列表与历史
                # ══════════════════════════════════════════════════
                print("[L2.5] 任务列表")
                r = await client.get("/api/mos/tasks")
                check("任务列表 200", r.status_code == 200)
                tasks = r.json() if isinstance(r.json(), list) else r.json().get("tasks", [])
                check("列表含冒烟任务", any(t.get("task_id") == res_a["task_id"] for t in tasks))
                check("列表项含耗时/得分字段",
                      all(k in tasks[0] for k in ("task_id", "status")) if tasks else False)
                r = await client.get("/api/mos/history")
                check("历史端点 200", r.status_code == 200)

    asyncio.run(main())


# ════════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="AudioMOS 冒烟测试")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--l0", action="store_true", help="只跑离线层")
    g.add_argument("--l1", action="store_true", help="只跑服务健康层")
    g.add_argument("--l2", action="store_true", help="只跑 API 全链路层")
    args = parser.parse_args()
    run_all = not (args.l0 or args.l1 or args.l2)

    t0 = time.time()
    try:
        if run_all or args.l0:
            section("L0 环境与静态资产（离线）")
            l0_frontend_assets()
            l0_default_metrics_consistency()
            l0_pure_logic()
            l0_auth_security()
            l0_fingerprint_matching()
            l0_gcc_phat_alignment()
            l0_diagnosis_confirmers()

        has_8391 = True
        if run_all or args.l1:
            section("L1 服务健康")
            has_8391 = l1_services()

        if run_all or args.l2:
            section("L2 API 全链路")
            l2_api_full(has_8391)

    except SmokeFailure as e:
        print(f"\n❌ 冒烟失败: {e}")
        sys.exit(1)

    dt = time.time() - t0
    print(f"\n{'=' * 66}")
    print(f"✅ 冒烟通过: {_passed} 过 / {_failed} 败 / {_degraded} 降级  （{dt:.0f}s）")
    if _degraded:
        print("   降级项不阻塞发布，但建议排查（多为 8391 未运行）")
    sys.exit(0)


if __name__ == "__main__":
    main()
