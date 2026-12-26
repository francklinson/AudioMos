#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UTMOS MOS 批量评分脚本

扫描指定目录下的所有有效音频文件，调用项目中的 UTMOSv2 接口计算 MOS 分，
将结果导出为 Excel 表格。

用法:
    python calc_utmos_mos.py [音频目录] [输出excel路径]

    默认音频目录: data/cyj-utmos-verify
    默认输出路径: <音频目录>_utmos_result.xlsx （与音频目录同级）

注意: 请使用项目虚拟环境运行，例如:
    .venv/bin/python calc_utmos_mos.py
"""
import os
import subprocess
import sys
import time
from pathlib import Path


def pick_freest_gpu(min_free_mib: int = 1024) -> str | None:
    """
    查询所有 GPU，返回当前空闲显存最多那张卡的物理索引字符串（如 "3"）。

    若已设置 CUDA_VISIBLE_DEVICES 则尊重用户选择，返回 None 不干预；
    若 nvidia-smi 不可用或查询失败，返回 None 交由默认行为。
    min_free_mib: 只考虑空闲显存超过该阈值的卡，避免选到几乎占满的卡。
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=index,memory.free",
             "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode().strip()
    except Exception:
        return None

    best_idx, best_free = None, -1
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx, free = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if free > best_free:
            best_idx, best_free = idx, free
    if best_idx is not None and best_free >= min_free_mib:
        return str(best_idx)
    return None


# 在导入 torch / utmosv2 之前锁定最空闲的 GPU（CUDA 上下文一旦建立就改不了了）
_gpu = pick_freest_gpu()
if _gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu
    print(f"[GPU] 自动选择最空闲的 GPU: 物理 cuda:{_gpu}")
else:
    print("[GPU] 未自动选卡（已设置 CUDA_VISIBLE_DEVICES 或无可用 GPU），使用默认设备")

# 音频文件后缀白名单
AUDIO_EXTENSIONS = {
    ".wav", ".flac", ".mp3", ".ogg", ".opus",
    ".aiff", ".aif", ".au", ".m4a", ".aac",
    ".wma", ".webm", ".mov",
}


def find_audio_files(directory: str):
    """递归扫描目录下所有有效音频文件，返回排序后的绝对路径列表。"""
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise NotADirectoryError(f"目录不存在或不是目录: {directory}")

    files = []
    for p in directory.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
            files.append(str(p.resolve()))
    files.sort()
    return files


def init_utmos():
    """初始化 UTMOS 模型（复用项目接口）。"""
    # 将 app/algorithms 加入 sys.path，使 `from utmos.utmos_score import UTMOSCore` 可用
    here = Path(__file__).resolve().parent
    algorithms_dir = here / "app" / "algorithms"
    if str(algorithms_dir) not in sys.path:
        sys.path.insert(0, str(algorithms_dir))

    from utmos.utmos_score import UTMOSCore  # noqa: E402
    return UTMOSCore(verbose=True)


def main():
    # 解析参数
    audio_dir = sys.argv[1] if len(sys.argv) > 1 else "data/cyj-utmos-verify"
    if len(sys.argv) > 2:
        output_path = sys.argv[2]
    else:
        # 默认输出到与音频目录同级，命名 <dir>_utmos_result.xlsx
        audio_dir_resolved = Path(audio_dir).resolve()
        output_path = str(audio_dir_resolved.parent / f"{audio_dir_resolved.name}_utmos_result.xlsx")

    print("=" * 60)
    print("UTMOS MOS 批量评分")
    print(f"  音频目录: {audio_dir}")
    print(f"  输出文件: {output_path}")
    print("=" * 60)

    # 1. 扫描音频文件
    print("\n[1/3] 扫描音频文件...")
    files = find_audio_files(audio_dir)
    print(f"  发现 {len(files)} 个音频文件")
    if not files:
        print("  ⚠ 目录中没有有效音频文件，结束。")
        return

    # 2. 初始化模型并批量推理
    print("\n[2/3] 初始化 UTMOS 模型并计算 MOS 分...")
    t0 = time.time()
    utmos = init_utmos()
    result = utmos.predict_files(files)  # 批量推理
    scores = result.get("utmos", [])
    print(f"  计算完成，耗时 {time.time() - t0:.2f}s")

    # 对齐长度（防御性）
    if len(scores) != len(files):
        print(f"  ⚠ 分数数量({len(scores)})与文件数量({len(files)})不一致，按文件顺序截断/补0")
        if len(scores) < len(files):
            scores += [0.0] * (len(files) - len(scores))
        else:
            scores = scores[:len(files)]

    # 3. 导出 Excel
    print("\n[3/3] 导出 Excel...")
    import pandas as pd

    base_dir = Path(audio_dir).resolve()
    rows = []
    for fp, score in zip(files, scores):
        rel = os.path.relpath(fp, base_dir)
        rows.append({
            "文件名": Path(fp).name,
            "相对路径": rel,
            "绝对路径": fp,
            "UTMOS_MOS": round(float(score), 4),
        })
    df = pd.DataFrame(rows)

    # 先落盘 CSV 检查点，避免后续写 Excel 失败时整批分数丢失
    out_path = Path(output_path).resolve()
    checkpoint_path = out_path.with_suffix(".csv")
    try:
        df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
        print(f"  ✓ CSV 检查点已保存: {checkpoint_path}")
    except OSError as e:
        print(f"  ⚠ CSV 检查点写入失败({e})，尝试保存到脚本目录")
        checkpoint_path = Path(__file__).resolve().parent / out_path.name.replace(".xlsx", ".csv")
        df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
        print(f"  ✓ CSV 检查点已保存: {checkpoint_path}")

    # 汇总统计
    summary = pd.DataFrame({
        "统计项": ["文件总数", "平均MOS", "最大MOS", "最小MOS", "标准差"],
        "数值": [
            len(df),
            round(df["UTMOS_MOS"].mean(), 4),
            round(df["UTMOS_MOS"].max(), 4),
            round(df["UTMOS_MOS"].min(), 4),
            round(df["UTMOS_MOS"].std(), 4),
        ],
    })

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="MOS结果", index=False)
            summary.to_excel(writer, sheet_name="汇总统计", index=False)
        print(f"  ✓ 已保存: {out_path}")
    except OSError as e:
        # 目标目录不可写时降级到脚本目录 data/ 下，CSV 检查点同样转移
        fallback_dir = Path(__file__).resolve().parent / "data"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        out_path = fallback_dir / out_path.name
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="MOS结果", index=False)
            summary.to_excel(writer, sheet_name="汇总统计", index=False)
        print(f"  ⚠ 原目标目录不可写({e})，已降级保存: {out_path}")
    print("\n" + "=" * 60)
    print("完成!")
    print(f"  共评分 {len(df)} 个文件")
    print(f"  平均 MOS: {df['UTMOS_MOS'].mean():.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
