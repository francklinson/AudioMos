#!/usr/bin/env python3
"""把四个丢包感知/突发丢包实验的作答人统一归一到 zhouchenghao。

策略（用户选定「删掉零散会话再归一」）：
- 删除空会话和只答12题的零散会话
- 把带完整作答的 ip:10.15.168.181 会话 listener_id 改成 zhouchenghao
- ④ 已是 zhouchenghao 满分56，保留不动
"""
import json, os, shutil, glob, sys
from datetime import datetime

BASE = "data/subjective/experiments"
TARGET = "zhouchenghao"

# 每个实验要删除的会话文件（basename）与要改名的会话文件
PLAN = {
    "ac17b0cd-e641-42fc-a274-89457917fbb2": {  # ① 丢包感知-2ms包-补0(均匀)
        "delete": [
            "0fdad680-2610-4cc7-b0ff-0b4fbd7802b1.json",  # zhouchenghao 空
            "bc7011da-cf1c-4ed8-a667-8edcf628b170.json",  # ip:10.15.168.24 空
            "e3896c5e-5c03-45fd-995b-99bf74d35913.json",  # ip:10.15.168.208 只答12
        ],
        "rename": ["9482aae1-faa0-484c-9bf0-a713d7e18b63.json"],  # ip:181 满分64 -> zch
    },
    "ca52e99f-37cd-4b86-99bd-70637c249cf6": {  # ② 丢包感知-10ms包-补0(均匀)
        "delete": ["edda0662-fa70-47af-b84f-a4ab1478a7ad.json"],  # zhouchenghao 空
        "rename": ["477d863c-aa44-49f1-a370-7c24aa65230a.json"],  # ip:181 满分64 -> zch
    },
    "8536f19f-2eb1-49e3-9500-d24debe53b91": {  # ③ 丢包感知-10ms包-直接丢弃(均匀)
        "delete": [
            "a5c7a8ca-1f96-4acb-9911-57f16ee6c116.json",  # ip:208 空
            "c5d7a8ff-ce8d-4b6d-b91d-3b59f549f5fa.json",  # zhouchenghao 空
        ],
        "rename": ["b2b60759-af08-4588-bdec-aa4a8f431bb9.json"],  # ip:181 满分64 -> zch
    },
    "71966a2d-5bc3-4afb-b951-79d4a439f00b": {  # ④ 突发丢包-10ms包-补0-深度2
        "delete": [],
        "rename": [],  # 已是 zhouchenghao 56，不动
    },
}

BACKUP_DIR = f"records/_subjective_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def main():
    dry = "--dry" in sys.argv
    if not dry:
        os.makedirs(BACKUP_DIR, exist_ok=True)

    for eid, plan in PLAN.items():
        sdir = os.path.join(BASE, eid, "sessions")
        print(f"\n=== {eid} ===")
        # 备份整个 sessions 目录
        if not dry:
            bdir = os.path.join(BACKUP_DIR, eid)
            shutil.copytree(sdir, bdir)
            print(f"  backed up -> {bdir}")

        for fname in plan["delete"]:
            fpath = os.path.join(sdir, fname)
            d = json.load(open(fpath))
            print(f"  DELETE {fname[:12]}.. lid={d.get('listener_id')!r} answers={len(d.get('answers',[]))}")
            if not dry:
                os.remove(fpath)

        for fname in plan["rename"]:
            fpath = os.path.join(sdir, fname)
            d = json.load(open(fpath))
            old = d.get("listener_id")
            d["listener_id"] = TARGET
            print(f"  RENAME {fname[:12]}.. lid {old!r} -> {TARGET!r} answers={len(d.get('answers',[]))}")
            if not dry:
                json.dump(d, open(fpath, "w"), ensure_ascii=False, indent=2)

    # 复核
    print("\n=== 复核 ===")
    for eid in PLAN:
        print(f"\n--- {eid} ---")
        for f in sorted(glob.glob(os.path.join(BASE, eid, "sessions", "*.json"))):
            d = json.load(open(f))
            print(f"  {os.path.basename(f)[:12]}.. lid={d.get('listener_id')!r:25} status={d.get('status'):12} answers={len(d.get('answers',[]))}")


if __name__ == "__main__":
    main()
