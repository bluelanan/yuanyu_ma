#!/usr/bin/env python3
"""真臂 trace 纵向统一分析(vlapipe 与 openpi 双进程两种格式通吃)。

用法: python3 analyze_traces.py <trace目录或glob>
口径(与 2026-07-06 根因复盘一致, 见 HANDOFF_20260706_arm_ab_rootcause.md):
  转运段 = 抓取后(夹爪cmd首次越过行程中点) 且 |J2 cmd|>50000
  J2翻转 = 转运段内 |ΔJ2|>500 的符号反转计数; 翻转率/10s 跨段长可比 (ACT 健康≈2, 抖动模型 10-56)
  seam 来自 events(seam_jump); 限幅 = |Δcmd|>=mjd-1
  ⚠️ dry-run 轮(观测冻结, 策略"原地想象"必抖)不计入对比
"""
import glob
import json
import re
import sys

import numpy as np


def one(path):
    try:
        d = json.load(open(path))
    except Exception as e:
        return {"file": path.split("/")[-1], "ERR": str(e)[:40]}
    meta = d.get("meta", {})
    env = meta.get("env") or {}
    fs = float(meta.get("fps", 20.0) or 20.0)
    fr = d.get("frames", [])
    if not fr:
        return {"file": path.split("/")[-1], "ERR": "no frames"}
    r = {"file": path.split("/")[-1].replace("trace_", "").replace(".json", "")}
    cmd = np.array([f[2] for f in fr], float)
    tag = []
    if env.get("VLAPIPE_PI05_TRAINRTC"):
        tag.append("TRAINRTC=" + str(env.get("VLAPIPE_PI05_TRAINRTC_PREFIX")))
    if env.get("VLAPIPE_PI05_RTC"):
        tag.append("deployRTC")
    if env.get("VLAPIPE_DATE_VERSION"):
        tag.append("model=" + str(env.get("VLAPIPE_DATE_VERSION")))
    if meta.get("ptype") == "openpi_pi05":
        tag.append("model=" + str(meta.get("checkpoint_dir", "openpi")).split("/")[-1])
    if meta.get("dry_run"):
        tag.append("DRYRUN")
    r["tag"] = f'{meta.get("ptype")}/{meta.get("mode")} ' + ",".join(tag)
    lift = np.abs(cmd[:, 1]) > 50000
    g = cmd[:, 6]
    grasp_i = None
    if g.max() - g.min() > 5000:
        gmid = (g.max() + g.min()) / 2
        idx = np.where((g[:-1] < gmid) & (g[1:] >= gmid))[0]
        if len(idx):
            grasp_i = int(idx[0]) + 1
    seg = lift.copy()
    if grasp_i:
        seg[:grasp_i] = False
    si = np.where(seg)[0]
    r["seg"] = len(si)
    if len(si) > 3:
        dj2 = np.diff(cmd[si][:, 1])
        sgn = np.sign(dj2[np.abs(dj2) > 500])
        r["J2flips"] = int(np.sum(sgn[1:] * sgn[:-1] < 0)) if len(sgn) > 1 else 0
        r["flips_per10s"] = round(r["J2flips"] / (len(si) / fs) * 10, 1)
    else:
        r["J2flips"] = None
        r["flips_per10s"] = None
    r["J3@grasp"] = round(float(cmd[grasp_i, 2]), 0) if grasp_i else None
    r["J1drift"] = round(float(cmd[-1, 0] - cmd[0, 0]), 0)
    mjd = float(meta.get("max_joint_delta") or 0) or None
    if mjd:
        dc = np.abs(np.diff(cmd[:, :6], axis=0))
        r["clip%"] = round(100 * float((dc >= mjd - 1).any(axis=1).mean()), 1)
    else:
        r["clip%"] = 0.0
    r["mjd"] = mjd
    ev = d.get("events", [])
    sj = [e.get("seam_jump") for e in ev if e.get("seam_jump") is not None]
    r["seam_p50"] = round(float(np.median(sj)), 0) if sj else None
    r["seam_max"] = round(float(np.max(sj)), 0) if sj else None
    return r


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    pat = sys.argv[1]
    paths = sorted(glob.glob(pat + "/trace_*.json" if "*" not in pat else pat))
    cur_day = None
    for p in paths:
        r = one(p)
        if "ERR" in r:
            print(f'{r["file"]:44s} ERR {r["ERR"]}')
            continue
        m = re.search(r"(2026\d{4})", r["file"])
        day = m.group(1) if m else "?"
        if day != cur_day:
            print("\n" + "=" * 110)
            print("DAY", day)
            cur_day = day
        print(f'{r["file"]:44s} {r["tag"]:58s} seg={r["seg"]:4d} J2flips={str(r["J2flips"]):>4s} '
              f'fl/10s={str(r["flips_per10s"]):>6s} seam50={str(r["seam_p50"]):>7s} seamMax={str(r["seam_max"]):>8s} '
              f'J3g={str(r["J3@grasp"]):>9s} J1d={str(r["J1drift"]):>8s} clip={r["clip%"]:4.1f}% mjd={r["mjd"]}')


if __name__ == "__main__":
    main()
