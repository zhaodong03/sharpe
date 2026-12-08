#!/usr/bin/env python3
"""Open-source logic synthesis of a final HLS design (Bambu -> Yosys, Nangate45 45 nm).

Bambu (PandA 2024.10) generates Verilog and its OpenROAD-flow script for
``--device-name=nangate45``. The flow's Tcl scripts use ``source -verbose``, which the
OpenROAD build in the image rejects; a patched copy of the PandA data directory removes
only that flag. Yosys logic synthesis then completes; the flow's later physical steps
(PDN, detailed routing) still fail with this OpenROAD version, so the reported numbers are
POST-LOGIC-SYNTHESIS (pre-place-and-route): standard-cell area (um^2), sequential area and cell count;
the flow is stopped once Yosys has written its statistics. No commercial tool is used.

Usage: python asic_eval.py <kernel.cpp> <top> <out_dir> [header ...]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

IMAGE = os.getenv("SHARPE_DOCKER_IMAGE", "sha256:108c3a7602d6735158e131f576b4841a423b4657dd5681dcdfd12a01b8c37632")
CLOCK_NS = os.getenv("SHARPE_ASIC_CLOCK_NS", "10")


def run(kernel: str, top: str, out: str, headers: list[str]) -> dict:
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    ext = os.path.splitext(kernel)[1]
    shutil.copy2(kernel, os.path.join(out, "top" + ext))
    for h in headers:
        shutil.copy2(h, out)
    script = f"""
set +e
cp -a /opt/panda/share/panda /tmp/panda_patched
find /tmp/panda_patched/scripts -name '*.tcl' -exec sed -i 's/source -verbose /source /' {{}} +
cd /workspace
bambu top{ext} --top-fname={top} -O2 -m64 --device-name=nangate45 --clock-period={CLOCK_NS} \
  --evaluation=AREA > bambu.stdout.log 2> bambu.stderr.log
echo "bambu_exit=$?" > status.txt
s=$(ls synthesize_Synthesis_*.sh 2>/dev/null | head -1)
[ -n "$s" ] || exit 3
sed -i 's/source -verbose /source /g' "$s" HLS_output/Synthesis/bash_flow/bash_script.sh 2>/dev/null
rm -rf OpenROAD_logs OpenROAD_objects OpenROAD_reports OpenROAD_results
# Only logic synthesis is needed: stop the flow once Yosys has written its statistics.
PANDA_DATA_INSTALLDIR=/tmp/panda_patched bash "$s" > flow.log 2>&1 &
flow=$!
while kill -0 $flow 2>/dev/null; do
  f=$(find OpenROAD_reports -name synth_stat.txt 2>/dev/null | head -1)
  if [ -n "$f" ] && grep -q "Chip area" "$f"; then sleep 2; pkill -P $flow; kill $flow 2>/dev/null; break; fi
  sleep 5
done
echo "flow_stopped_after_synthesis" >> status.txt
rm -rf OpenROAD_objects OpenROAD_results
"""
    proc = subprocess.run(["docker", "run", "--pull=never", "--platform", "linux/amd64", "--rm",
                           "-v", f"{out}:/workspace", IMAGE, "bash", "-c", script],
                          capture_output=True, text=True, timeout=float(os.getenv("SHARPE_ASIC_TIMEOUT_SEC", "14400")))
    res = {"stage": "post_logic_synthesis_yosys_nangate45", "clock_period_ns": float(CLOCK_NS), "docker_rc": proc.returncode}
    stat = next((os.path.join(d, f) for d, _, fs in os.walk(os.path.join(out, "OpenROAD_reports"))
                 for f in fs if f == "synth_stat.txt"), None)
    if stat:
        text = open(stat).read()
        m = re.findall(r"Chip area for (?:module|top module) '\\?([^']+)':\s*([\d.]+)", text)
        seq = re.findall(r"of which used for sequential elements:\s*([\d.]+)", text)
        if m:
            res["cell_area_um2"] = float(m[-1][1])
        if seq:
            res["sequential_area_um2"] = float(seq[-1])
        cells = re.findall(r"Number of cells:\s*(\d+)", text)
        if cells:
            res["cells"] = int(cells[-1])
        res["synth_stat_file"] = os.path.relpath(stat, out)
    report = os.path.join(out, "HLS_output", "Synthesis", "bash_flow", f"{top}_report.xml")
    if not os.path.exists(report):
        report = next((os.path.join(d, f) for d, _, fs in os.walk(os.path.join(out, "HLS_output"))
                       for f in fs if f.endswith("_report.xml")), None)
    if report and os.path.exists(report):
        for key, val in re.findall(r'stringID="BASHBACKEND_(\w+)" value="([^"]+)"', open(report).read()):
            res["flow_" + key.lower()] = float(val)
    res["status"] = "ok" if "cell_area_um2" in res else "failed"
    if res["status"] != "ok":
        res["detail"] = (proc.stderr + "".join(open(os.path.join(out, f)).read()[-1500:]
                         for f in ("status.txt", "bambu.stderr.log", "flow.log") if os.path.exists(os.path.join(out, f))))[-3000:]
    json.dump(res, open(os.path.join(out, "asic_result.json"), "w"), indent=2)
    return res


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]), indent=2))
