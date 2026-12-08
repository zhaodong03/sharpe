import subprocess
import re
import os
import json
import time
import uuid
from experiment_budget import reserve


def evaluate_with_bambu(c_file_path, top_fname="my_mac", cosim=None):
    """Synthesize with Bambu; with ``cosim`` (a cosim.CosimPlan) also run
    application-level RTL co-simulation and report its dynamic cycles."""
    if not reserve('hls'):
        return {'status': 'failed', 'failure_category': 'budget_exhausted', 'error_log': 'Trial HLS invocation budget exhausted'}
    abs_path = os.path.abspath(c_file_path)
    working_dir = os.path.dirname(abs_path)
    file_name = os.path.basename(abs_path)

    container_name = "sharpe-eval-" + uuid.uuid4().hex[:16]
    timeout = float(os.getenv("SHARPE_COSIM_TIMEOUT_SEC", "1800") if cosim
                    else os.getenv("SHARPE_HLS_TIMEOUT_SEC", "600"))
    mounts = []
    for path in (cosim.mounts if cosim else []):
        mounts += ["-v", f"{path}:{path}:ro"]
    cmd = [
        "docker", "run", "--name", container_name,
        "--platform", "linux/amd64",
        "--rm",
        "-v", f"{working_dir}:/workspace", *mounts,
        "-w", "/tmp",
        os.getenv('SHARPE_DOCKER_IMAGE', 'agostini01/soda'),
        "sh", "-c",
        # Docker Desktop bind mounts are very slow for Bambu's tiny .mem writes.
        # Synthesize on the container filesystem, then archive all artifacts.
        'mkdir -p /tmp/sharpe && cp -a /workspace/. /tmp/sharpe/ && '
        'cd /tmp/sharpe || exit 125; bam_status=0; '
        # Co-simulation: build the application + HW shared library first.
        'if [ -f cosim/build.sh ]; then bash cosim/build.sh > cosim/build.log 2>&1 || bam_status=126; fi; '
        '[ "$bam_status" = 0 ] && { bambu "$@" || bam_status=$?; }; '
        # Verilator object trees are large and not needed after the run.
        'rm -rf HLS_output/simulation/obj_dir HLS_output/simulation/build 2>/dev/null; '
        'cp -a /tmp/sharpe/. /workspace/ || exit 125; exit "$bam_status"',
        "sharpe-bambu", file_name,
        f"--top-fname={top_fname}",
        "-O2",
        # 64-bit ABI for synthesis and co-simulation alike: the default -m32
        # MDPI driver crashes against the 64-bit simulator library.
        os.getenv("SHARPE_BAMBU_ABI", "-m64"),
    ]
    if cosim:
        cmd += [f"--generate-tb=elf:{cosim.app}", "--simulate", "--simulator=VERILATOR"]
        cmd += [f"--tb-arg={arg}" for arg in cosim.tb_args]
        if os.getenv("SHARPE_MAX_SIM_CYCLES"):   # Bambu default is 200,000,000
            cmd.append("--max-sim-cycles=" + os.environ["SHARPE_MAX_SIM_CYCLES"])
    if os.getenv('SHARPE_DEVICE'):
        cmd.append('--device-name=' + os.environ['SHARPE_DEVICE'])
    if os.getenv('SHARPE_CLOCK_NS'):
        cmd.append('--clock-period=' + os.environ['SHARPE_CLOCK_NS'])
    extra = json.loads(os.getenv('SHARPE_BAMBU_EXTRA_ARGS', '[]'))
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        raise ValueError('SHARPE_BAMBU_EXTRA_ARGS must be a JSON string array')
    cmd.extend(extra)

    started = time.monotonic()
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, text=True)
        def decoded(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else (value or "")
        result = subprocess.CompletedProcess(cmd, 124, decoded(exc.stdout),
            decoded(exc.stderr) + f"\nHLS timeout after {timeout} seconds")
    except OSError as exc:
        result = subprocess.CompletedProcess(cmd, 127, "", str(exc))
    # Per-design directories are exclusive, so concurrent evaluations cannot
    # overwrite each other's diagnostic artifacts.
    for name, data in (("stdout", result.stdout), ("stderr", result.stderr)):
        with open(os.path.join(working_dir, f"bambu.{name}.log"), "w") as fh:
            fh.write(data)
    with open(os.path.join(working_dir, "bambu.invocation.json"), "w") as fh:
        json.dump({"command": cmd, "returncode": result.returncode,
                   "seconds": time.monotonic() - started, "timeout_seconds": timeout}, fh, indent=2)
    report = parse_bambu_report(result.stdout + result.stderr, top_fname, result.returncode)
    if cosim:
        build_log = os.path.join(working_dir, "cosim", "build.log")
        if result.returncode == 126:
            text = open(build_log).read() if os.path.exists(build_log) else ""
            return {"status": "failed", "failure_category": "cosim_build",
                    "error_log": "Co-simulation application build failed:\n" + text[-6000:]}
        if report["status"] == "success":
            report = apply_cosim_cycles(report, result.stdout + result.stderr)
        else:
            report["failure_category"] = "cosim_or_hls"
    return report


def apply_cosim_cycles(report, full_output):
    """Replace the static latency with RTL co-simulation cycles (all HW calls)."""
    total = re.findall(r"Total cycles\s*:\s*(\d+)", full_output)
    runs = re.findall(r"Number of executions\s*:\s*(\d+)", full_output)
    avg = re.findall(r"Average execution\s*:\s*(\d+)", full_output)
    if not total or not runs or int(runs[-1]) < 1:
        return {"status": "failed", "failure_category": "cosim_no_cycles",
                "error_log": "Co-simulation finished without a cycle report (HW top never executed?).\n"
                             + full_output[-4000:]}
    return {**report, "static_control_steps": report.get("cycles"),
            "cycles": int(total[-1]), "latency_source": "rtl_cosim_total_cycles",
            "rtl_executions": int(runs[-1]), "rtl_avg_cycles": int(avg[-1]) if avg else None}


def parse_bambu_report(full_output, top_fname, returncode=0):
    if returncode != 0 or "Error" in full_output:
        return {"status": "failed", "error_log": full_output}

    # Bambu synthesizes every function in the call graph, including the
    # compiler-generated soft-float helpers (e.g. __float_adde8m23b) and any
    # sub-functions of the kernel. Each function emits its OWN schedule and
    # resource report, so a naive re.search() returns the FIRST match -- which
    # is almost always a tiny helper -- and grossly under-reports the real top
    # kernel (this produced the spurious "DSP 63->18, FF 4013->3" artifact).
    # We therefore anchor every metric on the top function by name. The report
    # tags each block with "of function <name>", and the top function is emitted
    # LAST, so we fall back to the last occurrence when the named anchor is
    # unavailable rather than the (misleading) first.
    reported_top = top_fname
    reported_functions = set(re.findall(r"Scheduling Information of function ([^\s:]+):", full_output))
    if top_fname not in reported_functions:
        # Global Itanium C++ function symbols encode the source-name length.
        # Require one exact source-name component; never use a helper fallback.
        prefixes = (f"_Z{len(top_fname)}{top_fname}", f"_ZL{len(top_fname)}{top_fname}")
        aliases = [name for name in reported_functions if name.startswith(prefixes)]
        if len(aliases) == 1:
            reported_top = aliases[0]
    tf = re.escape(reported_top)

    def _last(pattern, text=full_output, flags=0):
        matches = re.findall(pattern, text, flags)
        return matches[-1] if matches else None

    # These are static per-function HLS reports, not RTL cosimulation.
    # Never let a helper function's maximum-cycle line become the top metric.
    def function_block(title):
        match = re.search(r"^\s*" + title + r" (?:of|for) function " + tf
                          + r":\s*\n((?:[^\n]*\n)*?)(?=\s*Time to perform|\Z)",
                          full_output, re.MULTILINE)
        return match.group(1) if match else ""

    schedule = function_block("Scheduling Information")
    stg = function_block("State Transition Graph Information")
    ctrl_match = re.search(r"Number of control steps:\s*(\d+)", schedule)
    states_match = re.search(r"Number of states:\s*(\d+)", stg)
    ctrl_val = ctrl_match.group(1) if ctrl_match else None
    states_val = states_match.group(1) if states_match else None
    cycles = int(ctrl_val) if ctrl_val is not None else None
    latency_source = "control_steps" if cycles is not None else None
    static_max = re.search(r"Maximum number of cycles\s*:?\s*(\d+)", stg)

    # Bind resources to the named top too; never fall back to a helper.
    ff_match = re.search(r"Total number of flip-flops in function " + tf
                         + r":\s*(\d+)", full_output)
    flip_flops = int(ff_match.group(1)) if ff_match else None
    module = function_block("Module binding information")
    binding = function_block("Register binding information")
    dsps_val = _last(r"Estimated number of DSPs:\s*(\d+)", module)
    dsps = int(dsps_val) if dsps_val is not None else None

    states = int(states_val) if states_val is not None else None

    freq_val = _last(r"Estimated max frequency \(MHz\):\s*([\d.]+)", schedule)
    frequency = float(freq_val) if freq_val is not None else None

    number = r"([\d.]+(?:[eE][+-]?\d+)?)"
    area_val = _last(r"Total estimated area:\s*" + number, module)
    if area_val is None:
        area_val = _last(r"Total area[^\n:]*:\s*" + number, module)
    estimated_area = float(area_val) if area_val is not None else None
    if estimated_area is not None and estimated_area > 1e300:   # DBL_MAX: area unknown
        estimated_area = None

    reg_val = _last(r"Register allocation algorithm obtains an? "
                    r"(?:sub-)?optimal result:\s*(\d+)\s+registers", binding)
    if reg_val is None:
        reg_val = _last(r"(?:Total number of registers|Number of registers)"
                        r"[^\n:]*:\s*(\d+)", binding)
    registers = int(reg_val) if reg_val is not None else None

    return {
        "status": "success",
        "cycles": cycles,
        "latency_source": latency_source,
        "top_function": top_fname,
        "report_function": reported_top,
        "static_max_cycles": int(static_max.group(1)) if static_max else None,
        "dsps": dsps,
        "flip_flops": flip_flops,
        "states": states,
        "frequency": frequency,
        "estimated_area": estimated_area,
        "area_report": _last(r"Total estimated area:\s*(\S+)", module),
        "registers": registers,
    }


if __name__ == "__main__":
    result = evaluate_with_bambu("test_hls.c")
    print(result)
