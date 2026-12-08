#!/usr/bin/env python3
"""Experiment 2 (independent-input correctness) for the four HeteroBench apps.

For each app we freeze the SHARPE-generated kernel and host, then run the
application on N independent inputs (seeds disjoint from the ones used during
SHARPE's own verification) against the original reference kernel. We compare the
full application output per input and record the maximum floating-point error.

No API calls, no Bambu, no HLS. Pure native g++ compile + run + compare.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # .../LLM-DSE
FROZEN = ROOT.parent / "artifacts/designs/sharpe_sol"
WORK = ROOT / "runs/independent_inputs"
BM = ROOT / "benchmarks"

# Independent seed window: SHARPE's own host used seeds 0..2. We use 100..119.
N_INPUTS = 20
SEED_LO, SEED_HI = 100, 120

APPS = {
    "canny": {
        "bm": "heterobench-canny-edge-detection",
        "frozen_top": "canny_pipeline_inplace",
        "abs_tol": 0.0, "rel_tol": 0.0, "integer": True,
    },
    "cnn": {
        "bm": "heterobench-convolutional-neural-network",
        "frozen_top": "conv_relu_pool",
        "abs_tol": 1e-9, "rel_tol": 1e-9, "integer": False,
    },
    "attention": {
        "bm": "heterobench-one-head-attention",
        "frozen_top": "attention_inplace_kernel",
        "abs_tol": 1e-9, "rel_tol": 1e-9, "integer": False,
    },
    "particle": {
        "bm": "heterobench-parallelize-particle",
        "frozen_top": "particle_simulation_kernel",  # generated kernel file name
        "abs_tol": 1e-9, "rel_tol": 1e-9, "integer": False,
    },
}


def load_desc(bm):
    return json.loads((BM / bm / "verify.json").read_text())


def patch_host_seeds(src_text):
    """Replace the seed loop bounds 0..3 with the independent window."""
    new = re.sub(r"for\(int seed=0;seed<\d+;seed\+\+\)",
                 f"for(int seed={SEED_LO};seed<{SEED_HI};seed++)", src_text)
    if new == src_text:
        raise RuntimeError("seed loop not found/patched")
    return new


# Particle is input-domain sensitive: positions must stay inside the box
# SIZE = sqrt(density*NPARTICLES) ~= 0.0894 and velocities small enough that
# NSTEPS=2 moves do not leave the grid. We generate independent inputs inside
# the legal domain with a safety margin (not by shifting the seed window, which
# produces out-of-box velocities and segfaults the reference grid code).
PARTICLE_HOST = r'''
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "typedefs.h"
void suite_parallelize_particle(particle_t particles[16]);
int main(){
  FILE*artifact=fopen("outputs.txt","w"); if(!artifact) return 2;
  static particle_t particles[16];
  // Keep the original one-particle-per-cell layout (grid cells hold at most
  // max_linkedlist_size=5 particles; clustering overflows and segfaults the
  // reference). We place particle i in a distinct cell and randomize its
  // in-cell offset and velocity, giving independent-but-legal inputs.
  const double cell = cutoff;             // 0.01
  for(int t=%d; t<%d; t++){
    srand((unsigned)(t*2654435761u));
    for(unsigned i=0;i<16;i++){
      int cx = 1 + (i %% 8);               // columns 1..8, clear of edges
      int cy = 1 + (i / 8);               // rows 1..2
      double ox=(double)rand()/RAND_MAX, oy=(double)rand()/RAND_MAX;
      double rvx=(double)rand()/RAND_MAX, rvy=(double)rand()/RAND_MAX;
      particles[i].x  = cx*cell + 0.2*cell + ox*0.6*cell;  // inside the cell
      particles[i].y  = cy*cell + 0.2*cell + oy*0.6*cell;
      particles[i].vx = (rvx-0.5)*0.02;
      particles[i].vy = (rvy-0.5)*0.02;
      particles[i].ax = 0; particles[i].ay = 0;
    }
    suite_parallelize_particle(particles);
    for(unsigned i=0;i<16;i++){
      particle_t*p=&particles[i];
      if(!isfinite(p->x)||!isfinite(p->y)||!isfinite(p->vx)||!isfinite(p->vy)) return 6;
      fprintf(artifact,"%%.17g\n%%.17g\n%%.17g\n%%.17g\n%%.17g\n%%.17g\n",
              p->x,p->y,p->vx,p->vy,p->ax,p->ay);
    }
  }
  fclose(artifact); return 0;
}
''' % (SEED_LO, SEED_HI)


def compile_run(desc, bm, kernel_files, extra_sources, host_cpp, build_dir, label):
    """Compile host + reference stage sources + kernel(s), run, return outputs.txt text."""
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "host.cpp").write_text(host_cpp)
    binary = build_dir / f"{label}_bin"
    cmd = ["g++", f"-std={desc.get('std','c++14')}", "-O0", "-w"]
    for d in desc.get("defines", []):
        cmd.append(f"-D{d}")
    for h in desc.get("force_includes", []):
        cmd += ["-include", h]
    # include dirs: frozen kernel dir (typedefs.h), benchmark dir, + verify include_dirs
    incs = [str(build_dir)] + [str((ROOT / d).resolve()) for d in desc.get("include_dirs", [])]
    for inc in incs:
        cmd += ["-I", inc]
    cmd += [str(build_dir / "host.cpp")]
    cmd += [str(s) for s in extra_sources]
    cmd += [str(k) for k in kernel_files]
    cmd += ["-lm", "-o", str(binary)]
    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if comp.returncode != 0:
        return None, f"compile failed:\n{' '.join(cmd)}\n{comp.stderr[-3000:]}"
    run = subprocess.run([str(binary)], cwd=str(build_dir), capture_output=True,
                         text=True, timeout=600)
    art = build_dir / "outputs.txt"
    if run.returncode != 0 or not art.exists():
        return None, f"run failed rc={run.returncode}:\n{run.stdout[-1500:]}\n{run.stderr[-1500:]}"
    return art.read_text(), "ok"


def compare(golden_txt, cand_txt, integer, abs_tol, rel_tol):
    g = golden_txt.split()
    c = cand_txt.split()
    if len(g) != len(c):
        return False, None, f"length mismatch golden={len(g)} cand={len(c)}"
    max_abs = 0.0
    max_rel = 0.0
    nfail = 0
    for a, b in zip(g, c):
        if integer:
            if a != b:
                nfail += 1
            continue
        fa, fb = float(a), float(b)
        d = abs(fa - fb)
        max_abs = max(max_abs, d)
        denom = abs(fa)
        if denom > 0:
            max_rel = max(max_rel, d / denom)
        if d > abs_tol and (denom == 0 or d / denom > rel_tol):
            nfail += 1
    ok = nfail == 0
    return ok, (max_abs, max_rel), (f"{nfail} values exceed tolerance" if nfail else "")


def run_app(name, cfg):
    desc = load_desc(cfg["bm"])
    bmdir = BM / cfg["bm"]
    frozen = FROZEN / cfg["bm"]
    if name == "particle":
        host_cpp = PARTICLE_HOST
    else:
        host_cpp = patch_host_seeds((bmdir / "host.cpp").read_text())
    # reference stage sources from verify.json sources (skip host.cpp itself)
    src = [s for s in desc["sources"] if not s.endswith("host.cpp")]
    extra_sources = [(ROOT / s).resolve() for s in src]

    wk = WORK / name
    # golden: original reference kernel + stage sources. Reference uses typedefs
    # from the benchmark dir; put bmdir on include path via build (host includes typedefs.h).
    # We need typedefs.h beside host.cpp. Use the benchmark's typedefs for golden,
    # the frozen typedefs for candidate (they agree on constants).
    gold_build = wk / "golden"
    gold_build.mkdir(parents=True, exist_ok=True)
    # provide typedefs.h for golden from benchmark dir
    tdef_bm = bmdir / "typedefs.h"
    tdef_frozen = frozen / "typedefs.h"
    (gold_build / "typedefs.h").write_text(tdef_bm.read_text())
    golden_top = desc["original_top"]
    ref_kernel = (ROOT / desc["original_kernel"]).resolve()
    g_txt, g_log = compile_run(desc, cfg["bm"], [ref_kernel], extra_sources,
                               host_cpp, gold_build, "golden")

    # candidate: frozen generated kernel. Its top name differs from original_top.
    # The frozen host (sw_host.cpp) defines original_top as a wrapper calling the
    # generated top; but here our driver host.cpp calls original_top directly.
    # For particle the generated kernel itself needs to be reachable AS original_top.
    cand_build = wk / "candidate"
    cand_build.mkdir(parents=True, exist_ok=True)
    (cand_build / "typedefs.h").write_text(tdef_frozen.read_text())
    frozen_top = cfg["frozen_top"]
    gen_kernel = frozen / f"{frozen_top}.cpp"
    sw_host = frozen / "sw_host.cpp"
    # candidate links: generated kernel + frozen sw_host only. The frozen
    # sw_host self-contains the original_top wrapper and all other stages, so
    # linking the reference stage sources would duplicate symbols.
    c_sources = [sw_host]
    c_txt, c_log = compile_run(desc, cfg["bm"], [gen_kernel], c_sources,
                               host_cpp, cand_build, "candidate")

    result = {"app": name, "n_inputs": N_INPUTS, "seed_window": [SEED_LO, SEED_HI],
              "golden_log": g_log, "candidate_log": c_log}
    if g_txt is None or c_txt is None:
        result["status"] = "build_error"
        return result
    ok, errs, detail = compare(g_txt, c_txt, cfg["integer"], cfg["abs_tol"], cfg["rel_tol"])
    result["status"] = "pass" if ok else "fail"
    result["detail"] = detail
    result["abs_tol"] = cfg["abs_tol"]
    result["rel_tol"] = cfg["rel_tol"]
    if errs:
        result["max_abs_err"] = errs[0]
        result["max_rel_err"] = errs[1]
    return result


def main():
    sel = sys.argv[1:] or list(APPS)
    out = []
    for name in sel:
        print(f"=== {name} ===", flush=True)
        r = run_app(name, APPS[name])
        print(json.dumps(r, indent=2), flush=True)
        out.append(r)
    (WORK / "hetero_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
