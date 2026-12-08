"""Shared inputs, header staging and result selection for the nine paper benchmarks."""
import csv
import glob
import os
import shutil

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

BENCHMARKS = {'3d-rendering': {'input': 'benchmarks/3d-rendering/rendering_combined.cpp',
                  'verify': 'benchmarks/3d-rendering/verify.json'},
 'digit-recognition': {'input': 'benchmarks/digit-recognition/digitrec_combined.cpp',
                       'verify': 'benchmarks/digit-recognition/verify.json'},
 'spam-filter': {'input': 'benchmarks/spam-filter/src/sw/sgd_sw.cpp',
                 'verify': 'benchmarks/spam-filter/verify.json'},
 'face-detection': {'input': 'benchmarks/face-detection/src/sw/face_detect_sw.cpp',
                    'verify': 'benchmarks/face-detection/verify.json'},
 'optical-flow': {'input': 'benchmarks/optical-flow/optical_combined.cpp',
                  'verify': 'benchmarks/optical-flow/verify.json'},
 'heterobench-canny-edge-detection': {'input': 'benchmarks/heterobench-canny-edge-detection/input.cpp',
                                      'verify': 'benchmarks/heterobench-canny-edge-detection/verify.json',
                                      'headers': {'typedefs.h': 'benchmarks/heterobench-canny-edge-detection/typedefs.h',
                                                  'omp.h': 'benchmarks/heterobench-canny-edge-detection/omp.h'}},
 'heterobench-convolutional-neural-network': {'input': 'benchmarks/heterobench-convolutional-neural-network/input.cpp',
                                              'verify': 'benchmarks/heterobench-convolutional-neural-network/verify.json',
                                              'headers': {'typedefs.h': 'benchmarks/heterobench-convolutional-neural-network/typedefs.h',
                                                          'omp.h': 'benchmarks/heterobench-convolutional-neural-network/omp.h'}},
 'heterobench-one-head-attention': {'input': 'benchmarks/heterobench-one-head-attention/input.cpp',
                                    'verify': 'benchmarks/heterobench-one-head-attention/verify.json',
                                    'headers': {'typedefs.h': 'benchmarks/heterobench-one-head-attention/typedefs.h',
                                                'omp.h': 'benchmarks/heterobench-one-head-attention/omp.h'}},
 'heterobench-parallelize-particle': {'input': 'benchmarks/heterobench-parallelize-particle/input.cpp',
                                      'verify': 'benchmarks/heterobench-parallelize-particle/verify.json',
                                      'headers': {'typedefs.h': 'benchmarks/heterobench-parallelize-particle/typedefs.h',
                                                  'omp.h': 'benchmarks/heterobench-parallelize-particle/omp.h'}}}

QOR_KEYS = ['cycles',
 'latency_source',
 'states',
 'DSP utilization',
 'FF utilization',
 'frequency (MHz)',
 'estimated area',
 'registers',
 'LUT utilization',
 'BRAM utilization',
 'static control steps',
 'rtl executions',
 'rtl avg cycles']

def _kernel_headers(benchmark: str) -> list:
    """(src_path, dst_basename) pairs to stage into the repo root for a run.

    The Mapper emits `#include "typedefs.h"`, and inject_pragmas.py copies
    every repo-root *.h into the Bambu workspace. Bambu's front-end has no Xilinx
    ap_int.h/ap_fixed.h, so we stage the benchmark's *Bambu-compatible* header
    (typedefs_bambu.h, standard C only) AS `typedefs.h`. We also stage kernel
    data/LUT headers (e.g. lut.h, the face-detection haar tables) but NOT the
    `*_sw.h` wrappers, which carry relative includes and the extracted kernel
    does not need. Without this the stale repo-root typedefs.h (optical-flow)
    shadows the benchmark's types.
    """
    if "headers" in BENCHMARKS[benchmark]:
        return [(os.path.join(REPO_ROOT, source), name)
                for name, source in BENCHMARKS[benchmark]["headers"].items()]
    bench_dir = os.path.join(REPO_ROOT, "benchmarks", benchmark)
    pairs = []
    bambu_th = os.path.join(bench_dir, "typedefs_bambu.h")
    if os.path.exists(bambu_th):
        pairs.append((bambu_th, "typedefs.h"))
    else:  # fall back to the SW header if no Bambu port exists
        sw_th = os.path.join(bench_dir, "src", "host", "typedefs.h")
        if os.path.exists(sw_th):
            pairs.append((sw_th, "typedefs.h"))
    for h in sorted(glob.glob(os.path.join(bench_dir, "src", "sw", "*.h"))):
        if h.endswith("_sw.h"):
            continue
        pairs.append((h, os.path.basename(h)))
    return pairs

def stage_headers(benchmark: str) -> tuple[list, dict]:
    """Copy the benchmark's kernel headers into the repo root, backing up any
    repo-root file we overwrite. Returns (staged_paths, backups) for cleanup."""
    staged, backups = [], {}
    for src, dstname in _kernel_headers(benchmark):
        dst = os.path.join(REPO_ROOT, dstname)
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.exists(dst):
            bak = dst + ".stage_backup"
            shutil.copy2(dst, bak)
            backups[dst] = bak
        shutil.copy2(src, dst)
        staged.append(dst)
    return staged, backups

def unstage_headers(staged: list, backups: dict) -> None:
    """Remove staged headers and restore any backed-up originals."""
    for dst in staged:
        try:
            os.remove(dst)
        except OSError:
            pass
    for dst, bak in backups.items():
        shutil.move(bak, dst)

def _num(s: str) -> float:
    """Parse a possibly '123 (45%)'-style cell into its leading number."""
    if s is None:
        return float("inf")
    s = str(s).strip()
    if not s:
        return float("inf")
    tok = s.replace("(", " ").split()[0]
    try:
        return float(tok)
    except ValueError:
        return float("inf")

def best_row_from_results(work_glob: str) -> dict | None:
    """Return the min-cycles valid row across every results.csv under work_glob."""
    best = None
    best_cycles = float("inf")
    for csv_path in glob.glob(work_glob):
        try:
            with open(csv_path, newline="") as fh:
                for row in csv.DictReader(fh):
                    if row.get("status") not in (None, "", "success"):
                        continue
                    c = _num(row.get("cycles", ""))
                    if c > 0 and c < best_cycles:
                        best_cycles, best = c, row
        except (OSError, csv.Error):
            continue
    return best

