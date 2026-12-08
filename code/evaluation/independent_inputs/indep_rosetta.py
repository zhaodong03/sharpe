#!/usr/bin/env python3
"""Experiment 2 (independent-input correctness) for the five Rosetta apps.

Same idea as indep_hetero.py but Rosetta apps read their inputs from disk data
files in the normal flow. To get independent, fixed-size inputs without rebuilding
hardware we drive the original_top directly with randomized in-memory arrays:
  - golden   = original reference kernel (original_top)
  - candidate = frozen generated kernel + frozen sw_host.cpp (which defines
                original_top as a wrapper around the generated top)
We compile a small generated driver (main) that fills inputs from a seed,
calls original_top, and prints every output array; golden and candidate use the
identical driver, so only the kernel differs.

No API, no Bambu, no HLS. Pure native g++ compile + run + compare.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT.parent / "artifacts/designs/sharpe_sol"
WORK = ROOT / "runs/independent_inputs"
BM = ROOT / "benchmarks"

SEED_LO, SEED_HI = 100, 120  # disjoint from SHARPE's own verification inputs


def driver_includes(std, defines, force_inc, inc_dirs):
    return {"std": std, "defines": defines, "force_includes": force_inc,
            "include_dirs": inc_dirs}


# Per-app driver main source. Each fills inputs deterministically from `t`,
# calls original_top, prints all outputs with full precision. {LO}/{HI} filled in.
DRIVERS = {
"3d-rendering": r'''
#include <stdio.h>
#include <stdlib.h>
#include "typedefs.h"
#include "input_data.h"
void rendering_sw(Triangle_3D triangle_3ds[NUM_3D_TRI], bit8 output[MAX_X][MAX_Y]);
static Triangle_3D tri[NUM_3D_TRI];
static bit8 out[MAX_X][MAX_Y];
static inline unsigned char clampc(int v,int lo,int hi){return (unsigned char)(v<lo?lo:(v>hi?hi:v));}
int main(){
  FILE*f=fopen("outputs.txt","w"); if(!f)return 2;
  // Independent inputs = original mesh perturbed per-seed within the observed
  // coordinate ranges. Pure random triangles make the rasterizer index outside
  // the frame and segfault the reference, so we perturb a known-valid mesh.
  for(int t={LO};t<{HI};t++){
    unsigned s=(unsigned)(t*2654435761u)+1;
    // rigid translation of the whole mesh (preserves triangle shape, so no
    // degenerate/winding-order violations) by a small per-seed (dx,dy).
    s=s*1664525u+1013904223u; int dx=(int)(s%11)-5; s=s*1664525u+1013904223u; int dy=(int)(s%11)-5;
    for(int i=0;i<NUM_3D_TRI;i++){
      tri[i]=triangle_3ds[i];
      tri[i].x0=clampc((int)triangle_3ds[i].x0+dx,0,208); tri[i].y0=clampc((int)triangle_3ds[i].y0+dy,0,255);
      tri[i].x1=clampc((int)triangle_3ds[i].x1+dx,0,208); tri[i].y1=clampc((int)triangle_3ds[i].y1+dy,0,255);
      tri[i].x2=clampc((int)triangle_3ds[i].x2+dx,0,208); tri[i].y2=clampc((int)triangle_3ds[i].y2+dy,0,255);
    }
    for(int x=0;x<MAX_X;x++)for(int y=0;y<MAX_Y;y++)out[x][y]=0;
    rendering_sw(tri,out);
    for(int x=0;x<MAX_X;x++)for(int y=0;y<MAX_Y;y++)fprintf(f,"%u\n",(unsigned)out[x][y]);
  }
  fclose(f);return 0;
}
''',
"digit-recognition": r'''
#include <stdio.h>
#include "typedefs.h"
void DigitRec_sw(const DigitType training_set[NUM_TRAINING*DIGIT_WIDTH],
                 const DigitType test_set[NUM_TEST*DIGIT_WIDTH],
                 LabelType results[NUM_TEST]);
static DigitType train[NUM_TRAINING*DIGIT_WIDTH];
static DigitType test[NUM_TEST*DIGIT_WIDTH];
static LabelType res[NUM_TEST];
int main(){
  FILE*f=fopen("outputs.txt","w"); if(!f)return 2;
  for(int t={LO};t<{HI};t++){
    unsigned long long s=(unsigned long long)(t*2654435761u)+1;
    for(int i=0;i<NUM_TRAINING*DIGIT_WIDTH;i++){ s=s*6364136223846793005ULL+1442695040888963407ULL; train[i]=s; }
    for(int i=0;i<NUM_TEST*DIGIT_WIDTH;i++){ s=s*6364136223846793005ULL+1442695040888963407ULL; test[i]=s; }
    for(int i=0;i<NUM_TEST;i++) res[i]=0;
    DigitRec_sw(train,test,res);
    for(int i=0;i<NUM_TEST;i++) fprintf(f,"%u\n",(unsigned)res[i]);
  }
  fclose(f);return 0;
}
''',
"spam-filter": r'''
#include <stdio.h>
#include "typedefs.h"
void SgdLR_sw(DataType data[NUM_FEATURES*NUM_TRAINING], LabelType label[NUM_TRAINING], FeatureType theta[NUM_FEATURES]);
static DataType data[NUM_FEATURES*NUM_TRAINING];
static LabelType label[NUM_TRAINING];
static FeatureType theta[NUM_FEATURES];
int main(){
  FILE*f=fopen("outputs.txt","w"); if(!f)return 2;
  for(int t={LO};t<{HI};t++){
    unsigned s=(unsigned)(t*2654435761u)+1;
    for(int i=0;i<NUM_FEATURES*NUM_TRAINING;i++){ s=s*1664525u+1013904223u; data[i]=(FeatureType)((s%1000)/1000.0f); }
    for(int i=0;i<NUM_TRAINING;i++){ s=s*1664525u+1013904223u; label[i]=(LabelType)(s&1); }
    for(int i=0;i<NUM_FEATURES;i++) theta[i]=0;
    SgdLR_sw(data,label,theta);
    for(int i=0;i<NUM_FEATURES;i++) fprintf(f,"%.17g\n",(double)theta[i]);
  }
  fclose(f);return 0;
}
''',
"face-detection": r'''
#include <stdio.h>
#include "typedefs.h"
void face_detect_sw(unsigned char Data[IMAGE_HEIGHT][IMAGE_WIDTH],
                    int result_x[RESULT_SIZE],int result_y[RESULT_SIZE],
                    int result_w[RESULT_SIZE],int result_h[RESULT_SIZE],int*result_size);
static unsigned char img[IMAGE_HEIGHT][IMAGE_WIDTH];
static int rx[RESULT_SIZE],ry[RESULT_SIZE],rw[RESULT_SIZE],rh[RESULT_SIZE],rsz;
int main(){
  FILE*f=fopen("outputs.txt","w"); if(!f)return 2;
  for(int t={LO};t<{HI};t++){
    unsigned s=(unsigned)(t*2654435761u)+1;
    for(int r=0;r<IMAGE_HEIGHT;r++)for(int c=0;c<IMAGE_WIDTH;c++){ s=s*1664525u+1013904223u; img[r][c]=(unsigned char)(s%256); }
    rsz=0; for(int i=0;i<RESULT_SIZE;i++){rx[i]=ry[i]=rw[i]=rh[i]=0;}
    face_detect_sw(img,rx,ry,rw,rh,&rsz);
    fprintf(f,"%d\n",rsz);
    for(int i=0;i<RESULT_SIZE;i++) fprintf(f,"%d %d %d %d\n",rx[i],ry[i],rw[i],rh[i]);
  }
  fclose(f);return 0;
}
''',
"optical-flow": r'''
#include <stdio.h>
#include "typedefs.h"
void optical_flow_sw(pixel_t frame0[MAX_HEIGHT][MAX_WIDTH],pixel_t frame1[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame2[MAX_HEIGHT][MAX_WIDTH],pixel_t frame3[MAX_HEIGHT][MAX_WIDTH],
                     pixel_t frame4[MAX_HEIGHT][MAX_WIDTH],velocity_t outputs[MAX_HEIGHT][MAX_WIDTH]);
static pixel_t f0[MAX_HEIGHT][MAX_WIDTH],f1[MAX_HEIGHT][MAX_WIDTH],f2[MAX_HEIGHT][MAX_WIDTH],
               f3[MAX_HEIGHT][MAX_WIDTH],f4[MAX_HEIGHT][MAX_WIDTH];
static velocity_t outv[MAX_HEIGHT][MAX_WIDTH];
int main(){
  FILE*f=fopen("outputs.txt","w"); if(!f)return 2;
  for(int t={LO};t<{HI};t++){
    unsigned s=(unsigned)(t*2654435761u)+1;
    #define FILL(A) for(int r=0;r<MAX_HEIGHT;r++)for(int c=0;c<MAX_WIDTH;c++){ s=s*1664525u+1013904223u; A[r][c]=(pixel_t)((s%1000)/1000.0f); }
    FILL(f0) FILL(f1) FILL(f2) FILL(f3) FILL(f4)
    for(int r=0;r<MAX_HEIGHT;r++)for(int c=0;c<MAX_WIDTH;c++){outv[r][c].x=0;outv[r][c].y=0;}
    optical_flow_sw(f0,f1,f2,f3,f4,outv);
    for(int r=0;r<MAX_HEIGHT;r++)for(int c=0;c<MAX_WIDTH;c++) fprintf(f,"%.17g\n%.17g\n",(double)outv[r][c].x,(double)outv[r][c].y);
  }
  fclose(f);return 0;
}
''',
}

APPS = {
    "3d-rendering":     {"top": "rendering_hw",          "integer": True,  "abs_tol": 0.0, "rel_tol": 0.0, "n": 20},
    "digit-recognition":{"top": "digitrec_kernel",       "integer": True,  "abs_tol": 0.0, "rel_tol": 0.0, "n": 5},
    "spam-filter":      {"top": "applyGradientUpdate",   "integer": False, "abs_tol": 1e-6, "rel_tol": 1e-4, "n": 5},
    "face-detection":   {"top": "face_detect_pyramid",   "integer": True,  "abs_tol": 0.0, "rel_tol": 0.0, "n": 5},
    "optical-flow":     {"top": "gradient_xy_calc",      "integer": False, "abs_tol": 1e-6, "rel_tol": 1e-4, "n": 3},
}


def compile_run(desc, kernel_files, extra_sources, driver_src, typedefs_text, build_dir, label):
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "driver.cpp").write_text(driver_src)
    (build_dir / "typedefs.h").write_text(typedefs_text)
    binary = build_dir / f"{label}_bin"
    cmd = ["g++", f"-std={desc['std']}", "-O0", "-w"]
    for fl in desc.get("_cxxflags", []):
        cmd.append(fl)
    for d in desc.get("defines", []):
        cmd.append(f"-D{d}")
    for h in desc.get("force_includes", []):
        cmd += ["-include", h]
    incs = [str(build_dir)] + [str((ROOT / d).resolve()) for d in desc.get("include_dirs", [])]
    for inc in incs:
        cmd += ["-I", inc]
    cmd += [str(build_dir / "driver.cpp")]
    cmd += [str(s) for s in extra_sources]
    cmd += [str(k) for k in kernel_files]
    cmd += ["-lm", "-o", str(binary)]
    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if comp.returncode != 0:
        return None, f"compile failed:\n{comp.stderr[-3000:]}"
    run = subprocess.run([str(binary)], cwd=str(build_dir), capture_output=True, text=True, timeout=3600)
    art = build_dir / "outputs.txt"
    if run.returncode != 0 or not art.exists():
        return None, f"run failed rc={run.returncode}:\n{run.stdout[-1200:]}\n{run.stderr[-1200:]}"
    return art.read_text(), "ok"


def compare(golden_txt, cand_txt, integer, abs_tol, rel_tol):
    g = golden_txt.split(); c = cand_txt.split()
    if len(g) != len(c):
        return False, None, f"length mismatch golden={len(g)} cand={len(c)}"
    max_abs = max_rel = 0.0; nfail = 0
    for a, b in zip(g, c):
        if integer:
            if a != b: nfail += 1
            continue
        fa, fb = float(a), float(b); d = abs(fa - fb)
        max_abs = max(max_abs, d); denom = abs(fa)
        if denom > 0: max_rel = max(max_rel, d/denom)
        if d > abs_tol and (denom == 0 or d/denom > rel_tol): nfail += 1
    return nfail == 0, (max_abs, max_rel), (f"{nfail} values exceed tolerance" if nfail else "")


def run_app(name):
    cfg = APPS[name]
    vj = json.loads((BM / name / "verify.json").read_text())
    desc = {"std": vj.get("std", "c++14"), "defines": vj.get("defines", []),
            "force_includes": vj.get("force_includes", []),
            "include_dirs": vj.get("include_dirs", []),
            "_cxxflags": vj.get("cxxflags", [])}
    frozen = FROZEN / name
    driver = DRIVERS[name].replace("{LO}", str(SEED_LO)).replace("{HI}", str(SEED_LO + cfg["n"]))
    tdef_bm = (BM / name / "src/sw/typedefs.h")
    if not tdef_bm.exists():
        for cand in [BM/name/"src/host/typedefs.h", BM/name/"typedefs.h"]:
            if cand.exists(): tdef_bm = cand; break
    tdef_frozen = frozen / "typedefs.h"
    wk = WORK / name
    ref_kernel = (ROOT / vj["original_kernel"]).resolve()
    g_txt, g_log = compile_run(desc, [ref_kernel], [], driver,
                               tdef_bm.read_text(), wk/"golden", "golden")
    gen_kernel = frozen / f"{cfg['top']}.cpp"
    sw_host = frozen / "sw_host.cpp"
    c_txt, c_log = compile_run(desc, [gen_kernel], [sw_host], driver,
                               tdef_frozen.read_text(), wk/"candidate", "candidate")
    r = {"app": name, "n_inputs": cfg["n"], "seed_window": [SEED_LO, SEED_LO+cfg["n"]],
         "golden_log": g_log, "candidate_log": c_log,
         "abs_tol": cfg["abs_tol"], "rel_tol": cfg["rel_tol"], "integer": cfg["integer"]}
    if g_txt is None or c_txt is None:
        r["status"] = "build_error"; return r
    ok, errs, detail = compare(g_txt, c_txt, cfg["integer"], cfg["abs_tol"], cfg["rel_tol"])
    r["status"] = "pass" if ok else "fail"; r["detail"] = detail
    if errs: r["max_abs_err"], r["max_rel_err"] = errs
    return r


def _apply_flags(desc, cxxflags):
    # store cxxflags so compile_run can use them
    d = dict(desc); d["_cxxflags"] = cxxflags; return d


def main():
    sel = sys.argv[1:] or list(APPS)
    out = []
    for name in sel:
        print(f"=== {name} ===", flush=True)
        r = run_app(name)
        print(json.dumps(r, indent=2), flush=True)
        out.append(r)
    (WORK / "rosetta_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
