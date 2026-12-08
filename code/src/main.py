from config import *
from util import *
from explorer import *
from concurrent.futures import ThreadPoolExecutor
import sys

def llm_dse(c_code) -> bool:
    """Run the DSE loop. Returns True if at least one valid design was found."""
    designs = [(None, get_default_design(CONFIG_FILE))]
    explorer = Explorer(c_code, get_default_design(CONFIG_FILE).keys())
    point_budget = int(os.getenv("SHARPE_HLS_POINT_BUDGET", "32"))
    while explorer.proceed() and explorer.i_steps < point_budget:
        designs = designs[:point_budget - explorer.i_steps]
        compile_args = [(WORK_DIR, explorer.c_code, design, explorer.i_steps + i) for i, (_, design) in enumerate(designs)]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            merlin_results = list(executor.map(lambda args: eval_design(*args), compile_args))
        for i, merlin_result in enumerate(merlin_results):
            prev_design, design = designs[i]
            prev_hls_results, prev_hls_warnings = explorer.load_results(prev_design)
            curr_hls_results, curr_hls_warnings = merlin_result
            reflection = explorer.self_reflection(prev_design, design, prev_hls_results, prev_hls_warnings, curr_hls_results, curr_hls_warnings, explorer.get_index(prev_design), explorer.i_steps)
            pragma_warnings = explorer.analyze_warnings(curr_hls_warnings)
            explorer.record_history(design, curr_hls_results, pragma_warnings, reflection)
        if explorer.i_steps == 1 and not merlin_results[0][0]:
            diagnostic = "\n".join(merlin_results[0][1] or [])
            if any(marker in diagnostic for marker in ("functional unit", "not completely allocated", "Error in compilation",
                                                       "Simulation not terminated", "simulation does not end correctly",
                                                       "HLS timeout after")):
                print("[DSE] Source/backend-blocked baseline; returning diagnostics to repair instead of searching pragmas.", flush=True)
                break
        if explorer.i_iter >= MAX_ITER - 1 or explorer.i_steps >= point_budget:
            break
        updates = explorer.explore()
        if not updates:
            break
        designs = [(design, {**design, pragma_name: pragma_value}) for design, pragma_name, pragma_value in updates]

    valid = [x for x in explorer.exploration_history
             if x["result"] and not is_timeout(x["result"]) and is_valid(x["result"])]
    if not valid:
        return False
    best = min(valid, key=lambda x: get_perf(x["result"]))
    source_dir = Path(WORK_DIR) / str(best["i_step"]) / "src"
    source = str(next(p for p in [source_dir/(KERNEL_NAME+".c"), source_dir/(KERNEL_NAME+".cpp")] if p.exists()))
    with open(os.path.join(WORK_DIR, "best_design.json"), "w") as fh:
        json.dump({"step": best["i_step"], "design": best["design"],
                   "result": best["result"], "source": os.path.abspath(source)}, fh, indent=2)
    return True

if __name__ == "__main__":
    print_config()
    c_code = open(C_CODE_FILE, "r").read()
    success = llm_dse(c_code)
    if not success:
        print("[DSE] No valid synthesizable design found after all iterations. Exiting with code 1.")
        sys.exit(1)
    sys.exit(0)
