import os, dotenv
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_client import configured_model
import argparse

from datetime import datetime
DATE_STR = datetime.now().strftime("%Y%m%d_%H%M%S")

# Load environment variables
dotenv.load_dotenv()


# parse arguments
parser = argparse.ArgumentParser(description='DSE for HLS')
parser.add_argument('--benchmark', type=str, default="kernel_ready_for_dse", help='benchmark name')
parser.add_argument('--folder', type=str, default="./data/sharpe_run", help='folder name')
parser.add_argument('--max-iter', type=int, default=500, help='max DSE iterations (default: 500)')
args = parser.parse_args()

# Control factors
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEVICE = os.getenv("DEVICE")
DEBUG: bool = False
BENCHMARK: str = args.benchmark
WORK_DIR: str = os.getenv("WORK_DIR") + f"/work_{BENCHMARK}_{DATE_STR}"
OPENAI_LOGFILE = f"{WORK_DIR}/openai.log"
TIME_LOGFILE = f"{WORK_DIR}/time.log"
CONFIG_LOGFILE = f"{WORK_DIR}/config.json"
C_CODE_FILE: str = os.path.join(args.folder, f"{BENCHMARK}.c")
CONFIG_FILE: str = os.path.join(args.folder, f"{BENCHMARK}.json")
COMPILE_TIMEOUT_MINUTES: int = 60
COMPILE_TIMEOUT: int = COMPILE_TIMEOUT_MINUTES * 60

# Debug mode
DEBUG_OPENAI: bool = False # If we use human response to debug
AUTO_BEST_DESIGN: str = "AGENT" # {"BASE": sort + valid + top 1, "HEU": sort + prune + tile + top k, "AGENT": use openai agent}
AUTO_OPTIMIZER: bool = False # Automatically optimize the design
AUTO_REFLECTION: str = "BASE" # {"BASE": no reflection, "HEU": filter hisotry, "AGENT": use openai agent}
AUTO_ARBITRATOR: bool = False # Automatically choose the best pragma
AUTO_WARNING_ANALYSIS: bool = os.getenv("SHARPE_NON_LLM_DSE") != "1" # Automatically analyze the warnings

PRINT_WARNINGS: bool = True

EXPLORER_TIMEOUT: int = 8 * 3600 # 8 hours

if not os.path.exists(WORK_DIR): os.makedirs(WORK_DIR)

# write the config file
import json
open(CONFIG_LOGFILE, "w").write(json.dumps({
	"DEVICE": DEVICE,
	"BENCHMARK": BENCHMARK,
	"WORK_DIR": WORK_DIR,
	"OPENAI_LOGFILE": OPENAI_LOGFILE,
	"TIME_LOGFILE": TIME_LOGFILE,
	"CONFIG_LOGFILE": CONFIG_LOGFILE,
	"C_CODE_FILE": C_CODE_FILE,
	"CONFIG_FILE": CONFIG_FILE,
	"COMPILE_TIMEOUT": COMPILE_TIMEOUT,
	"DEBUG_OPENAI": DEBUG_OPENAI,
	"AUTO_BEST_DESIGN": AUTO_BEST_DESIGN,
	"AUTO_OPTIMIZER": AUTO_OPTIMIZER,
	"AUTO_REFLECTION": AUTO_REFLECTION,
	"AUTO_ARBITRATOR": AUTO_ARBITRATOR,
	"AUTO_WARNING_ANALYSIS": AUTO_WARNING_ANALYSIS,
}))


# Some constants:
RESULT_KEYS = ["cycles", "lut utilization", "FF utilization", "BRAM utilization", "DSP utilization", "URAM utilization"]

GPT_MODEL = configured_model("dse")

MODEL = GPT_MODEL

NUM_BEST_DESIGN_CANIDATES = 20
SELF_REFLECTION_WORD_LIMIT = 1
SELF_REFLECTION_LIMIT = 1
SELF_REFLECTION_LENGTH = 10

# DSE
MAX_ITER = args.max_iter
NUM_BEST_DESIGNS = 2
NUM_OPTIMIZATIONS = 3
NUM_CHOSENS = 8
MAX_WORKERS = int(os.getenv("SHARPE_MAX_WORKERS", "1"))
if MAX_WORKERS < 1:
    raise ValueError("SHARPE_MAX_WORKERS must be positive")

def print_config():
	print(f"-"*80)
	print(f"OPENAI_LOGFILE: {OPENAI_LOGFILE}")
	print(f"DEVICE: {DEVICE}")
	print(f"DEBUG: {DEBUG}")
	print(f"BENCHMARK: {BENCHMARK}")
	print(f"WORK_DIR: {WORK_DIR}")
	print(f"C_CODE_FILE: {C_CODE_FILE}")
	print(f"CONFIG_FILE: {CONFIG_FILE}")
	print(f"COMPILE_TIMEOUT: {COMPILE_TIMEOUT}")
	print(f"MAX_ITER: {MAX_ITER}")
	print(f"-"*80)

# Source-Level Repair instruction appended to warning_analysis prompts.
# When Bambu reports structural / syntax errors the LLM can respond with a
# full corrected C function instead of the usual JSON pragma update.
REPAIR_INSTRUCTION = (
    "IMPORTANT — Source-Level Repair Protocol:\n"
    "If the Bambu HLS log shows C-syntax errors, unsupported constructs, undeclared "
    "identifiers, or structural synthesizability issues that CANNOT be fixed by "
    "adjusting pragma values alone, you MUST rewrite the C function directly.\n"
    "Output the complete corrected C function inside a fenced block exactly like this:\n"
    "```c\n// full corrected function here\n```\n"
    "If the issue can be resolved purely by tuning pragma values, output the normal "
    "JSON response instead. Do NOT mix a code block and a JSON object in the same reply."
)

# Prompts
KNOWLEDGE_DATABASE = {
	'general': [
		f"Here is some knowledge about the HLS pragmas you are encountering:",
		f"  (1) The pragmas only affect the next for loop after the pragma.",
		f"  (2) The pragma placeholders are __PARA__LX, __PIPE__LX, and __TILE__LX, where LX is the loop label and X is an integer.",
		f"  (3) The backend is Bambu HLS (open-source). Pragma values are translated as follows before synthesis:",
		f"        __PARA__LX = N  →  #pragma HLS unroll factor=N  (N=1 means no unrolling)",
		"        Enabled loop pipeline options are unsupported; use the unroll search space.",
		"        Legacy flatten is unsupported; it is not a Bambu loop-pipeline operation.",
		f"        __PIPE__LX = off →  no pipeline pragma applied",
		f"        __TILE__LX = N  →  loop-tiling annotation (no direct Bambu pragma; affects memory access pattern)",
	],
	'best_design': [
		f"Here is some information about the best design:",
		f"	(1) A design is performance-wise better if it has a lower cycle count and resource utilization under 80%.",
		f"	(2) When the cycle count is the same, you should choose the design with lower resource utilization.",
		f"	(3) Note that the resource utilization is calculated by the max of LUT, FF, BRAM, DSP, and URAM utilization.",
		f"	(4) When the performances are similar, you should choose the design with more room for improvement.",
		f"	(5) Besides all the metrics above, you should priority the design that has more remaining search spaces left).",
		f"	(6) Don't choose useless design in the database."
	],
	'best_design_tile':[
		f"Here is some information about the best design suitable for the tile pragma:",
		f"	(1) Prioritize the design that has resource over utilization (>80%).",
		f"	(2) If there are multiple design that over utilize the resource, prioritize the one with lower resources.",
	],
	'parallel': [
		f"Here is some knowledge about the __PARA__LX pragma (maps to #pragma HLS unroll factor=N in Bambu):",
		f"  (1) The unroll pragma causes Bambu to replicate the loop body N times and execute iterations in parallel.",
		f"  (2) Factor=1 means no unrolling (loop executes sequentially); higher factors increase parallelism.",
		f"  (3) Increasing the unroll factor reduces the cycle count roughly proportionally but increases DSP, FF, and LUT utilization.",
		f"  (4) The factor must evenly divide the loop trip-count for a clean unroll; otherwise Bambu adds a remainder loop.",
		f"  (5) Very large factors (approaching the full trip-count) may cause long synthesis times or resource overflow.",
	],
	'tile': [
		f"Here is some knowledge about the __TILE__LX pragma (loop-tiling annotation for Bambu):",
		f"  (1) The tile pragma restructures the loop into an outer tile loop and an inner element loop.",
		f"  (2) Tiling improves data locality and can reduce memory-bandwidth pressure, indirectly lowering cycle count.",
		f"  (3) Because Bambu has no direct tile pragma, tiling is expressed through the loop structure; setting TILE=1 leaves the loop unchanged.",
		f"  (4) When resources are over-utilized, increasing the tile factor (while reducing PARA) can trade parallelism for lower resource use.",
	],
	'pipeline': [
        "Loop pipeline/flatten is unsupported by this Bambu adapter. Do not propose it.",
        "Bambu function pipelining has different semantics and requires a separately validated backend.",
    ],
	'arbitrator': [
		f"To make a better decision, here is some information about the preference:",
		f"  (1) Prioritize optimizing the __PARA__ (unroll) pragma first — it has the largest impact on cycle count in Bambu.",
		"  (2) Do not propose loop pipeline or flatten; this Bambu adapter supports loop unrolling only.",
		f"  (3) If both PARA and PIPE are optimised, consider __TILE__. Tiling mainly helps memory access patterns; prefer TILE=1 as the safe default unless you see memory-bandwidth warnings.",
		f"  (4) By default, setting __TILE__ to 1 is preferable.",
		f"  (5) By default, setting __PIPE__ to off is preferable.",
	],
	'reflection': [
		f"The reflection you generated should be general enough to help optimizing the pragmas' value in the next design iteration.",
		f"Meaning that, you should avoid include specific values in the reflection to avoid overfitting.",
		f"Some examples of reflection questions are:",
		f"  (1) What was the change in the design and how did that affect the performance, resource utilization and compilation time?",
		f"  (2) What was the difference in the two sets of warnings? Did the change in pragma value affect the warnings?",
		f"  (3) What was the major differences in the two results? How did the change in pragma value affect the results?",
		f"  (4) How would you explain the change in the performance, resource utilization and compilation time given the code structure?",
	],
	'pruning_reflection': [
		f"For a DSE problem:",
		f"	(1) Exact same cycles and resource utilization mean this design is useless.",
  		f"	(2) Significant changes in the cycles, resource utilization and compilation time no matter improvement or worsening mean this design is useful.",
		f"	(3) Design that has compilation timeout could also be considered useful."
	],
	"warning_analysis": [
        f"The HLS backend is Bambu. Common Bambu warnings to watch for include:",
        f"  - 'unroll factor N does not evenly divide loop trip count' → the __PARA__ factor for that loop does not divide the loop bound; reduce the factor to an exact divisor.",
        "  - Legacy loop-pipeline/flatten directives are unsupported by this adapter; regenerate the design space rather than rewriting the kernel to satisfy them.",
        f"  - 'unbounded loop' → Bambu cannot statically determine loop bounds; ensure loop bounds are constants or annotate with fixed trip-count.",
        f"For each warning, assign it to the pragma most likely responsible and suggest a corrective action.",
        REPAIR_INSTRUCTION,
 	],
	"objective": [
        f"The objective is to optimise performance: minimise the total RTL co-simulation cycle count of the HW top over the whole application run (all calls), reported as `cycles`. `static control steps` is the static schedule length of the top function and is NOT latency."
	],
}

def REGULATE_OUTPUT(output_type: str, *args):
	if output_type == "index list":
		n_total, n_output = args
		return f"You must skip the reasoning and output a list of integer values separated by ',' and the values should range from 0 to {n_total} representing the top {n_output} choices among the given options."
	else:
		raise NotImplementedError(f"Output type {output_type} is not implemented.")

# Constants:
KERNEL_NAME: str = "top"
