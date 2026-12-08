# SHARPE

**Software–Hardware Agentic Repair and Partitioning Engine**

SHARPE partitions C/C++ applications into a software host and a hardware kernel,
checks application behavior with native execution, and uses Bambu HLS and
Verilator RTL co-simulation to guide repair and loop-unrolling exploration.
The DSE implementation builds on [LLM-DSE](https://github.com/Nozidoali/LLM-DSE).

This repository contains the implementation, the nine applications evaluated in
the paper, accepted SHARPE designs, and final experimental measurements.

## Layout

| Path | Purpose |
| --- | --- |
| `code/run_full_sharpe.py` | Run the full pipeline on the nine paper applications |
| `code/sharpe.py` | Mapping, verification, repair and partition refinement |
| `code/src/` | Inner DSE agents, prompts and Bambu adapter logic |
| `code/oneshot_baseline.py` | Single-pass generation baseline |
| `code/hotspot_baseline.py` | Profiling-guided extraction baseline |
| `code/compute_share.py`, `code/asic_eval.py` | Instruction-share and ASIC-area evaluation |
| `code/benchmarks/` | Prepared inputs, verification drivers, reference sources and required datasets |
| `code/evaluation/independent_inputs/` | Native tests on 118 independent inputs |
| `code/tests/` | Pipeline regression tests |
| `artifacts/designs/` | Final host/kernel code and required headers: 9 Sol and 8 Luna designs |
| `artifacts/results/` | Main results, DSE measurements, run configuration and independent-input results |

## Setup

Requirements: Python 3.10 or newer (Python 3.9 cannot parse the `X | None`
annotations), a C/C++ compiler available as `g++`, and Docker for HLS, RTL
co-simulation and profiling. Model generation requires an OpenAI API key
with access to the configured model.

```bash
cd code
python3.13 -m venv .venv   # any Python 3.10+
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# Set OPENAI_API_KEY in .env.
```

Run the following commands from `code/`. Benchmark paths are relative to this
directory. Required reference sources and inputs are included.

```bash
docker pull agostini01/soda
docker run --rm --platform linux/amd64 agostini01/soda bambu --version
```

The recorded experiments used Bambu revision `c2ba6936` and Docker image ID
`sha256:108c3a7602d6735158e131f576b4841a423b4657dd5681dcdfd12a01b8c37632`.
The image tag is mutable; a newly pulled image may differ. Apple Silicon executes
the HLS backend under x86 emulation.

## Run the pipeline

Preview all nine commands without API calls or synthesis:

```bash
python run_full_sharpe.py --outer-iters 3 --dry-run
```

Run one application, a comma-separated selection, or all nine:

```bash
python run_full_sharpe.py --benchmarks 3d-rendering --outer-iters 3
python run_full_sharpe.py --benchmarks 3d-rendering,digit-recognition --outer-iters 3
python run_full_sharpe.py --outer-iters 3
```

Use `--model gpt-6-luna` to select the other evaluated model. New outputs are
written to `runs_full/`. Runs make paid API calls and may take hours. Run
campaigns serially because the pipeline stages headers in the working directory.
The evaluated applications are listed in [benchmark notes](code/benchmarks/README.md).

## Baselines and measurements

Single-pass generation uses the model configured in `.env`:

```bash
python oneshot_baseline.py --benchmark 3d-rendering --out runs/oneshot
```

For profiling-guided extraction, build the profiling container first. The
profiling utilities run this image as `linux/arm64`, matching the recorded host:

```bash
docker build --platform linux/arm64 -t sharpe-callgrind:1 -f evaluation/Dockerfile.profile .
python hotspot_baseline.py --benchmark 3d-rendering --out runs/profiling
```

`compute_share.py` measures instruction coverage of a selected host/kernel pair.
`asic_eval.py` synthesizes a selected kernel with Yosys/Nangate45; its result is
pre-place-and-route cell area. Both scripts describe their arguments in the
module documentation. Their results do not measure board-level acceleration.

## Validation

```bash
python -m unittest discover -s tests
python evaluation/independent_inputs/indep_hetero.py
python evaluation/independent_inputs/indep_rosetta.py
```

The independent tests reuse the frozen Sol designs in `artifacts/designs/sharpe_sol/`
and write new native results under `runs/independent_inputs/`. They do not call
an LLM or run HLS. Regression tests mock external API and backend calls.

## Published results

- [Summary CSV](artifacts/results/summary.csv) and [JSON](artifacts/results/summary.json):
  36 full/single-pass runs and nine profiling-reference cases, including failures.
- [Full-run measurements](artifacts/results/full_runs.json): 18 SHARPE runs with
  iteration counts, selected kernels, DSE points, synthesis metrics and configuration.
- [Independent-input results](artifacts/results/independent_inputs.json):
  nine Sol designs evaluated on 118 native inputs.
- [Experiment settings](artifacts/results/configuration.json): recorded models,
  budgets, tool identity, per-run co-simulation timeouts and pricing.

SHARPE passes 9/9 applications with Sol and 8/9 with Luna; single-pass generation
passes 7/9 and 5/9, and profiling-guided extraction passes 5/9. These are single-run
observations. RTL cycles cover hardware calls on the evaluation workload, not
CPU execution or host-device transfers. Independent-input checks are native only.

The summary includes corrected Sol single-pass 3D generation cost and final
re-evaluation timing. API cost is the recorded token count multiplied by OpenAI's
standard per-token prices; cache-write charges are not included. Hosted model
identifiers are not immutable snapshots, so reruns need not reproduce the exact generated code or numerical outcomes.

Each accepted design directory contains only its final kernel, software host,
required headers and `design.json`, which records the selected configuration,
verification outcome and SHA-256 hashes of the delivered code.

## Attribution

The upstream LLM-DSE MIT notice is retained in [LICENSE](LICENSE).
Rosetta and HeteroBench sources retain their own notices under
[`code/benchmarks/LICENSES/`](code/benchmarks/LICENSES/); imageLib retains its
copyright notice beside the source. See the benchmark notes for source revisions
and input preparation.
