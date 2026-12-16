# Ubuntu runner

## Setup

The reference system uses Ubuntu 26.04.1 x86-64, a Ryzen AI Max 390, a Radeon 8050S (gfx1151) and a 96 GiB graphics allocation. Use the stock AMD kernel driver, AC power and a non-root user with read/write access to `/dev/kfd` and a render node under `/dev/dri`. Check the active power profile and close other inference workloads.

Run commands from the repository root with Python 3.12+ including SQLite. On a minimal Ubuntu installation install the distribution packages as needed.

~~~sh
sudo apt-get install python3 curl ca-certificates libgomp1 libvulkan1 mesa-vulkan-drivers
ls -l /dev/kfd /dev/dri/renderD*
~~~

The job directory defaults to `~/geekom-8050s-v31` for compatibility with older runs. Direct Linux commands also accept the `RADEON_BENCH_HOME` environment variable. The optional Mac launcher uses the default location. Set aside about 100 GiB of free disk space for a fresh Q4/Q8 cache, with additional space if you also run HIP EP. The setup downloads a user-local ROCm runtime and leaves the kernel and graphics drivers unchanged.

~~~sh
# New systems only. Online download with size and SHA-256 checks.
python3 -I -u linux/assets.py fetch

# Existing systems can start here. Offline verification of both quants and device selection.
python3 -I -u linux/assets.py check
~~~

The [weight manifest](pins.json) pins two main shards per quantization and a shared Q8_0 MTP draft from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). The runner checks the model and engine digests, uses a private loopback server and verifies GPU placement. The initial SHA-256 checks can take time. The Ubuntu runners use a common lock so jobs sharing this directory wait for each other.

## MTP by workload

~~~sh
python3 -I -u linux/scenarios.py --job task-example1
~~~

There are 16 original prompts. Each scene has two English and two Chinese inputs. The odd IDs are English. Prompts and their hashes are saved with each run. They are synthetic fixtures, independent of the public quality set.

| Scene | Examples | Maximum generated tokens |
| --- | --- | ---: |
| Conversation | A quick meal, an outing, two fixed multi-turn histories | 512 |
| Writing | An email, an essay, fiction, a proposal | 1,024 |
| Code | Python intervals and CSV, TypeScript queue, SQLite reservations | 1,024 |
| Summarization | Fictional library reports with interim and final decisions, about 8K and 32K tokens in each language | 768 |

Summary documents are calibrated with the server tokenizer. Each language uses the same text across all configurations and rounds. Actual input counts include the chat template. Separate 8K and 32K results are available in `by_prompt.csv`.

- Compare UD-Q4_K_M and Q8_0 with no speculative decoding and with draft-mtp at a maximum depth of three. The same draft is used for both main models.
- Use llama.cpp b13304, ROCm 10.0.0, one slot, 40,960 context tokens, temperature zero, seed 8050, thinking disabled, prompt caching disabled per request and natural stopping.
- Run 16 prompts × 2 quants × 2 modes × 3 rounds = 192 measured requests. Warm-ups use a different prompt and are excluded. Block order varies by round and the starting prompt rotates. A shorter `--rounds 1` run measures 64 requests.
- Each record includes prompt and response hashes, token counts, finish reason, decode and prefill rates, wall time and draft counters. No response body is included in the checkpoint or report archive. Cache hits, mismatched prompt sizes, missing draft statistics for MTP and invalid rates invalidate the request and halt the run.

The report uses only complete off/on pairs for the same quantization, prompt and round. Acceptance is the sum of accepted draft tokens divided by the sum proposed. Plain mode has no acceptance rate. Decode is the median server-reported generation rate in tokens/s. Speedup is the median of the per-pair MTP/plain rate ratios. Time saved is the median of plain minus MTP request time, including prefill and local HTTP overhead. A positive value favors MTP.

`same_answer` counts identical response hashes. `matched_speedup` uses only those pairs. Capped replies remain in the table with separate counts for each mode. Two answers of different lengths can have different wall times at the same decode rate. Eight summary rows cover four scenes for both quants. Repeats measure variability on the same prompts, not independent samples of user behavior.

### Job control

Direct Linux runs print a job ID. To stop after the current request, create the corresponding stop marker. Remove it and reuse the same job ID, sources and round count to continue.

~~~sh
base="$${RADEON_BENCH_HOME:-$HOME/geekom-8050s-v31}"
touch "$base/task-example1.stop"
# After the process exits
rm -f "$base/task-example1.stop"
python3 -I -u linux/scenarios.py --job task-example1
# Rebuild the report without loading models
python3 -I linux/scenario_report.py "$base/results/task-example1"
~~~

On macOS build with `python3 tools/build_launcher.py`. Verify the SSH host in advance. The launcher sends only its own sources, starts a detached job and verifies the downloaded ZIP. The private login is supplied at runtime. Closing the Mac terminal leaves the remote job active.

| Mac command | Behavior |
| --- | --- |
| `bash GEEKOM-Workloads.command user@host` | Start the first run, attach to a running job or retrieve the latest archive. |
| `bash GEEKOM-Workloads.command user@host resume` | Monitor or retrieve only. |
| `bash GEEKOM-Workloads.command user@host stop` | Ask this workload to stop after the current request. Other jobs are untouched. |
| `bash GEEKOM-Workloads.command user@host retry` | Continue the last interrupted run using its stored code and checkpoints. |
| `bash GEEKOM-Workloads.command user@host new` | Start a fresh run once the previous one ends. |

A complete archive includes `report.html`, `summary.txt`, `summary.csv`, `by_prompt.csv`, `paired.csv`, `requests.csv`, prompts, metadata, observations and runner sources. The Mac retrieves it into a new `run-scenarios-*` folder under `~/Downloads/GEEKOM-8050S`.

## Reproduce the earlier experiments

| Command | Scope |
| --- | --- |
| `python3 -I -u linux/bench.py devices` | Enumerate Vulkan and ROCm devices. Fetches missing runtime components without model weights. |
| `python3 -I -u linux/bench.py all` | Reproduce all 35 Windows-compatible groups. Downloads additional assets, including the HIP EP model and DFlash2. Individual modes include `gpu`, `llama`, `vulkan`, `rocm` and `hip`. |
| `python3 -I -u linux/context.py Q4` | Full 84-request context sweep with MTP. Substitute `Q8` for the second run. Use `--profile scan` for just eight lengths or `--profile plain` for a no-draft control. |
| `python3 -I -u linux/quality/prepare.py` | Fetch and verify the five upstream datasets and build the 90-item public subset locally. |
| `python3 -I -u linux/quality/evaluate.py public` | Evaluate both models with MTP on that subset. |
| `python3 -I -u linux/quality/evaluate.py stress` | Evaluate both models with MTP on 90 original synthetic cases. No dataset downloads needed. |

Only setup, public dataset preparation and the platform suite fetch missing dependencies. The context, quality and workload runners use the local model cache. Quality combines exact checks with restricted, read-only SQL queries on in-memory fixtures. Generated Python is never executed. The [data notes](../data/README.md) explain the scoring rules, sensor units, historical retries and limitations.
