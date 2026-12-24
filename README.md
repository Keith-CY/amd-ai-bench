# amd-ai-bench

A single binary that benchmarks local AI on AMD Radeon and Ryzen AI systems running Linux. It detects the GPU, fetches and verifies a pinned llama.cpp and model weights, measures ROCm and Vulkan side by side and writes a self-contained HTML report. Results can be added to the public board, the [AMD AI Arena](https://ezcook.de/amd-ai-bench/).

## Install

The command is `aab`.

~~~sh
cargo install amd-ai-bench --locked                # from crates.io
brew install Keith-CY/tap/amd-ai-bench             # Homebrew, on Linux or macOS
nix run github:Keith-CY/amd-ai-bench -- probe      # Nix, without installing
nix profile install github:Keith-CY/amd-ai-bench   # Nix, installed
~~~

Each [release](https://github.com/Keith-CY/amd-ai-bench/releases) also carries a static Linux x86_64 binary with a checksum. On NixOS, add the flake as an input and put `inputs.amd-ai-bench.packages.${pkgs.system}.default` in `environment.systemPackages`.

Measuring needs Linux on an AMD machine. On other systems the tool still builds the board, shows a finished run and previews the dashboard (`aab demo`).

## Use

~~~sh
aab probe                 # firmware, kernel, memory split, GPU, sensors
aab models                # pinned models and whether each fits
aab run                   # quick preset: about ten minutes per model
aab run --preset standard # longer rounds, concurrency to 32, long inputs, soak, llama-bench
aab run --tests openloop,conversation   # opt-in: fixed arrival rates, one growing chat
aab run --models quant    # both precisions of the same model, compared in the report
aab run --tests image --image-only      # image generation with stable-diffusion.cpp, ROCm and Vulkan
aab run --tests sweep                   # thread counts and batch sizes, and a CPU-only baseline
aab run --endpoint http://localhost:11434/v1   # measure a server you started: Ollama, FastFlowLM, vLLM, ...
aab run --model ~/models/my-model-Q4_K_M.gguf   # your own GGUF file (first part of a split model); repeatable
aab run --model hf:<owner>/<repo>:Q4_K_M        # or one from Hugging Face; also hf:<owner>/<repo>/<file.gguf>
aab run --engine-dir ~/llama.cpp/build/bin --engine-backend vulkan   # your own llama.cpp build: vulkan, rocm or cpu
aab run --replay requests.jsonl                  # time your own recorded requests; only sizes, times and reply checksums are kept
aab engines               # servers already running on this machine: Ollama, LM Studio, vLLM, llama.cpp, ...
aab run --theme quiet                   # dashboard look: panel (default), quiet or score; --ui off prints plain lines
aab demo                                # preview the dashboard with made-up numbers, no GPU needed
aab run --yes                           # skip the page that shows the plan (models, engines, time) before a run
aab run --also-endpoint http://localhost:11434/v1   # after the built-in engines, also measure a server you started
aab status                              # one line about the run in progress; `watch` follows it read-only, `top` shows only the GPU counters
aab summary <run folder>  # show a finished run's summary page again; rewrites card.svg and table.md
aab compare <before> <after>   # two runs side by side: what clearly changed
aab pair <url> <url> --names gpu,npu   # two servers you started: each alone, beside a memory load, and both at once
aab submit <run folder>   # check a run and write its arena submission file; uploads nothing
aab arena <submissions> <site>   # build the static leaderboard
~~~

With `--endpoint` the tool measures the model a local server is hosting, so any engine and any model can be compared on the same machine. The server must be on this machine and report token counts. The engine is recognised where it can be (llama.cpp, Ollama, FastFlowLM, LM Studio, vLLM); `--endpoint-name` names it otherwise, and `--endpoint-channel rocm|vulkan|cpu|npu` says how it reaches the hardware. A result is listed as engine and channel, for example `ollama · ROCm` or `fastflowlm · NPU`. What the tool cannot read from another engine's log is shown as that engine's own claim, not as a verified fact. With `--tests context` (or the standard preset) it also sends long inputs of growing size, each a first time, then again unchanged, then with a follow-up question after its reply, and says whether the second send and the follow-up were answered from what the server had already read; sizes go up to `--max-context` and stop at the first one the server does not accept.

`aab pair` is for a chip whose CPU, GPU and NPU share one memory bus: start one server on each (for example llama.cpp on the GPU and FastFlowLM on the NPU) and give both addresses. Each is measured alone, then beside 1, 2 and 4 threads that copy memory (`--memory-load`, 0 for none), then both at once; the table says how much of its reading and writing speed each keeps, and how much memory traffic the load keeps beside it. `pair.json` also holds package power and GPU use for every point. `aab compare` reads two run folders and marks a value as better or worse only when the two runs' lowest-to-highest ranges do not overlap and the medians are at least 10% apart (`--floor`): two runs of the same thing can differ by several percent.

`--replay` takes a file with one chat-completions request body per line, as an application sent it, and sends the requests unchanged: one after another, then several at a time (`--replay-concurrency 1,4`), optionally with a pause between them (`--replay-gap 0,10`). It reports requests a minute, the wait for the first word, tokens a second, how much input the engine reused, and whether two engines gave the same reply. The requests and replies are not stored and not shown on the dashboard; results hold sizes, times and a checksum of each reply. It works with the built-in engines and with `--endpoint`. These figures describe your file, so compare them with each other, not with the fixed tests. [docs/replay-example.jsonl](docs/replay-example.jsonl) is a made-up file of twelve requests to try it with.


### What a run looks like

All but the last two pictures were captured from a real terminal on the reference host, a Radeon 8050S with 96 GiB. The colours are the terminal's own.

Before a run, a page shows what will be measured and how long it takes. `a` adds a model file or a Hugging Face model, `e` adds a llama.cpp build of your own or a server that is already running:

![The plan page](docs/screenshots/plan.png)

During a run: the steps of the current model, tokens per second, one row per simulated user, the GPU counters, what the engine did and the text being written:

![The live dashboard with eight users](docs/screenshots/live.png)

A server you started is measured the same way. Here Ollama, left at its defaults, answers one user at a time:

![A run against Ollama](docs/screenshots/server.png)

The image test has its own view: one row per picture, the denoising step of the one being drawn, steps per second and the prompt.

![The image generation view](docs/screenshots/image.png)

Every other test puts its own rows where the users were: the wait at each input size, cold and cached; the speed kept during a soak; right answers per subject; each arrival rate of the open-loop test; each turn of a chat; each setting of a scan; each batch of an embedding model. When a test ends, its one number stays on the steps list, and the summary page says it in a sentence.

![The quality test](docs/screenshots/quality.png)

![The soak test](docs/screenshots/soak.png)

![The chat test](docs/screenshots/chat.png)

![The summary after those tests](docs/screenshots/summary-tests.png)

A model on the NPU has its own counters. The NPU has no load figure, so the view shows whether it is powered on, with the GPU's load beside it: on an NPU run the GPU should stay idle.

![The NPU view](docs/screenshots/npu.png)

After a run: the comparison, what is worth saying about it, and the files. `aab summary <run folder>` shows this page again.

![The summary page](docs/screenshots/summary.png)

`card.svg` is written next to the report, 1200 by 675, for a post:

![The share card](docs/screenshots/card.png)

The last two pictures use the made-up numbers of `aab demo`. A narrow or upright window gets the same boxes one under another, and `--theme score` and `--theme quiet` are two other looks ([score](docs/screenshots/theme-score.png), [quiet](docs/screenshots/theme-quiet.png)):

![The dashboard in a narrow window](docs/screenshots/narrow.png)

The dashboard needs a terminal of at least 80 by 22 characters, or 60 by 30 for an upright window. At 116 columns or more the boxes sit side by side; in a narrower window of 30 rows or more they are stacked; otherwise the quiet look is used. Text in a terminal is drawn by the terminal, so it is as sharp as the screen. `q` stops after the current model, `t` switches the look, `o` hides the text. When output goes to a file or a pipe, or the window is smaller than that, the tool prints one plain line per result. When the tool is not the terminal's foreground job, for example under `timeout`, it draws but does not read keys. The dashboard redraws four times a second on its own thread and the request path only updates a few counters; its live figure is an on-screen estimate, and every reported number still comes from the request records.

All dependencies are pure Rust, so a C compiler is needed only as the linker for build scripts. Downloads use the system `curl`. The ROCm backend needs an extracted ROCm distribution, passed with `--rocm-runtime` or found as a `runtime-*` folder next to a `--search` path. When there is none, the distribution pinned for the GPU family in [`localbench/runtimes.json`](localbench/runtimes.json) is downloaded, checked against its SHA-256 and unpacked under `~/amd-ai-bench`; `--offline` forbids the download. The two opt-in tests, the precision comparison and the runtime download are unit-tested against a scripted server and have not yet run on the reference host. Timing follows the metric definitions of NVIDIA AIPerf 0.15. Each cell records what the engine actually placed on the GPU, and a cell that fails is reported as failed, never rerun on another backend.

[`localbench/`](localbench/README.md) is the earlier Python prototype of the same core. The Rust tool reads its two registry files.


## Radeon 8050S measurements

Single-machine measurements of Qwen4-35B-A3B and Qwen3.8-Flash-Next on an AMD Ryzen AI Max 390 with Radeon 8050S graphics, 128 GB of unified memory and a 96 GiB graphics allocation. The repository contains the Windows v3.1 tools, the Ubuntu runners, and [audited measurement tables](data/README.md). All runners write results locally.

## What we measured

### Qwen4-35B-A3B

| Experiment | Observed on this system | Evidence |
| --- | --- | --- |
| Windows 11 vs Ubuntu 26.04.1 | With the same Q4 GGUF and ROCm + MTP, Ubuntu decoded 5.5–9.4% faster across the three input sizes. | [35 groups](data/2026-12-16/platform/compare.csv) |
| Q4 vs Q8 on Ubuntu | At 2,048 input and 512 output tokens, median decode was 72.50 vs 67.84 tokens/s. Both ran at 262,144 input tokens. | [28 paired groups](data/2026-12-16/context/groups.csv) |
| Answer quality | Q4 and Q8 passed 73 and 74 of 90 selected public questions. Both passed 73 of 89 after removing one ambiguous item. | [Scores and sensitivity checks](data/2026-12-17/quality/scores.csv) |
| MTP by workload | MTP increased median paired decode rates by 78–80% on code, 57–63% on summaries, 15–18% in conversation and 9–14% in writing. | [96 paired trials](data/2026-12-17/workloads/README.md) |

The platform and context sweeps used a fixed synthetic coding task. The workload experiment uses natural stopping with output limits. All 24 MTP code replies reached the 1,024-token ceiling, so the code rates describe sustained generation. The quality sets are small, custom selections. These measurements do not establish parity with another GPU or general accuracy across tasks.

### Qwen3.8-Flash-Next

With UD-IQ4_XS on Vulkan and MTP off, decode fell from **29.28 tokens/s at 512 input tokens** to **20.48 at 262,144**. At the largest size, the median wait for the first token was 15 min 38 s with prompt reuse disabled. All three trials processed the full input and generated 128 tokens in a 264,192-token YaRN window. Both ROCm startup attempts timed out.

[Seven input sizes and measurement protocol](data/2026-12-19/qwen38-flash-next/README.md) · [21 requests](data/2026-12-19/qwen38-flash-next/requests.csv) · [Summary](data/2026-12-19/qwen38-flash-next/summary.csv)

## Windows

For the Qwen4 suite, download the [source ZIP](https://github.com/Keith-CY/amd-ai-bench/archive/refs/heads/main.zip), extract the entire folder to a writable location and double-click a numbered launcher. The original file names, cache locations and v3.1 protocol are preserved. Run one test at a time on AC power.

| Launcher | Scope |
| --- | --- |
| `1-GPU.cmd` | Vulkan clpeak only. No model weights. |
| `2-All.cmd` | Full 35-group suite. About 80 GB of downloads on a fresh setup. |
| `3-TPS.cmd` | Inspect previous HIP EP timings or run an offline follow-up from the cache. |
| `4-llama.cmd` | llama.cpp with both Vulkan and ROCm, including plain, MTP and DFlash2. |
| `5-HIP.cmd` | AMD HIP EP with ONNX INT4, including sustained and batch tests. |
| `6-Vulkan.cmd` | Only the llama.cpp Vulkan groups. |
| `7-ROCm.cmd` | Only the llama.cpp ROCm groups. |

The launcher uses 64-bit Python 3.10+ or a verified portable interpreter. [Windows instructions](README.txt) · [Timing details](TPS-README.txt)

## Ubuntu

For the Qwen4 suite, use a regular account with GPU access and Python 3.12+. The runner checks for this CPU and GPU configuration. See [setup, cache reuse and run controls](linux/README.md) before the first download.

~~~sh
# One-time online setup for the Q4/Q8 runs. Skip if already staged.
python3 -I -u linux/assets.py fetch
# Verify the local models and engine, then run the offline workload comparison.
python3 -I -u linux/assets.py check
python3 -I -u linux/scenarios.py
~~~

On a Mac you can build a standalone SSH launcher from the checkout. The Ubuntu machine needs the staged cache and an existing trusted SSH connection. Replace `user@host` with the Ubuntu login.

~~~sh
python3 tools/build_launcher.py
bash GEEKOM-Workloads.command user@host
~~~

The launcher retrieves the local HTML report and CSV files, verifies the ZIP checksum and stores everything under `~/Downloads/GEEKOM-8050S/`. Running the same command again reconnects or fetches the last result.

## Reproduce or audit

The scripts use the Python standard library. No GPU or model downloads are needed for these checks. Run the Unix-specific tests on Linux. The HTTP fixture needs permission to bind a loopback port and the native ABI fixture needs a C compiler on Linux.

~~~sh
python3 -I tools/verify_data.py
python3 -I linux/test_scenarios.py
python3 -m unittest discover -s tests
~~~

The public tables omit raw answers, user and host identifiers, full logs, and third-party question bodies. Model files and downloaded datasets remain in local caches. The [source manifest](linux/quality/sources.json) records the upstream revisions and hashes. Review new results before publishing them. Local archives can include device information and diagnostic logs.
