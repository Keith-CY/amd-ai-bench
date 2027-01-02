# Commands

Every command and option of `aab`, with what each test does. The short version is in the [README](../README.md).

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

## Commands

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
aab run --endpoint http://localhost:8080/v1 --tests shapes   # the concurrency levels again with a short prompt and with a shared start, two ways
aab run --loom ~/models/Qwen4-35B-A3B   # start AMD's Loom server on a package loom-fetch installed, and measure it
aab run --loom ~/models/Qwen4-35B-A3B --loom-draft-depth 0   # the same with the model card's token drafting turned off
aab run --model ~/models/my-model-Q4_K_M.gguf   # your own GGUF file (first part of a split model); repeatable
aab run --model hf:<owner>/<repo>:Q4_K_M        # or one from Hugging Face; also hf:<owner>/<repo>/<file.gguf>
aab run --engine-dir ~/llama.cpp/build/bin --engine-backend vulkan   # your own llama.cpp build: vulkan, rocm or cpu
aab run --replay requests.jsonl                  # time your own recorded requests; only sizes, times and reply checksums are kept
aab run --tensors-on-gpu 'per_layer_token_embd\.weight'   # put tensors the engine keeps in system memory on the GPU; filed apart from the fixed configuration
aab run --model ~/models/Qwen4-35B-A3B-Q4_K_M.gguf --draft-mtp ~/models/mtp-Qwen4-35B-A3B-Q8_0.gguf   # draft tokens with the model's MTP head; filed apart too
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
aab arena <submissions> <site>   # build the static site: the board in <site>/amd/, a landing page at the top
~~~

With `--endpoint` the tool measures the model a local server is hosting, so any engine and any model can be compared on the same machine. The server must be on this machine and report token counts. The engine is recognised where it can be (llama.cpp, Ollama, FastFlowLM, LM Studio, vLLM); `--endpoint-name` names it otherwise, and `--endpoint-channel rocm|vulkan|cpu|npu` says how it reaches the hardware. A result is listed as engine and channel, for example `ollama · ROCm` or `fastflowlm · NPU`. What the tool cannot read from another engine's log is shown as that engine's own claim, not as a verified fact. With `--tests context` (or the standard preset) it also sends long inputs of growing size, each a first time, then again unchanged, then with a follow-up question after its reply, and says whether the second send and the follow-up were answered from what the server had already read; sizes go up to `--max-context` and stop at the first one the server does not accept.

`--loom DIR` starts AMD's Loom server (`loom-serve`, from the hrx-loom package) on a model package that `loom-fetch` installed, measures it the way `--endpoint` measures a server, and stops it. The tool finds `loom-serve` on the PATH or in an `engines/loom-*` folder of its home; `--loom-serve FILE` names one. The server runs on the GPU (`--device=amdgpu`) unless an option names a device. `--loom-arg` passes one more option, as `loom-serve` takes it, for example `--loom-arg=--wait_mode=blocking` or a model card's `--loom-arg='--device=amdgpu://?completion_spin_ns=4294967295'`. The result is listed as `loom · Native`. It also records the Loom release and commit, the checksums of the package's card, lock and files, and the options, so runs with other options are other rows. The options matter: by default Loom polls for finished GPU work for up to a second after each piece of work, which keeps a CPU core busy, and `--wait_mode=blocking` waits without polling. On a machine that reserves most of its memory for the GPU in the firmware, Loom by default keeps the model in the memory the system has left, and refuses a model larger than that ("model parameters exceed the physical pool budget"); with Loom 0.3.0 a machine file that places a fixed pool in the GPU's own memory lets it load, `--loom-arg=--devices=gpu.json` with `{"devices": {"gpu": {"uri": "amdgpu://0"}}, "pools": {"weights": {"devices": ["gpu"], "placement": {"device": "gpu"}, "pool_backing": "fixed"}}}`. An elastic pool, the default, keeps the same limit there; Loom's main branch counts the GPU's memory separately. The tool records what the file says. It stops as soon as the server reports that it could not register the model, with the server's reason. `--loom-draft-depth N` replaces the model card's drafting setting: the tool writes a deployment document beside the logs that refers to the package's card and sets `draft_depth`, starts the server on it, and records the depth; 0 drafts nothing. The card of Qwen4-35B-A3B drafts up to 2 tokens after each one with the model's MTP head. On a Radeon 8050S with that package (a fixed pool in GPU memory, as above), one user and a 2,048-token prompt: Loom writes 82.2 tokens/s with the card's drafting and 62.9 without, against 49.5 for llama.cpp b13304 on Vulkan and 66.8 with the same MTP head (`--draft-mtp`). Its first token comes after 0.71–0.73 s either way, against 1.97–2.21 s for llama.cpp. With the card's drafting Loom 0.3.0 fails at eight users, because it asks for more memory than the limit above; without drafting eight users get 137.5 tokens/s in total, against at most 66.0 for llama.cpp.

`--tests shapes` (with `--endpoint`) repeats the concurrency levels with two more kinds of request. The usual scan sends a new 2,048-token prompt every time; this adds a short prompt (about 64 tokens) and a long one whose first 2,000 tokens are the same in every request, which the server may keep. Writing replies can be shared between requests and reading prompts cannot, so the three totals can be far apart: on a Radeon 8050S with 32 requests at once, 271 tokens/s with short prompts and 111 with long ones. The result also says how many tokens the server kept per request; a server with several slots may send a request to a slot that does not hold the shared start. The long prompt with a shared start is sent twice: once whole in the user message, once with the shared start as the system message. That matters for models with state-space layers, such as Qwen4-35B-A3B: the server can only go on from a state it saved, and llama-server saves one where each user message starts. With the shared start as the system message each request reads only its own end; on a Radeon 8050S with 32 requests at once, 62 tokens instead of about 500. The server needs as many slots as the highest level.

`aab pair` is for a chip whose CPU, GPU and NPU share one memory bus: start one server on each (for example llama.cpp on the GPU and FastFlowLM on the NPU) and give both addresses. Each is measured alone, then beside 1, 2 and 4 threads that copy memory (`--memory-load`, 0 for none), then both at once. Every request has a 2,048-token prompt unless `--input` gives another size; the table says how much of its reading and writing speed each keeps, and how much memory traffic the load keeps beside it. `pair.json` also holds package power and GPU use for every point. `aab compare` reads two run folders and marks a value as better or worse only when the two runs' lowest-to-highest ranges do not overlap and the medians are at least 10% apart (`--floor`): two runs of the same thing can differ by several percent.

`--replay` takes a file with one chat-completions request body per line, as an application sent it, and sends the requests unchanged: one after another, then several at a time (`--replay-concurrency 1,4`), optionally with a pause between them (`--replay-gap 0,10`). It reports requests a minute, the wait for the first word, tokens a second, how much input the engine reused, and whether two engines gave the same reply. The requests and replies are not stored and not shown on the dashboard; results hold sizes, times and a checksum of each reply. It works with the built-in engines and with `--endpoint`. These figures describe your file, so compare them with each other, not with the fixed tests. [docs/replay-example.jsonl](replay-example.jsonl) is a made-up file of twelve requests to try it with. With more than one slot, the built-in engine starts llama-server with `--no-cache-idle-slots`: otherwise each new request copies every idle slot into the prompt cache, and a small cache then keeps pushing out what the requests reuse.

`--tensors-on-gpu PATTERN` puts every tensor whose name matches the pattern on the GPU, through llama.cpp's `--override-tensor`, in each server and `llama-bench` run of the built-in engine. llama.cpp keeps a model's input tables in system memory even with every layer on the GPU. For most models that is a few hundred MiB, but Qwen4-Exp models such as Qwen4-35B-A3B also carry an n-gram table of about 11 GiB, `per_layer_token_embd.weight`. The tool reads the model's tensor list first and stops if nothing matches. The report names what was moved and shows the model buffers, the least free system memory and any scratch buffer of 1 GiB or more, which is weights copied back to the host for an operation the GPU cannot run. On a Radeon 8050S with Qwen4-35B-A3B, one user and a 2,048-token prompt: the pinned ROCm build writes 44.4 tokens/s with the table in system memory and 4.6 with it on the GPU, because its ROCm code cannot look up rows of 128 IQ4_NL values and copies the 10.7 GiB table back for every step. A build with that fixed ([llama.cpp #35895](https://github.com/ggml-org/llama.cpp/pull/35895)) writes 44.3 with the table on the GPU and leaves 26.8 GiB of system memory free instead of 16.0. On Vulkan the table does not load at all: it is larger than the largest single buffer the driver allows. llama.cpp b13304 ignores the setting for a table it reads lazily from the file, which it does with `--load-mode mmap`; the report shows the load mode the engine used. Results with this setting are filed apart from the fixed configuration, and the arena ranks them in its second column, the fastest reachable.

`--draft-mtp FILE` has every llama-server of the built-in engine draft tokens with a multi-token prediction head: llama.cpp's `--spec-type draft-mtp`, with the file as the draft model and all of it on the GPU. Some models publish these layers as a GGUF file of their own beside the model, such as `mtp-Qwen4-35B-A3B-Q8_0.gguf`, which is also the head that Loom's package of that model uses. The server checks every drafted token with the model, so it writes faster the more of them it keeps; the cell records how many it drafted and the share it kept, and the file's name, size and checksum. How much it gains depends on what is written: the earlier MTP measurements found 9–14% for prose and 78–80% for code ([earlier measurements](earlier-measurements.md)). On a Radeon 8050S with Qwen4-35B-A3B Q4_K_M and the Q8_0 head, one user and a 2,048-token prompt, the tool's prompts get 46.1 tokens/s without drafting and 57.8 with it on ROCm, keeping 48% of the drafted tokens, and 49.5 and 66.8 on Vulkan, keeping 54%. Several users at once write less in total with drafting: 55.6 and 59.4 tokens/s for four and eight users instead of 58.3 and 66.0 on ROCm, 46.5 and 46.4 instead of 56.8 and 61.0 on Vulkan. Results with this setting are filed apart from the fixed configuration, which drafts nothing, and the arena ranks them in its second column, the fastest reachable, as it does Loom, which drafts unless told not to.



## Where files come from

| Variable | What it does |
|---|---|
| `AMD_AI_BENCH_HOME` | The folder for engines, models and runs. Default `~/amd-ai-bench` (or `~/radeon-bench`, if that folder is already there). |
| `HF_ENDPOINT` | A Hugging Face mirror, as the Hugging Face tools read it, for example `https://hf-mirror.com`. Pinned files are checked against their SHA-256 sums, so a mirror cannot change what is measured. |
| `HF_TOKEN` | An access token for private or gated repositories. It is sent to huggingface.co only, never to a mirror. |

Engines come from GitHub releases and the pinned ROCm runtime from AMD's repository; each download line names its host. A download that stops goes on where it stopped at the next run. [When something goes wrong](troubleshooting.md) covers failed downloads.

## Building and the ROCm runtime

All dependencies are pure Rust, so a C compiler is needed only as the linker for build scripts. Downloads use the system `curl`. The ROCm backend needs an extracted ROCm distribution, passed with `--rocm-runtime` or found as a `runtime-*` folder next to a `--search` path. When there is none, the distribution pinned for the GPU family in [`registry/runtimes.json`](../registry/runtimes.json) is downloaded, checked against its SHA-256 and unpacked under `~/amd-ai-bench`; `--offline` forbids the download. The two opt-in tests, the precision comparison and the runtime download are unit-tested against a scripted server and have not yet run on the reference host. Timing follows the metric definitions of NVIDIA AIPerf 0.15. Each cell records what the engine actually placed on the GPU, and a cell that fails is reported as failed, never rerun on another backend.
