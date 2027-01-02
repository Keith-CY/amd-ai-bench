# amd-ai-bench

**A single binary that measures local AI on AMD Radeon and Ryzen AI machines running Linux: every way a model can reach the chip (ROCm, Vulkan, the CPU, the NPU), on the same weights, with the same requests.**

amd-ai-bench is an independent project. It is not made, endorsed or supported by AMD. AMD, Radeon, Ryzen and ROCm are trademarks of Advanced Micro Devices, Inc.

[**Live arena**](https://arena.lapla.si/amd/) · [**A real benchmark report**](https://arena.lapla.si/amd/runs/20261221T191051Z-0dec.html) · [**GPU and NPU interference lab**](https://arena.lapla.si/amd/interference/)

![The live dashboard with eight users](docs/screenshots/live.png)

## What it has found

Measured with this tool on a Ryzen AI Max 390 (Radeon 8050S, 128 GB, 96 GiB given to the GPU) running Qwen4-35B-A3B.

### The GPU and the NPU can work at once, at a price

![Speed each engine keeps when the GPU and the NPU work at once](docs/figures/gpu-npu-together.svg)

With one model on the GPU and one on the NPU, both answering, the GPU keeps 91 to 94% of its speed and the NPU 72 to 73%. The loss follows memory traffic and package power, which the two share. With both engines loaded, the machine also reset by itself 3 times in 24 hours with an uncorrected hardware error; it has not done so with either engine alone. The points, the model fitted to them and the scripts are in the [lab](https://arena.lapla.si/amd/interference/); `aab pair` runs the same test on your machine.

### ROCm and Vulkan under load

![Total tokens per second with 1 to 32 requests at once, ROCm and Vulkan](docs/figures/concurrency.svg)

One request at a time, Vulkan writes about 7% faster than ROCm (47.4 against 44.5 tokens/s). With several requests at once the two are level up to 8, and at 32 ROCm delivers 83 tokens/s in total against 75. From 4 at once, each request gets less than 60% of the speed it would have alone.

More, in the same run: the NPU writes 14 tokens/s on 58 W where the GPU writes 44 to 47 on 85 to 100 W, so a token written on the NPU costs about twice the energy; a 32k-token prompt waits 33 s for its first token on the GPU, 88 s on the NPU and 242 s on the CPU.

## Try it without installing

| | |
|---|---|
| [Live arena](https://arena.lapla.si/amd/) | Results from real machines, by model and by the way it reaches the chip. Anyone can add one. |
| [A real benchmark report](https://arena.lapla.si/amd/runs/20261221T191051Z-0dec.html) | The page the tool writes after a run: speed at each request size, long inputs, 1 to 32 users, the evidence for where the model ran. |
| [Interference lab](https://arena.lapla.si/amd/interference/) | GPU and NPU on one chip: each alone, beside a memory load, and together. |

`aab demo` previews the dashboard with made-up numbers on any machine, no GPU needed.

## Quick start

~~~sh
cargo install amd-ai-bench --locked   # the command is aab
aab probe                             # what the tool sees
aab run                               # about ten minutes per model
~~~

`aab probe` lists firmware, kernel, memory split, GPU and sensors; `aab run` writes `report.html`. Homebrew, Nix and a static binary are in [Commands](docs/commands.md). Models come from Hugging Face; set `HF_ENDPOINT` to use a mirror. If a run stops, [When something goes wrong](docs/troubleshooting.md) lists the common messages.

To measure a server you already run (Ollama, FastFlowLM, LM Studio, vLLM, your own llama.cpp): `aab run --endpoint http://localhost:11434/v1`.

## Supported hardware

| | |
|---|---|
| System | Linux on x86-64. Measuring needs an AMD machine; building the arena, `aab summary` and `aab demo` work anywhere. |
| GPU, Vulkan | Any Radeon the Vulkan driver exposes. |
| GPU, ROCm | Families with a pinned ROCm runtime in [`registry/runtimes.json`](registry/runtimes.json): today gfx1151 (Radeon 8050S and 8060S, Ryzen AI Max). Another runtime can be passed with `--rocm-runtime`. |
| NPU | Ryzen AI, through a server you start, such as FastFlowLM, measured with `--endpoint`. |
| CPU | A llama.cpp build of your own with `--engine-backend cpu`, or any server with `--endpoint`. |
| Tested on | Ryzen AI Max 390 with Radeon 8050S, Ubuntu 26.04, kernel 7.0. Results from other machines are welcome: see below, or [say how it went](https://github.com/Keith-CY/amd-ai-bench/issues/new?template=hardware_report.yml) on yours. |

## How it measures

- **The same thing on every path.** The engine build and the model weights are pinned and checked against SHA-256 sums; ROCm and Vulkan run the same file. Sampling is at temperature 0 with a fixed seed, thinking off.
- **Requests of an exact size.** Prompts are built with the engine's own tokenizer to the token (within 2% for a server the tool did not start); a reply that is not of the asked length does not count. Every measured prompt starts differently, so nothing is answered from a saved prompt unless the test is about that.
- **Medians, with the range beside them.** Warm-up requests are never recorded. Each size is asked 3 times (quick) or 5 times (standard), and the report gives the median with the lowest and highest value.
- **Several users, counted once the load has settled.** The users start a moment apart. The measured window opens when each of them has, on average, finished one request, and stays open until as many requests as there are users have ended inside it; every token written inside it counts, from requests that began before it too. A level that cannot gather that many in twice its planned time says it has too few requests and is left out of totals, scores and comparisons.
- **Proof of where the model ran.** The engine's log is read for the device, the layers placed on it and the memory taken; a run that fell back to the CPU is marked as one.
- **The machine, while it works.** GPU use, memory, package power and temperatures are read 4 times a second and cut into loading, reading the prompt, writing the reply and each level of users. The tool also follows the engine server: how many cores it keeps busy and with how many threads, on which of the CPU's last-level caches (on a Ryzen, its CCDs) they ran, its own memory, the shared memory it holds (where ROCm keeps pinned host buffers), file pages and swap, and how long the machine waited for CPU, memory and storage. None of it needs root.
- **Energy where it is spent.** The machine is read at rest for a few seconds before the first cell. The power reading then gives joules per prompt token while reading, per reply token while writing, and per reply token at each level of users, in all and above rest. On a chip with integrated graphics, such as a Ryzen AI Max, the reading is package power (CPU, GPU and the rest of the chip); on a discrete card it is the card alone. The report and the arena say which, and never rank one against the other. Neither is outlet power.
- **Servers it did not start** are measured through the same requests; what cannot be read from their logs is shown as the engine's own word.
- **Two runs differ.** `aab compare` calls a change one only when the two runs' ranges do not overlap and the medians are at least 10% apart, and lists what else differs between them: kernel, Mesa, firmware, BIOS, power settings, the memory split, the ROCm distribution and each cell's settings and files.

## Contribute a result

~~~sh
aab run                      # default settings: the board's fixed configuration
aab submit <run folder>      # checks the run and writes one JSON file; uploads nothing
~~~

Open a pull request that adds that file to `submissions/` on the [`arena-data`](https://github.com/Keith-CY/amd-ai-bench/tree/arena-data) branch. A check validates it and the arena is rebuilt when it is merged. The board has two columns: the fixed configuration, the same settings on every machine with nothing drafted, and the fastest reachable, for runs that draft tokens (`--draft-mtp`, or Loom's own drafting) or change settings (`--tensors-on-gpu`, another ROCm distribution). The file holds the machine's model, firmware, kernel and driver versions and the numbers: no host name, no serial number, no user name. It is plain JSON, so you can read it first; [the format](docs/submission-format.md) says what it holds, and which changes the project promises not to make so that results on the board stay valid.

## Documentation

- [Commands](docs/commands.md): every command and test, other ways to install, your own models and engines, replaying recorded requests, `aab pair` and `aab compare`.
- [What a run looks like](docs/dashboard.md): the plan page, the live dashboard and its themes, the summary and the share card.
- [When something goes wrong](docs/troubleshooting.md): the common messages, what they mean and what to do.
- [The result and submission format](docs/submission-format.md): the fields of `result.json` and the rules that keep earlier results valid.
- [Earlier measurements](docs/earlier-measurements.md): Windows against Ubuntu, Q4 against Q8, MTP by workload, made before this tool.
- [`registry/`](registry): the pinned engines, models and ROCm runtimes the tool is built with.
