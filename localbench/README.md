# localbench

Hardware-neutral benchmark core, protocol `localbench/0.1`. It sits beside the Radeon 8050S runners in [`linux/`](../linux/README.md), which stay frozen because they reproduce the published tables. Standard library only, Python 3.12+.

Status: everything is tested offline against a scripted server, and the single-user matrix and both load patterns have run on the reference host with llama.cpp b13304. No CUDA host has run any of it, and the CUDA build and `nvidia-smi` paths are covered by unit tests only. The ROCm backend expects an already extracted ROCm distribution; [`linux/assets.py fetch`](../linux/README.md) provides one.

## Layout

| File | Purpose |
| --- | --- |
| [`profiles/`](profiles) | One JSON file per host type: device match pattern, memory, thread count, backends, sensor provider. `nvidia-cuda.json` is an untested template. |
| [`engines.json`](engines.json) | Pinned llama.cpp release with size and SHA-256 per build: ROCm, Vulkan, CUDA 12.8 and CUDA 13.5 from the same source tag. |
| [`models.json`](models.json) | Pinned revisions and SHA-256 of every weight file. |
| [`config.py`](config.py) | Baseline server configuration and the digest that identifies a cell. |
| [`engine.py`](engine.py) | Verified fetch of engine and weights, launch on loopback, shared GPU lock, placement evidence from the server log. |
| [`client.py`](client.py) | Streaming client with client-side timing. |
| [`load.py`](load.py) | Closed-loop and open-loop (Poisson) load, backlog trend. |
| [`metrics.py`](metrics.py) | Summaries, goodput, paired bootstrap. |
| [`sensors.py`](sensors.py) | Device counters as a time series: AMD sysfs or `nvidia-smi`. |
| [`env.py`](env.py) | Environment manifest of a host. |

## Use

~~~sh
# What this host is: firmware, kernel, governor, memory split, sensors, tools.
python3 -I localbench/run.py env > env.json

# The server arguments and digest for one cell. Offline, needs no GPU.
python3 -I localbench/run.py plan --profile radeon-8050s-96g --backend rocm --model qwen4-35b-a3b-q4 --models-dir ~/models

# Fixed single-user requests for one cell: fetch and verify, launch, prove placement, measure.
# Four input / output sizes (512/128, 2048/256, 2048/1024, 16384/128), five rounds, rotated order.
python3 -I -u localbench/run.py single --profile radeon-8050s-96g --backend rocm --model qwen4-35b-a3b-q4 \
  --rocm-runtime ~/geekom-8050s-v31/runtime-10.0.0-gfx1151 --search ~/geekom-8050s-v31/Qwen4-GGUF \
  --lock ~/geekom-8050s-v31/.launch.lock --out runs/q4-rocm

# Measure a server you started yourself. 2,048 input and 256 output tokens by default.
python3 -I localbench/run.py load --port 18080 --mode closed --concurrency 4 --duration 180 --telemetry amd-sysfs --out runs/c4
python3 -I localbench/run.py load --port 18080 --mode open --rate 0.3 --duration 600 --telemetry amd-sysfs --out runs/r0.3

# Recompute a summary from the stored records.
python3 -I localbench/run.py report runs/c4
~~~

Each run folder holds `run.json`, `requests.jsonl` (one record per request, failures included), `telemetry.jsonl` and `summary.json`. Reply text is never stored, only its SHA-256. `single` also keeps `server.log` and the environment manifest; review both before publishing, since they describe the host. Files land under `~/localbench` unless `LOCALBENCH_HOME` is set.

## What counts as a valid request

`single` builds prompts whose length after the chat template is exactly the stated input size, ignores EOS so output length is fixed, and rejects a request when the server reports a cache hit, a different input count or a short reply. A cell that cannot run is written as a failed run with one of the kinds in `client.FAILURES` (`unsupported`, `startup_timeout`, `out_of_memory`, `unexpected_fallback` and so on). It is never retried on another backend.

`run.json` carries `evidence` read from the server log: layers on the GPU, model buffer per device, the slot size the server actually allocated, and any fused operation it disabled or placed on the CPU. `full_offload_with_caveats` means every layer is on the GPU but the server switched something off, so the requested setting was not fully in effect.

## Metrics

Per-request names and formulas follow NVIDIA AIPerf v0.15, so numbers taken with that tool on a CUDA host mean the same thing. All durations are seconds.

| Field | Definition |
| --- | --- |
| `time_to_first_token` | First non-empty chunk, reasoning included, minus send time. |
| `time_to_first_output_token` | First non-empty non-reasoning chunk minus send time. |
| `time_to_second_token` | Second non-empty chunk minus the first. |
| `request_latency` | Last non-empty chunk minus send time. |
| `inter_token_latency` | (`request_latency` − `time_to_first_token`) / (`output_sequence_length` − 1). |
| `output_token_throughput_per_user` | 1 / `inter_token_latency`. |
| `output_token_throughput` | Output tokens of valid requests / `benchmark_duration`. |
| `goodput` | Requests meeting every threshold / duration. |
| `good_request_fraction` | Good requests / (valid + failed). |

Differences from AIPerf, all deliberate:

- Token counts come from the server `usage` block, not a client tokenizer.
- In open-loop runs the SLO check adds the wait between scheduled arrival and actual send (`send_lag`), and goodput divides by the arrival window rather than the benchmark duration.
- P95 appears only with at least 100 samples and P99 with at least 1,000. Smaller samples report median, minimum and maximum.
- A chunk is not a token. Chunk gaps are reported as `inter_chunk_latency_*`; `inter_token_latency` assumes one token in the first chunk, as AIPerf does by default.

The engine's own `timings` are kept under `server` as a cross-check. Whole-system energy is reported as untested: there is no outlet meter, and the AMD package-power and NVIDIA board-power sensors measure different things.

## Adding a host

Copy a profile, set `id`, `cpu_match`, `threads`, the GPU `device_match` (it must select exactly one line of `llama-server --list-devices`) and `memory_gib`. Set `status` to `measured` only after a run on that hardware. A cell digest covers profile, backend, engine binary, weights and every server and sampling switch, so results from different digests are never pooled.
