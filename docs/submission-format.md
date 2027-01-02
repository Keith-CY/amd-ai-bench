# The result and submission format

`aab run` writes `result.json` in the run folder. `aab submit <run folder>` checks it, adds a `submission` block and writes the submission file, which is what goes to the [arena](https://arena.lapla.si/amd/). This page says what the file holds and which changes to it the project promises not to make.

## The promise

Results that are already on the board stay valid as the tool changes:

1. **Within a version, fields are only added.** A field is never renamed, removed, or given another meaning or unit. A reader treats a missing field as not measured, so a file written by an older version still reads, and an older version reads a newer file by ignoring what it does not know.
2. **A change that cannot be made that way gets a new version.** `radeon-bench/result/2` would follow `/1`, and the arena would keep accepting `/1`.
3. **Every engine release and model that was ever pinned stays in the registry.** The arena recomputes each built-in cell's digest from [`registry/`](../registry), so removing an entry would reject the results measured with it. When a newer llama.cpp release is pinned, earlier results stay on the board, and each row shows its engine.
4. **A new setting changes the digest only when it is set.** A setting that the fixed configuration leaves at its default is left out of the identity, so the digests of default cells do not move when one is added.

The test `published_submissions_keep_validating` checks submissions exactly as they were published, made by 0.2.0 and 0.3.8 (in [`tests/submissions`](../tests/submissions)). A change that rejects one of them fails the build.

The version names start with `radeon-bench`, the project's earlier name. They stay as they are, because renaming them would be a change of the kind above.

## The file

| Field | What it holds |
|---|---|
| `schema` | `radeon-bench/result/1` |
| `run_id` | Start time in UTC and four hex digits of the process number, e.g. `20261229T204653Z-cf6c` |
| `tool_version` | The amd-ai-bench version that measured it |
| `method_version` | How levels of users are counted: `2` is the settled window; absent in the earliest results |
| `preset` | `quick` or `standard` |
| `started_utc` | When the run started |
| `engine_tag` | The pinned llama.cpp release (`b13304`), or `llama.cpp <version>` for a build of your own |
| `gpu_label` | The measured GPU, e.g. `Radeon 8050S (gfx1151, 96 GiB)` |
| `cells` | One per model and engine, below |
| `idle` | From 0.3.10 on: the machine at rest before the first cell (mean power, GPU use, CPU cores) |
| `power` | From 0.3.11 on: what the power reading covers, `scope` `package` (a chip with integrated graphics: CPU, GPU and the rest of the chip), `card` (a discrete card alone) or `unknown`, and the card and file it was read from |
| `energy` | Outlet energy; `untested` while there is no outlet meter |
| `probe` | The machine: firmware, kernel, CPU, memory split, GPUs, ROCm kernel nodes, NPU driver, sensors and software versions |
| `submission` | Added by `aab submit`: `schema` (`radeon-bench/submission/1`), `requests_sha256` and `request_count` of the run's `requests.jsonl` |

Results written before `power` existed are read as follows: a GPU that has no memory of its own in the ROCm kernel interface (`probe.kfd_nodes[0].local_mem_size_bytes` 0) shares the package, so its watts are package power.

Each cell has:

| Field | What it holds |
|---|---|
| `model`, `backend`, `status` | What was measured, and `complete` or `failed` (then `failure` says why) |
| `identity` | Everything that decides what was measured: GPU, engine build and checksum, model revision and file checksums, server settings, sampling. A server the tool did not start has `kind: endpoint`, its engine and version, and `loopback` |
| `digest` | The first 16 hex characters of the SHA-256 of `identity` |
| `evidence` | Where the model ran, read from the engine's log: device, layers on the GPU, buffers, and a verdict such as `full_offload` |
| `single` | Per request size (`512/128`, `2048/256`, `8192/128`, ...): medians with lowest and highest values of speed, first token, latency |
| `concurrency` | Per number of users: totals inside the settled window, or why a level has too few requests |
| `phases` | Per phase (`load`, `read_prompt`, `write_reply`, `users_N`): GPU use, power, memory, and from 0.3.10 on what the engine server and the machine were doing |
| `efficiency` | Mean power and energy per token; from 0.3.10 on `by_phase`, energy while reading and while writing |
| `memory`, `score`, `request_records` | Peak memory, the score, and which lines of `requests.jsonl` belong to the cell |

The arena ranks every row on the same request: one user, 2,048 tokens in, 256 out.

## What the arena checks

- Both schema names are the ones above.
- `engine_tag` is a release that was pinned at some time, unless every built-in cell used a build of your own.
- The hardware is described (`gpu_label`, the GPU's PCI device) and `requests_sha256` is present.
- Each built-in cell's digest matches the one recomputed from the registry for that release, with only what the tuned column allows taken from the cell: drafting, tensors put on the GPU, another ROCm distribution.
- The model ran on the GPU, not by falling back to the CPU.
- A cell with a model or an engine of your own names both and carries the size of the model file. A server you started names its model and engine and ran on this machine.
- At least 3 valid `2048/256` requests.
- The file keeps the name `aab submit` gave it, and a run is on the board once.
- When the request records are submitted beside the file, they have the recorded digest and give the same median.

## What is not in the file

No host name, user name, serial number or MAC address, and no folder names: a model file of your own is named by its file name and checksums. The kernel command line is kept for its tuning switches, with the values of `root`, `resume`, `BOOT_IMAGE` and `cryptdevice` replaced by `<redacted>`. The probe keeps the machine's vendor and model, BIOS, kernel and driver versions. The file is plain JSON, so you can read it before you submit it.
