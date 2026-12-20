# Measurement notes

These are historical runs on one Ryzen AI Max 390 / Radeon 8050S system. Folder dates label the reporting batches in Japan time. They do not identify individual start times. The public scripts consolidate fixes made during the runs, including Windows ROCm library discovery and Linux main-model offload checks. They reproduce the protocols and are not byte-for-byte copies of every historical launcher.

## Windows and Ubuntu

The [platform directory](2026-12-16/platform) covers 35 groups. The Ubuntu results combine the original successful groups with 18 rerun llama.cpp streaming groups after the startup check was corrected. The reruns supply the streaming measurements. The earlier failures are not counted as additional successful trials. The historical retry manifest records zero microbenchmark repetitions for that pass. The [microbenchmark file](2026-12-16/platform/ubuntu-micro.csv) contains 40 measurements from the earlier pass.

| Input / output tokens | Windows decode, t/s | Ubuntu decode, t/s | Change | Windows time, s | Ubuntu time, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 / 128 | 68.78 | 75.24 | +9.4% | 2.34 | 2.15 |
| 2,048 / 256 | 61.97 | 67.18 | +8.4% | 5.89 | 5.51 |
| 16,384 / 128 | 59.89 | 63.20 | +5.5% | 17.99 | 17.33 |

These three rows use the Q4 main model with ROCm and MTP. The relative advantage varies by backend. For example, ROCm without MTP at 512 / 128 was 45.90 t/s on Windows and 44.86 on Ubuntu. Windows reference values in the comparison retain the original report precision. Differences in drivers, runtime builds and system state remain possible confounders.

- [compare.csv](2026-12-16/platform/compare.csv) lists 107 metrics. Change is 100 × (Ubuntu / Windows − 1). Read `better_if` before interpreting the sign.
- [samples.csv](2026-12-16/platform/samples.csv) contains 173 individual generations per OS. [acceptance.csv](2026-12-16/platform/acceptance.csv) pools accepted and proposed draft tokens by group.
- [manifest.json](2026-12-16/platform/manifest.json) records the engine, inputs and model revisions. llama.cpp uses GGUF. HIP EP uses a separate ONNX INT4 artifact and a different timing API. Batch decode is aggregate throughput.
- [ubuntu-telemetry.csv](2026-12-16/platform/ubuntu-telemetry.csv) records sensors with seconds relative to the first observation in each phase. Hardware sensor estimates are not whole-system power at the outlet.

## Q4 and Q8 at increasing lengths

The [context directory](2026-12-16/context) uses the same ROCm engine, the same Q8_0 MTP draft and an identical fixed-input code-generation task. Q4 means UD-Q4_K_M. Q8 means Q8_0. Inputs range from 512 to 262,144 tokens (1K = 1,024). The largest allocated slot was 264,192 tokens. EOS was ignored to control output length. Each input, output and cache policy combination has three observations per quantization.

| Input / output | Q4 decode, t/s | Q8 decode, t/s | Q4 wall time, s | Q8 wall time, s |
| --- | ---: | ---: | ---: | ---: |
| 2,048 / 512 | 72.50 | 67.84 | 8.79 | 9.40 |
| 262,144 / 128 | 28.26 | 27.35 | 772.71 | 784.95 |
| 262,144 / 1,024 | 31.33 | 29.46 | 801.14 | 814.67 |

Q4 had a shorter median request time in all 28 groups. Across those groups, the median relative increase for Q8 was 6.15%. At the longest input, prompt processing dominates elapsed time. Successful generation at 256K establishes capacity for the measured workload. It provides no guarantee of accurate retrieval.

- [groups.csv](2026-12-16/context/groups.csv) reports medians for rates, times and per-request acceptance percentages. Memory peaks are maxima and available-memory minima are minima. [requests.csv](2026-12-16/context/requests.csv) holds all 168 observations. TTFT is time to first token. Wall time excludes server startup and warm-up.
- `cold` and `prime` disable prefix reuse. `reuse` repeats the prime prompt on the same slot and records actual cache hits. Cached prefill rates and uncached prefill rates answer different questions.
- [Q4 telemetry](2026-12-16/context/telemetry-Q4.csv) and [Q8 telemetry](2026-12-16/context/telemetry-Q8.csv) contain 5,599 and 5,571 samples respectively. Join on `quant` and `sample`. Elapsed seconds restart at the first sensor observation in each request. Column suffixes identify GiB, microwatts, hertz and millidegrees Celsius. The nominal polling interval is two seconds.
- [load.csv](2026-12-16/context/load.csv) and [metadata.json](2026-12-16/context/metadata.json) give buffer accounting, system settings and archive digests. Main-model allocations were 32.76 GiB and 55.86 GiB respectively. These are runtime buffer totals. Do not add them again to process RSS, VRAM or unified memory counters.
- [q4_control.csv](2026-12-16/context/q4_control.csv) contains the separate three-length baseline across two backends and three modes. It is excluded from the 28-group comparison.

## Paired answer quality

The [quality directory](2026-12-17/quality) covers two suites of 90 prompts each. Both models ran each prompt once with MTP enabled, temperature zero and thinking disabled. The main score uses the original strict rules. Responses hitting the token cap fail the strict rule.

| Suite | Q4 | Q8 | Only Q4 passed | Only Q8 passed |
| --- | ---: | ---: | ---: | ---: |
| Public subset | 73/90 | 74/90 | 7 | 8 |
| Public subset excluding R20 | 73/89 | 73/89 | 7 | 7 |
| Synthetic stress set | 21/90 | 25/90 | 3 | 7 |

The public set uses 20 WikiSQL queries, 20 CRUXEval-O items, 20 GSM8K problems, 20 single-rule IFEval prompts and 10 LongBench retrieval items. R20 has an ambiguous sign in a price comparison. Both views are retained. The synthetic set uses 20 items each for SQL, Python tracing, reasoning and structured output, plus 10 retrieval items. Strict output formatting can dominate the stress score. These are local grading protocols, not official leaderboard results.

- [questions.csv](2026-12-17/quality/questions.csv) stores one row per pair, keyed by suite and ID. The table includes input counts, limits, outcomes, response lengths, stop reasons and hashes of questions. It omits the full prompts and answers.
- [scores.csv](2026-12-17/quality/scores.csv) includes alternative scoring for Python last-line values and retrieval array values. `exact_p` is the two-sided exact binomial test on discordant pairs. The small sample does not establish a general quality winner or equivalence.
- [public_manifest.json](2026-12-17/quality/public_manifest.json) records revisions, selection rules, source IDs and hashes. Use [prepare.py](../linux/quality/prepare.py) to build the public questions locally from their upstream sources. The original providers retain their own terms.

## MTP by workload

The [workload study](2026-12-17/workloads/README.md) compares MTP off and on for 16 conversation, writing, code and summary prompts across both quants and three rounds. Decode was faster in 91 of 96 pairs and 86 requests finished earlier with MTP. The study reports weighted acceptance and allows natural stopping. It is separate from the fixed-length context sweep.

## Qwen3.8-Flash-Next on Vulkan

The [Flash-Next study](2026-12-19/qwen38-flash-next/README.md) combines two batches of fixed-length requests on Ubuntu. The [seven measured input sizes](2026-12-19/qwen38-flash-next/summary.csv) range from 512 to 262,144 tokens. Each has three trials. The 8K input was skipped. MTP and prompt reuse were disabled. Both ROCm launches timed out before measurement.

The 256K input used a 264,192-token YaRN window and peaked at 69.444 GiB on the device counter. Its median first-token wait was 938.37 seconds. The short batch has a single shared memory trace. The [request records](2026-12-19/qwen38-flash-next/requests.csv) and [relative-time memory samples](2026-12-19/qwen38-flash-next/telemetry.csv) keep the two batches distinct.

## Verification

Run `python3 -I tools/verify_data.py` from the repository root to check row counts, paired scores, workload medians, draft arithmetic, per-group rates, input lengths, telemetry alignment, Flash-Next timing ranges and memory peaks, and model digests. Offline verification checks the released tables against one another. It does not rerun inference or regrade withheld model answers.
