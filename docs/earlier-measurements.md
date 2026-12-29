# Earlier measurements

Before the Rust tool, this repository held a set of Windows and Ubuntu runners written in Python. What they measured is summarised here. The runners and their tables were removed on 30 December 2026; the last commit that has them is [71357d1](https://github.com/Keith-CY/amd-ai-bench/tree/71357d1ac9dee43b2d8c834db5021cdbbc923758), and every link below points there.

## Radeon 8050S measurements

Single-machine measurements of Qwen4-35B-A3B and Qwen3.8-Flash-Next on an AMD Ryzen AI Max 390 with Radeon 8050S graphics, 128 GB of unified memory and a 96 GiB graphics allocation. The [audited measurement tables](https://github.com/Keith-CY/amd-ai-bench/tree/71357d1ac9dee43b2d8c834db5021cdbbc923758/data) are described in their [notes](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/README.md).

## What we measured

### Qwen4-35B-A3B

| Experiment | Observed on this system | Evidence |
| --- | --- | --- |
| Windows 11 vs Ubuntu 26.04.1 | With the same Q4 GGUF and ROCm + MTP, Ubuntu decoded 5.5–9.4% faster across the three input sizes. | [35 groups](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-16/platform/compare.csv) |
| Q4 vs Q8 on Ubuntu | At 2,048 input and 512 output tokens, median decode was 72.50 vs 67.84 tokens/s. Both ran at 262,144 input tokens. | [28 paired groups](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-16/context/groups.csv) |
| Answer quality | Q4 and Q8 passed 73 and 74 of 90 selected public questions. Both passed 73 of 89 after removing one ambiguous item. | [Scores and sensitivity checks](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-17/quality/scores.csv) |
| MTP by workload | MTP increased median paired decode rates by 78–80% on code, 57–63% on summaries, 15–18% in conversation and 9–14% in writing. | [96 paired trials](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-17/workloads/README.md) |

The platform and context sweeps used a fixed synthetic coding task. The workload experiment uses natural stopping with output limits. All 24 MTP code replies reached the 1,024-token ceiling, so the code rates describe sustained generation. The quality sets are small, custom selections. These measurements do not establish parity with another GPU or general accuracy across tasks.

### Qwen3.8-Flash-Next

With UD-IQ4_XS on Vulkan and MTP off, decode fell from **29.28 tokens/s at 512 input tokens** to **20.48 at 262,144**. At the largest size, the median wait for the first token was 15 min 38 s with prompt reuse disabled. All three trials processed the full input and generated 128 tokens in a 264,192-token YaRN window. Both ROCm startup attempts timed out.

[Seven input sizes and measurement protocol](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-19/qwen38-flash-next/README.md) · [21 requests](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-19/qwen38-flash-next/requests.csv) · [Summary](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-19/qwen38-flash-next/summary.csv)

## What the tables leave out

The public tables omit raw answers, user and host identifiers, full logs, and third-party question bodies. The upstream revisions and hashes of the question sources are in [public_manifest.json](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1ac9dee43b2d8c834db5021cdbbc923758/data/2026-12-17/quality/public_manifest.json).
