# How much does MTP help by workload?

On this Radeon 8050S, enabling multi-token prediction (MTP) increased decode throughput in **91 of 96** paired trials. **86 of 96** requests also finished sooner. Code generation showed the largest increase. The earlier synthetic coding benchmark is a poor guide to everyday conversation.

The test used Qwen4-35B-A3B on Ubuntu 26.04.1, llama.cpp b13304 and ROCm 10.0.0. Both UD-Q4_K_M and Q8_0 used the same Q8_0 draft with a maximum of three tokens. The runner verified all 42 layers on the GPU in each of 12 blocks. No measured request reused prompt tokens.

## Measured results

Each row represents four prompts, two in English and two in Chinese, repeated three times. Off and on are median decode rates in tokens/s. Gain is the median percentage increase within pairs. Saved time is the median of the paired differences in total request time. Acceptance is the sum of accepted draft tokens divided by the total proposed in that row.

| Workload | Main | MTP off | MTP on | Accepted | Decode gain | Time saved | Capped off / on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Conversation | Q4 | 45.05 | 51.62 | 36.1% | +14.6% | 1.22 s | 3 / 0 |
| Conversation | Q8 | 41.95 | 49.25 | 38.8% | +18.0% | 0.97 s | 3 / 3 |
| Writing | Q4 | 45.03 | 49.07 | 31.7% | +8.9% | 0.56 s | 0 / 0 |
| Writing | Q8 | 41.98 | 48.00 | 33.7% | +14.4% | 1.65 s | 0 / 0 |
| Code | Q4 | 44.96 | 80.69 | 77.7% | +79.5% | 10.05 s | 9 / 12 |
| Code | Q8 | 41.88 | 74.54 | 79.8% | +78.0% | 10.69 s | 9 / 12 |
| Summary | Q4 | 39.98 | 63.75 | 66.5% | +63.1% | 2.44 s | 0 / 0 |
| Summary | Q8 | 37.53 | 59.36 | 67.1% | +56.9% | 4.35 s | 0 / 0 |

With MTP on, Q8 accepted a larger share of draft tokens in every category. Q4 still had the higher median decode rate in all four. Across these prompts, acceptance alone does not predict absolute throughput across different main models.

## Why speed and time can disagree

- **Code.** All 24 MTP replies reached the 1,024-token ceiling, compared with 18 of 24 plain replies. Among the 18 pairs where both modes generated 1,024 tokens, the median rate ratios were 1.81× for Q4 and 1.78× for Q8 (nine pairs each). These figures describe sustained generation. The test did not check whether the code was complete or correct.
- **Writing.** All five decode slowdowns came from the same Chinese personal essay, `writing-2`. Draft acceptance was 23.2% for Q4 and 24.6% for Q8. Both median decode rates fell by about 5%. Median response length also fell, from 460 to 374 tokens for Q4 and from 480 to 372 for Q8.
- **Conversation.** In `chat-4`, median Q8 response length rose from 24 to 251 tokens. Generation sped up, but the median request took 5.44 s instead of 0.88 s. A faster token rate does not guarantee a shorter wait.

## Long-document summaries

| Prompt size | Main | MTP off, t/s | MTP on, t/s | Accepted | Median paired decode gain | Median paired time reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8K | Q4 | 42.44 | 70.87 | 68.7% | +67.0% | 17.8% |
| 8K | Q8 | 39.68 | 62.71 | 67.7% | +58.0% | 21.2% |
| 32K | Q4 | 37.51 | 59.48 | 64.6% | +58.6% | 5.4% |
| 32K | Q8 | 35.38 | 55.31 | 66.5% | +56.3% | 10.1% |

Each row covers one prompt per language and three rounds. Inputs including the chat template contained 8,213 or 8,227 tokens and 32,742 or 32,789 tokens. At 32K, prompt processing consumed about 80% of the median plain request on a per-pair basis, estimated from input tokens divided by prefill rate and wall time. Only the remaining generation phase directly benefits from faster decoding.

## Files and limits

| File | Contents |
| --- | --- |
| [metadata.json](metadata.json) | Hardware, engine, quantization, checksums, settings and execution order |
| [requests.csv](requests.csv) | 192 measured requests, token rates, finish reasons, draft counts and hashes |
| [paired.csv](paired.csv) | 96 off/on pairs keyed by quantization, prompt ID and round |
| [summary.csv](summary.csv) | Eight workload summaries |
| [by_prompt.csv](by_prompt.csv) | 32 prompt and quantization summaries |

The 16 original [prompts](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1/linux/workloads.py) represent examples of each task. Repeats measure run-to-run variation on the same inputs. No pair had identical response hashes. With natural stopping, wall time depends on response length and content. This run measured speed and acceptance only. For separate quality measurements, see the [paired evaluation](../quality/scores.csv).

The measurement window lasted 56 minutes and 2 seconds including setup and warm-ups. Request timings exclude both. The runner used one slot, temperature zero, thinking disabled and no prompt reuse. The [protocol](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1/linux/README.md) and the consistency checks (`tools/verify_data.py`) are in commit 71357d1.
