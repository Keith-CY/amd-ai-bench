# Qwen3.8-Flash-Next on the Radeon 8050S

At **262,144 input tokens**, the first token arrived after a median **938.37 seconds** (15 min 38 s). The other 127 tokens took a median **6.22 seconds**. A decode rate of **20.48 tokens/s** describes only the generation phase. With prompt reuse disabled, waiting for the first token accounted for 99.34% of request time at this length.

All 21 requests ran on **Vulkan** with MTP off. ROCm timed out during server startup in both batches. These runs provide no ROCm throughput measurements or backend comparison.

## Results

Each row shows the median of three trials on an AMD Ryzen AI Max 390 with Radeon 8050S graphics. Rates are in tokens per second. TTFT is the time to the first streamed token. Wall time includes the entire request. Both exclude setup and warm-up.

| Input tokens | Output tokens | Prefill | Decode | TTFT (s) | Wall time (s) | Peak VRAM (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 128 | 443.10 | 29.28 | 1.16 | 5.49 | 61.109\* |
| 2,048 | 256 | 481.28 | 28.82 | 4.26 | 13.13 | 61.109\* |
| 16,384 | 128 | 434.34 | 27.81 | 37.73 | 42.25 | 61.109\* |
| 32,768 | 128 | 393.97 | 27.05 | 83.18 | 87.88 | 61.617 |
| 65,536 | 128 | 353.21 | 26.16 | 185.55 | 190.42 | 62.743 |
| 131,072 | 128 | 315.49 | 23.52 | 415.48 | 420.88 | 64.840 |
| 262,144 | 128 | 279.38 | 20.48 | 938.37 | 944.58 | 69.444 |

\* The first three sizes share a single memory trace. Its peak applies to the entire short batch. Long runs have labeled samples for each input size. Peaks are maxima of approximately one-second samples of the device counter. The system has 128 GB of unified memory with 96 GiB allocated to graphics. The VRAM counter alone cannot establish total RAM use or how much of the mapped weight file was resident.

The three 256K trials each processed 262,144 tokens with no prefix hits or truncation and produced 128 tokens. Decode ranged from 20.00 to 20.50 tokens/s. This was a **264,192-token slot with YaRN at 1.0078125×** to leave space for output beyond the 262,144-token native window. All lower settings used native scaling. The 8,192-token point was not run. These fixed-length trials measure latency and throughput only. They do not evaluate long-context recall or answer quality.

## Reproduction protocol

1. Use the [four UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-IQ4_XS) and the Ubuntu Vulkan build of [llama.cpp b13304](https://github.com/ggml-org/llama.cpp/releases/tag/b13304). Check the file sizes and digests against [metadata.json](metadata.json).
2. Start a private, single-slot `llama-server` with the first shard, `common_args` and the matching server entry's `-c`, `--timeout` and `extra_args`. The first three lengths shared an 18,432-token slot. Restart the server for each subsequent length. The recorded configuration uses memory mapping, lazy loading, FP16 K/V and 49/49 layers on the GPU.
3. Build token IDs using the synthetic records and task from [make_prompts](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1/linux/context.py). Select only the lengths in the table. The count includes the template. Check a short arithmetic answer and warm up each server with 512 input and 32 output tokens. Exclude both requests from the results.
4. At each length, send three consecutive streaming `/completion` requests using the token IDs and the output limit above. Use temperature 0, seed 8050, `return_tokens=true`, `ignore_eos=true` and `cache_prompt=false`. Reject truncation, cache hits, draft tokens or a length mismatch. The historical launchers used the same task as the Qwen4 sweep with a separate model and server configuration.

## Audit trail

- [requests.csv](requests.csv) contains all 21 individual timings and server rates. The first runner checked lengths and caching but omitted the response counters from its export. Those cells remain empty for the nine short requests. The other twelve retain the observed counts and truncation flag.
- [summary.csv](summary.csv) gives medians, minima and maxima, plus peak VRAM and minimum available system memory. Compute `wall_s - ttft_s` and `100 × ttft_s / wall_s` for each trial before taking medians.
- [telemetry.csv](telemetry.csv) contains 5,112 memory samples. Time is relative to each batch. Input and repeat labels are blank for the shared short trace. The long trace includes only samples labeled with a measured request, with gaps during server setup and warm-up. Sampling boundaries may include brief transitions.
- [metadata.json](metadata.json) records the environment, weight and executable archive digests, launcher fingerprints, prompt hashes, startup outcomes and context settings.

The tables were audited offline with `tools/verify_data.py`, which is in [commit 71357d1](https://github.com/Keith-CY/amd-ai-bench/blob/71357d1/tools/verify_data.py).
