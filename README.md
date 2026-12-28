# AMD lab data for Lapla Arena

Measurements that are not arena results: experiments on how engines behave on one machine. The tool lives on the `main` branch and the arena results on `arena-data`.

Everything here is public. It holds measurements, the machine model and software versions; no host name, serial number or user name.

## What is here

| Folder | What |
|---|---|
| `interference/2026-12-24/` | The GPU and the NPU running Qwen4-35B-A3B at once on a Ryzen AI Max 390 with 128 GB. `pair-and-bubbles.json`: each engine alone, beside processes that copy memory or spin, and both together. `gpu-duty.json`: the NPU beside a GPU engine that is busy part of the time. `gpu-duty-sensors.jsonl`: package power, clocks and temperatures once a second during that run. `interf.py`, `interf2.py`: the scripts that made them. |
| `phases/2026-12-23/` | One model alone on the GPU, split into loading, reading prompts and writing replies, with the sensor recording of each channel. Written by `aab run`. |
| `standby/2026-12-24/` | Package power and memory with nothing running and with each of the four engines loaded and waiting for a request, 60 seconds per state. `standby.py`: the script that made it. |
| `long-input/2026-12-24/` | One 32k-token input on the CPU and NPU channels: two prompts, each sent twice, with the wait for the first token and the reply speed. `long_input.py`: the script that made them. |
| `site/` | Pages copied into the arena site as they are. `site/interference/` is served at `/amd/interference/`. |
| `tools/build.py` | Rebuilds `site/interference/index.html` from the data: `python3 tools/build.py . site/interference/index.html` |

## Limits

Small samples: two or three requests a point, one machine. Package power is what the chip reports about itself, not outlet power. The memory copy rate is counted by the copying processes, not by a hardware counter. These are notes on a method, not rankings.
