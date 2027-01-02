# When something goes wrong

Each section starts with the message the tool prints. If yours is not here, [open an issue](https://github.com/Keith-CY/amd-ai-bench/issues/new/choose) with the output of `aab probe` and the last lines the run printed.

## Where things are

- **Downloads and runs** go under `~/amd-ai-bench` (or `~/radeon-bench`, if that folder is already there from the tool's earlier name). `AMD_AI_BENCH_HOME` moves it. Engines are in `engines/`, models in `models/`, runs in `runs/`.
- **A run folder** holds `result.json`, `requests.jsonl`, `report.html` and `logs/`, where each engine server writes `<model>-<backend>.log`. The log says where the model was placed and why a server stopped.
- **`aab probe`** prints what the tool sees: firmware, kernel, memory split, GPUs, the ROCm kernel interface and sensors. It holds no host name, user name or serial number, so it is safe to paste into an issue.

## The machine

**`no AMD GPU found under /sys/class/drm; this tool runs on Linux with the amdgpu driver`**
The tool measures on Linux with the `amdgpu` kernel driver. Check `lsmod | grep amdgpu`. In a container, pass the GPU devices in (`/dev/dri`, and `/dev/kfd` for ROCm).

**`no read/write access to /dev/kfd (is the user in the render group?)`**
ROCm needs `/dev/kfd`. Add yourself to the groups that own it, then log out and in again:

~~~sh
ls -l /dev/kfd /dev/dri/renderD*     # usually group render
sudo usermod -aG render,video "$USER"
~~~

Vulkan does not need `/dev/kfd`, so the Vulkan cells still run.

**`2 AMD Vulkan devices; multi-GPU hosts are not supported yet`** (or `ROCm devices`)
A desktop Ryzen 7000 or 9000 has a small graphics core of its own, so with a Radeon card beside it the engine lists two AMD devices, and the tool does not yet pick one. Until it does, either turn off the integrated graphics in the firmware setup, or start a server on the card yourself and measure it with `aab run --endpoint http://localhost:<port>/v1`. The tool starts its engines with a clean environment, so `GGML_VK_VISIBLE_DEVICES` and `HIP_VISIBLE_DEVICES` do not reach them.

**`no AMD Vulkan device listed by the engine`**
The Vulkan driver is missing or does not see the GPU. Install Mesa's RADV driver (`mesa-vulkan-drivers` on Debian, Ubuntu and Fedora, `vulkan-radeon` on Arch) and check that `vulkaninfo --summary` lists the Radeon.

## ROCm

**`no ROCm runtime found and none is pinned for gfx…; pass --rocm-runtime DIR`**
The tool downloads a pinned ROCm runtime only for the GPU families in [`registry/runtimes.json`](../registry/runtimes.json): today gfx1151 (Radeon 8050S and 8060S). For another family, point it at a ROCm you installed, a folder with `lib/libamdhip64.so`:

~~~sh
aab run --rocm-runtime /opt/rocm
~~~

A run with a ROCm other than the pinned one is listed in the arena's "fastest reachable" column. The Vulkan cells run either way.

**`no ROCm runtime found and the GPU's compute target is unknown (no /sys/class/kfd node); pass --rocm-runtime DIR`**
The kernel does not expose the ROCm interface for this GPU, so the tool cannot tell which runtime fits. Check `ls /sys/class/kfd/kfd/topology/nodes`; a kernel built without `HSA_AMD` has none.

**`not enough free space under … for ROCm … (… GB needed)`**
The pinned ROCm runtime is a 1.8 GB download, and unpacking it needs about 13 GB free. Free space there, or move the tool's folder with `AMD_AI_BENCH_HOME`.

**`… exists but is not a complete ROCm … install; remove it or pass --rocm-runtime DIR`**
An earlier unpack stopped halfway. Remove the folder the message names; the next run unpacks it again.

## Downloads

**Slow or blocked downloads from Hugging Face**
Set `HF_ENDPOINT` to a mirror, as the Hugging Face tools read it:

~~~sh
HF_ENDPOINT=https://hf-mirror.com aab run
~~~

Every pinned file is checked against its SHA-256 sum after the download, so a mirror cannot change what is measured. For a model of your own (`--model hf:…`), the checksum comes from the file list the mirror serves. `HF_TOKEN` is sent to huggingface.co only, never to a mirror, so private and gated repositories need huggingface.co itself. Engines come from GitHub releases and the ROCm runtime from AMD's repository; each download line names its host.

**`download of … failed verification`**
The file arrived incomplete or changed on the way. Run again: a download that stopped halfway goes on where it stopped, and a whole file with the wrong content is removed, so the next run fetches it again.

**`SHA-256 mismatch for …`**
A file already on disk, of the right size, is not the pinned one: it was changed or copied in from elsewhere. Remove the file the message names and run again.

**`… is not staged and --offline is set`**
With `--offline` nothing is downloaded. Run once without it, or copy the files into the tool's folder first (`--search DIR` also looks in another folder).

**`cannot list … on Hugging Face (…); for a private or gated repository set HF_TOKEN`**
The repository does not exist, is private or gated, or Hugging Face is out of reach. Set `HF_TOKEN` for a gated one, or give the path of a `.gguf` file you already have.

## The model does not fit

**`the model is not fully on the GPU`** (`unexpected_fallback`) or **`the engine reported an allocation failure`** (`out_of_memory`)
The model needs more graphics memory than the engine could get. `aab models` lists the pinned models and whether each fits. On a Ryzen AI chip, the share of RAM the firmware sets aside for the GPU decides it: a larger setting in the firmware setup (often called UMA frame buffer size) gives the GPU more. On a discrete card, pick a smaller model.

**`server exited with … during startup: one buffer would be larger than the device allows`**
One tensor is larger than the largest buffer the driver allows, which Vulkan limits more than ROCm. This happens with `--tensors-on-gpu` on Vulkan; use ROCm for that run.

**`not healthy after … s`**
The engine server did not answer in time. Its log in the run folder's `logs/` says why: a model still loading from a slow disk, or a crash.

## Servers you started

**`nothing answered at …/models; start the server first, or name the model with --endpoint-model`**
Nothing listens at that address, or the server has no OpenAI-style `/v1/models`. Check the port, and that the address ends in `/v1` (`/api/v1` for Lemonade).

**`the server did not report token counts (…); it must support stream_options.include_usage`**
The tool counts tokens from what the server reports in a streamed reply. Update the server, or use one that reports usage.

**`…: only a server on this machine can be measured (localhost or 127.0.0.1)…`**
Results are filed under this machine's hardware, so the server must run here.

**Loom: `model parameters exceed the physical pool budget`**
On a machine that sets aside most of its RAM for the GPU, Loom 0.3.0 counts only the memory the system has left. The fix with a fixed pool in GPU memory is in [Commands](commands.md), under `--loom`.

## Readings

**Power shows `–`**
The tool reads the amdgpu driver's power sensor of the measured card (`power1_average`, or `power1_input` where the driver gives only that) and needs no root. `aab probe` lists the sensors it found under `sensors.hwmon`.

**What the watts mean**
On a chip with integrated graphics, such as a Ryzen AI Max, the reading is package power: CPU, GPU and the rest of the chip. On a discrete card it is the card alone, without the CPU. The report, the arena and `aab compare` say which; the two are never ranked against each other. Neither is outlet power.
