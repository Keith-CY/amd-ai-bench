# Radeon 8050S Bench · Windows v3.1

为 Ryzen AI Max 390、Radeon 8050S 和 128 GB 统一内存准备的重装前基准。语言模型固定为 **Qwen4-35B-A3B**，仅测文本推理。脚本不改 BIOS、显存分配、电源方案或驱动，不上传结果。

## v3.1 · 只补测缺失的 ROCm 项目

如果 v3 的结果为 `partial 22/35`，且 `llama-ROCm-devices.txt` 仅列出 `(none)`，把新版完整解压覆盖到原脚本目录，保留模型、downloads 和 results。在 PowerShell 运行 `.\7-ROCm.cmd`，按 Y。成功时应显示 `completed 13/13`，单独保存本次 ZIP。无需再跑 HIP EP 和 Vulkan。

b13304 Windows 版的 `ggml-hip.dll` 依赖 `hipblas.dll`，其 ZIP 没有携带这个 DLL。工具先按原来的方式枚举设备。ROCm 没有列出 GPU 时，自动下载 [AMD 官方 ROCm 10.0.0 gfx1151 包](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.0.0.tar.gz)（约 1.68 GB，缓存到 downloads，预留 8 GB 空间用于补测）。核对长度和 SHA-256 后，仅提取配套的五个数学库 DLL、hipInfo.exe 及 250 个计算内核和数据文件到本次临时目录。只设置子进程的环境，未修改系统 PATH、注册表或驱动。已识别 8050S 时跳过额外下载。如果已有其他 ROCm 设备但目标不明确，不会自动切换到别的 GPU。

第一次探测记录在 `llama-ROCm-first-devices.txt`，第二次在 `llama-ROCm-devices.txt`。若仍失败，请先查看 `run.json` 的 `llama.ROCm.runtime` 和 [AMD 支持矩阵](https://rocm.docs.amd.com/en/docs-10.0.0/compatibility/compatibility-matrix.html)。驱动、运行库和系统版本均可能影响结果，换驱动后应单独记录版本。已验证官方压缩包内容、依赖和提取逻辑，实际 Windows GPU 兼容性待实机确认。

## 从旧版升级

1. 等旧版测试退出。下载 [main 分支 ZIP](https://github.com/Keith-CY/radeon-bench/archive/refs/heads/main.zip)，完整解压。把解压后 **包含 `2-All.cmd` 的目录里的全部文件** 复制到旧版 `2-All.cmd` 所在目录，选择替换同名文件。不要额外嵌套一层目录。
2. 保留原来的 `Qwen4-AMD-INT4`、`downloads`、`runtime-3149`、`results`。已有 AMD 模型会先校验再复用。两种 llama.cpp 后端共用 `Qwen4-GGUF`，首次另外下载约 38 GB，建议再留 50 GB 空间。从零开始建议留 90 GB。使用本地可写的 NTFS 短路径，例如 `C:\AMDTest`。
3. 接通电源，关闭其他推理进程、游戏和录屏。记下机器的性能/风扇模式及 UMA 分配，保持两次系统测试设置一致。双击 **`2-All.cmd`**，按 **Y**。已有 AMD 模型却看到 `No AMD cache here` 时先按 N，检查是否解压错层。
4. 看到第一组正式的 `TTFT` 和 `Decode` 数字后可以让它继续。每个推理模式须通过预热和数据校验。HIP 短测未取得有效成绩时会跳过该组长压测，其他独立项目仍会尝试。按 Ctrl+C 请求停止，避免直接关窗口。
5. 结束后查看 **`Results-8050S-*.zip`** 中的 `summary.txt`。**重装前把结果 ZIP 复制到 Mac 或其他磁盘并确认能解压**。如果补跑过某一项，也保留这次生成的新 ZIP。可另备份模型目录和 `downloads` 中的元数据，减少重复下载。不要上传模型文件。

## 选择入口

| 双击 | 运行范围 | 命令行模式 |
| --- | --- | --- |
| `1-GPU.cmd` | clpeak Vulkan 硬件微基准，无需模型 | `gpu` |
| **`2-All.cmd`** | 全套，含下方各类测量，无需先补测 | `all` |
| `3-TPS.cmd` | 查看以前的记录，按 1 或 2 离线补测 HIP EP | `check` |
| `4-llama.cmd` | 两个 llama.cpp 后端，含微基准和六种推理组合 | `llama` |
| `5-HIP.cmd` | AMD HIP EP 全部八组，含 90 轮 | `hip` |
| `6-Vulkan.cmd` | 只重测 llama.cpp Vulkan | `vulkan` |
| `7-ROCm.cmd` | 只重测 llama.cpp ROCm | `rocm` |

无需管理员权限或 pip。优先复用本目录的便携 Python，其次检查 `py.exe -3` 的 64 位 Python 3.10+。需要时通过 python.org 下载并校验便携 Python 3.14.9，约 12 MB。补测入口禁止下载。已安装 64 位 Python 时也可在本目录执行 `python -I -u fixed8050.py all`，替换最后一个参数即可选择范围。直接输入 `short` 或 `quick` 可跳过补测菜单。

## 全套测什么

**1. clpeak Vulkan** 测 8050S 支持的带宽与计算项目。报告列出各测试内的峰值，包括全局内存带宽 GB/s 和 FP32 TFLOPS。其他精度以设备实际支持为准。完整数据在 `gpu.clpeak.json`。带宽和算力不能直接换算成 Qwen4 的生成速度。

**2. AMD HIP EP 0.5.4** 采用 AMD INT4 ONNX 权重和 AMDGPU / hip 配置。每组额外预热一次，使用固定种子的合成 token。短测、长测、持续负载前后以及 batch 1 使用同一次模型加载。Batch 2 和 4 分进程运行，便于保留其他组的成绩。

| 项目 | 每条输入 / 输出 token | 正式轮数 |
| --- | ---: | ---: |
| 短输入、压测前、压测后 | 2048 / 256 | 各 5 |
| 长输入 | 16384 / 128 | 5 |
| 持续负载 | 4096 / 512 | 90 |
| Batch 1、2、4 | 2048 / 256 | 各 3 |

旧版 `model_benchmark.exe` 可能只输出 `Execution provider: follow_config`，进程退出码为 0 也无法还原当时的 TPS。v3 直接调用同一发行包的 ONNX Runtime GenAI C API，每轮保存实际输出数量和主机端计时。批量 decode TPS 为所有序列首 token 之后的总生成数除以耗时。TTFT 从提交输入至首 token 对主机可见，排除模型加载和生成器创建。`input_to_first_tps` 包含首 token 开销，不能当作纯 prefill。设备明确报告为 CPU 时拒收。若显示 `unreported`，请另查 GPU 负载。指定执行后端也不能证明每个算子都由 GPU 执行。

**3. llama.cpp b13304** 的 Windows Vulkan 和 ROCm 使用同一份 Unsloth UD-Q4_K_M 双分片 GGUF。每个后端先运行 `llama-bench`，对 pp512、pp4096、tg128、预填充 4096 后的 tg128 各测 5 轮，报告工具的平均值。使用 8 线程、批大小 2048、微批 512、F16 KV、Flash Attention 开启、`-ngl 999`、`-lzm auto`。指定设备为识别到的 8050S。

每个后端再启动本地 `llama-server`，分别测普通解码、MTP（最多 3 个草稿 token）、DFlash2（最多 7 个）。各模式先做一次 512 / 32 预热，再测 512 / 128、2048 / 256、16384 / 128，每组 3 轮。上下文 18432，单请求，固定预分词输入，温度 0，禁用提示词缓存。输入指纹、实际长度、服务端 prefill / decode TPS 和客户端流式 TTFT 都会记录。能逐一确认输出 token 数量时还给出 `stream_tps`。推测解码必须实际返回草稿统计，`acceptance_pct` 为总接受数除以总草稿数，`speedup_vs_plain` 只与同后端同输入长度的普通模式比较。

## 结果和对照

- `completed 35/35` 表示全套采集成功，包括 1 组 clpeak、8 组 HIP EP、8 个 llama-bench 项目和 18 组流式推理。选单项时分母会变。`partial` 保留成功项，`Missing` 和 `Errors` 列出要补的部分。某些驱动、量化、批量或草稿组合可能不受支持。只重跑对应的入口即可。
- `summary.txt` 汇总主要指标、相对普通解码的倍数和持续负载前后变化。`metrics.csv` 是推理分组中位数。`run.json` 包括版本、参数、模型修订、逐轮数据和微基准。运行中 HIP 每轮保存到 `hip-*.json`，进程结束后再汇总。强制关窗时已写出的数据可从 `results` 子目录取回。
- 尽量记录 Windows 版本、驱动、物理内存及电源计划 GUID。电源计划不能说明厂商性能档位。完整测试期间每隔约 5 秒尝试通过 Windows CIM 采集全机最忙的 3D/Compute 引擎及显存占用。如果已有 LibreHardwareMonitor 提供 WMI 数据，会同时记录可用的 AMD 温度、功耗和频率。查看 `telemetry.jsonl` 并按时间匹配测试阶段。全机数据还包含其他进程和下载时间。没有传感器读数时可用 AMD Software 的 Performance → Metrics 另存日志。速度变化本身不能证明热降频。
- 跨系统比较优先复用相同 GGUF、修订、提示词指纹、推理参数及供电条件。AMD ONNX 和 llama.cpp 使用不同量化、输入及计时方法，不能把两者差距全部归因于驱动。这里测得的是这些配置下的表现，无法证明硬件的绝对上限。

## 下载与隐私

Windows 系统 curl.exe 保持 HTTPS 证书验证，下载中断可保留 `.part` 后重跑。工具 ZIP 按源码内固定的字节数与 SHA-256 校验，也可将对应版本的原始 ZIP 放在脚本旁。AMD 模型首次下载时记录提交号，之后复用已校验缓存。GGUF 固定至 [3260a77](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)，依据该修订的文件元数据校验。校验失败时只移走报错的那一个文件再重试。

llama-server 只监听 127.0.0.1 的随机端口，使用临时密钥，结束后关闭。结果 ZIP 只打包本次指定的日志和指标，尝试替换主目录及测试路径。仍会有硬件和驱动信息，公开前请先检查。脚本、测试与说明不包含权重或二进制程序。

[clpeak 3.1.1](https://github.com/krrishnarraj/clpeak/releases/tag/3.1.1) · [AMD HIP EP 0.5.4](https://github.com/ROCm/hip-ep/releases/tag/v0.5.4) · [AMD INT4](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32) · [llama.cpp b13304](https://github.com/ggml-org/llama.cpp/releases/tag/b13304) · [GGUF 和草稿](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

开发者可运行 `python -m unittest discover -s tests -v`。离线测试使用模拟输入和本地服务，Linux 上有 cc 时还会编译一个小型 C 接口测试库。模拟测试不能代替 Windows 实机验证。
