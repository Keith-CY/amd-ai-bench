# Radeon 8050S Bench

在 Windows x64 上测量 AMD Radeon 8050S 的 Vulkan 带宽和计算性能，并使用 AMD HIP EP 测试 Qwen4-35B-A3B 的本地推理速度。目标配置为 Ryzen AI Max 390 与 Radeon 8050S。

## 快速开始

1. 下载仓库 ZIP 并完整解压到本地可写目录，例如 `C:\AMDTest`。全套测试建议使用 NTFS 磁盘，预留至少 50 GB。
2. 连接电源，关闭其他本地模型服务。双击下表中的一个文件，按 **Y** 确认。
3. 等待窗口显示结果路径。在启动目录查看本次生成的 `Results-8050S-*.zip`。

| 入口 | 测试内容 | 首次下载 |
| --- | --- | --- |
| `1-GPU.cmd` | clpeak 3.1.1 显卡微基准 | 约 15 MB，无模型 |
| `2-All.cmd` | 显卡微基准、短输入、长输入、持续负载和批处理 | 另需约 340 MB HIP EP 0.5.4 和约 42 GB 模型 |

启动器优先使用已有的 64 位 Python 3.10+。找不到可用的 Python 启动器时，会使用本目录的便携版 Python，首次下载约 12 MB。也可直接在 PowerShell 中执行以下命令之一，执行后立即开始。

```powershell
python -I -u fixed8050.py gpu
python -I -u fixed8050.py all
```

## 如何读结果

| 测试 | 输入 token | 最大输出 token | 正式轮数 |
| --- | ---: | ---: | ---: |
| 短输入、持续负载前后各一次短测 | 2048 | 256 | 每组 5 |
| 长输入 | 16384 | 128 | 5 |
| 持续负载 | 4096 | 512 | 90 |
| 批量 1、2、4 | 2048 | 256 | 每组 3 |

每组推理先预热一次。批量支持取决于模型和运行库。查看 `run.json` 中的返回码、`summary.txt` 中的指标摘录和各阶段的完整日志。生成速度以推理工具报告的 token/s 为准，进程耗时包含加载和预热。Vulkan 微基准与模型推理使用不同的工作负载，带宽成绩无法直接换算成生成速度。

测试不会自动上传结果。日志可能包含硬件、驱动版本和本地路径，公开前请检查。下载、模型和本地报告已列入 `.gitignore`。

## 下载与验证

脚本调用 Windows 自带的 curl.exe，保留 HTTPS 证书验证，并按固定的 SHA-256 校验工具包。若下载失败，可将官方发布的同名 ZIP 放在脚本旁边，保留压缩格式后重试。模型按首次取得的 Hugging Face 仓库提交下载和校验。

参见[中文详细说明](README.txt)、[clpeak](https://github.com/krrishnarraj/clpeak/releases/tag/3.1.1)、[AMD HIP EP](https://github.com/ROCm/hip-ep/releases/tag/v0.5.4) 和 [AMD Qwen4-35B-A3B INT4 模型](https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32)。工具和模型由各自项目分发。

## 开发测试

运行 `python -m unittest discover -s tests -v`。测试用模拟数据验证下载校验、流程和日志打包，不需要联网或安装 GPU 驱动。尚未在目标 Windows 硬件上完成实测。
