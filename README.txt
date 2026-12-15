Radeon 8050S · Qwen4-35B-A3B · Windows v3.1

如果上次完成 22/35 且只缺 ROCm，完整解压覆盖到上次目录后运行 7-ROCm.cmd。
自动尝试补齐 AMD 官方数学库，首次约 1.68 GB，不修改系统驱动，目标为 13/13。
请同时保留上次和本次的 ZIP 文件。详细原理请查看 README.md。

1. 先等旧测试退出。完整解压，把新版全部文件复制到旧 2-All.cmd 旁，替换同名文件。
   请保留 downloads、Qwen4-AMD-INT4、runtime-3149、results 和已有的 Qwen4-GGUF。
2. 插电、关闭其他模型服务、记下机器的性能和风扇档位。双击 2-All.cmd，按 Y。
   已有 AMD 权重时再下载约 38 GB，建议剩余 50 GB。从零开始建议剩余 90 GB。
   如果下载提示找不到 AMD 缓存，先检查新旧 2-All.cmd 是否在同一目录。
3. 查看第一组 TTFT 和 Decode。完整测试包括 GPU、HIP EP、llama.cpp Vulkan 与 ROCm。
   正常全套为 completed 35/35。某组不支持时请保留 partial 的结果，并查看 Missing 和 Errors。
4. 结果在本目录的 Results-8050S-*.zip。先传到 Mac 并确认可解压，再清空 Windows 硬盘。

1-GPU 仅硬件。3-TPS 读旧成绩和离线补测。4-llama 两后端。5-HIP AMD 全组。
6-Vulkan 和 7-ROCm 各跑一个 llama.cpp 后端。所有详细说明见 README.md。
