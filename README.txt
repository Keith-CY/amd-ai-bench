Radeon 8050S · Ryzen AI Max 390 · Windows x64 · 2.0
显卡单测与 Qwen4-35B-A3B 全套压测

开始使用
1. 完整解压到本机可写的短路径，例如 C:\AMDTest。不要在压缩包内运行。
   可把 1-GPU.cmd、2-All.cmd、fixed8050.py 三个文件放到旧版 Start.cmd 旁边，
   以复用已下载的便携 Python 和已校验的缓存。新版无需启动旧的 Start.cmd 或 Start-All.cmd。
2. 插电，关闭其他模型服务。双击以下两个入口之一，再按 Y。
   1-GPU.cmd    只测显卡，首次下载约 15 MB clpeak，不会访问 Hugging Face 或下载模型。
   2-All.cmd    显卡测试、单请求、持续压测和批量测试。含约 340 MB HIP EP 和约 42 GB 权重。
                建议本地 NTFS 磁盘有 50 GB 以上可用空间。旧 GGUF 无法替代本包的 ONNX 权重。
   未检测到合适的 py 启动器或已有便携环境时，需再下载并校验约 12 MB 便携 Python。
   若本机已有 64 位 Python 3.10+，也可在此目录用 python -I -u fixed8050.py gpu
   或 python -I -u fixed8050.py all 直接启动相应测试，无二次确认。
3. 运行期间请勿关闭窗口。需要中断时按 Ctrl+C。最终的 Results-8050S-日期时间-编号.zip
   存在启动目录，原始记录位于 results 子目录。请检查日志后只分享本轮结果 ZIP，勿发模型。
   压测之后如果要重装系统，请先保存好结果。为了对比 Linux，请记下当前功耗模式和图形内存设置。

针对证书验证报错的调整
· 工具版本、下载地址、字节数与 SHA-256 已按官方发布文件固定，无需请求 api.github.com。
  下载调用 Windows 系统目录的 curl.exe，保留 HTTPS 证书校验。不会安装证书或修改网络设置。
· 若仍有 curl.exe (60)，请先核对 Windows 日期、时间和时区，或用可信的其他网络重试。
  不要跳过浏览器的证书警告。若浏览器能正常打开官方链接，也可将下面的官方 ZIP 保持原文件名，
  放到 1-GPU.cmd 所在目录再启动。不要解压这两个官方 ZIP。脚本会先进行本地哈希校验。
  仅测试 GPU 时只需第一个文件，已有可用 Python 后无需再联网。

  https://github.com/krrishnarraj/clpeak/releases/download/3.1.1/clpeak-3.1.1-windows-AMD64.zip
  SHA-256  30ab92526cd5b5605ad4dccfae7cdba856dcb40f5e3637f54e5054d4ebffbf90

  https://github.com/ROCm/hip-ep/releases/download/v0.5.4/hipep_0.5.4_windows.zip
  SHA-256  589b9487695fb1e9556dc8623e7db977f51e7b497b7db1856209775bbed5c17b

测试内容
· clpeak 3.1.1 在 Vulkan 下测显卡，包括本机支持的显存带宽和计算测试。设备不明确时跳过。
· AMD HIP EP 0.5.4 使用 AMD 发布的 Qwen4-35B-A3B INT4 ONNX 权重。每组先预热 1 次。
· 单请求短测 2048 输入、最多生成 256，长测 16384 输入、最多生成 128，各 5 次。
· 90 轮持续负载，每轮输入 4096、最多输出 512。负载前后各做 5 次相同的短测。
· 批量 1、2、4 各测 3 次，每次输入 2048、最多输出 256。多批次支持取决于模型和运行库。
· 结果以原生程序的指标和单位为准。进程计时包含加载、预热，不能反算纯生成速度。
  每组重启进程，可能有冷却间隔。微基准和模型测试衡量不同负载，均无法单独证明硬件极限。
  不自动记录功耗或温度。如需分析降频，请另用 AMD Software 的 Performance > Metrics 记录传感器。
  机器有多张 GPU 时请核对实际负载设备。clpeak 的设备选择与 HIP EP 的执行设备相互独立。

文件和故障处理
· 只从官方发布源 GitHub、Hugging Face 及其下载服务器和 python.org 获取资源。模型下载约 42 GB。
  程序校验发布包 SHA-256，按仓库提交校验模型文件。网络中断后重新启动可尝试续传。
  如缺少校验信息，请核对官方资源。若校验失败，请移走窗口中提示的损坏文件后再试。
· 若 genai_config.json 需要调整，使用临时目录和 NTFS 硬链接引用原始权重，不覆盖原配置。
  脚本在运行期间请求 Windows 避免空闲睡眠，无永久设置变动。不开启远程服务，不上传报告。
· ZIP 仅收录本次测试日志和硬件摘要。打包时尝试隐藏用户主目录和测试目录，建议分享前复核路径。
  run.json 含系统版本、可读取的 CPU/GPU 型号与驱动版本、内存容量、测试配置、返回码和状态。
  summary.txt 摘出部分指标行，完整结果在各组日志中。completed 表示各进程退出码为 0，
  partial、interrupted 或 failed 表示只完成部分、手动中断或失败。单项报错也可以分享结果 ZIP。
  单个命令最长 25 分钟，持续测试最长 2 小时。首次短测或持续负载失败时停止后续推理。
  打包脚本只在模拟环境中做过流程验证。Windows 下载、设备驱动和模型支持须以本机运行结果为准。

不使用本脚本时的手动运行方法
   按下面 AMD 的说明下载 hipep_0.5.4_windows.zip 并解压到 C:\hipep。使用已安装的 hf CLI 下载 AMD 模型。
   hf download amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32 --local-dir C:\models\qwen4
   C:\hipep\bin\model_benchmark.exe -i C:\models\qwen4 -l 2048 -g 256 -w 1 -r 5 -b 1
   C:\hipep\bin\model_benchmark.exe -i C:\models\qwen4 -l 16384 -g 128 -w 1 -r 5 -b 1
   如使用手动配置请参照 HIP EP 官方文档核对 AMDGPU provider。
   clpeak 可在发布页手动获取。在命令行先运行 clpeak.exe --list-devices，按本机编号替换下例中的 0。
   clpeak.exe --devices vulkan:0 -o gpu.clpeak.json

来源
https://www.amd.com/en/developer/resources/technical-articles/2026/day-0-qwen4-35b-a3b-on-amd-ryzen-ai-max.html
https://rocm.github.io/hip-ep/docs/get-started/binary-package/
https://github.com/ROCm/hip-ep/releases/tag/v0.5.4
https://huggingface.co/amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32
https://github.com/krrishnarraj/clpeak/releases/tag/3.1.1
https://www.amd.com/en/resources/support-articles/faqs/DH3-038.html
https://www.python.org/downloads/release/python-3149/
