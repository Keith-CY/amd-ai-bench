3-TPS.cmd · HIP EP 单请求补测

先等旧测试结束。保留原来的 downloads、Qwen4-AMD-INT4、runtime-3149、results，
把新版完整解压到 2-All.cmd 所在的目录。双击 3-TPS.cmd 会查看最近一次 HIP 记录。
如果旧报告只显示 follow_config，无法根据总耗时恢复生成速度。

按 1 回车测 2048 输入、256 输出。按 2 回车再包括 16384 输入、128 输出。
每组预热一次，正式测三轮。直接回车退出。补测不下载模型或工具。
结果保存在 Results-8050S-*.zip，查看 summary.txt 和 metrics.csv。
2-All.cmd 和 5-HIP.cmd 已经采用这套计时方式。要跑全套时无需另做补测。
