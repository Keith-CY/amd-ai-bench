Radeon 8050S | Windows x64 | v3.1

Extract the complete archive to a writable folder. Keep the numbered launchers,
run.cmd and all top-level Python files together. To reuse a previous download,
keep the downloads, Qwen4-GGUF and Qwen4-AMD-INT4 folders in the same directory.

Use AC power, close other inference jobs and launch one test at a time.
Use a regular user account. No system-wide Python installation is required.

1-GPU.cmd      clpeak for Vulkan. No language model.
2-All.cmd      All 35 groups. Allow about 80 GB of downloads on a new system.
3-TPS.cmd      Review HIP EP records or run a short offline follow-up.
4-llama.cmd    Vulkan and ROCm on the same Q4 GGUF.
5-HIP.cmd      ONNX INT4 with HIP EP. Includes 90 sustained requests.
6-Vulkan.cmd   Vulkan only.
7-ROCm.cmd     ROCm only.

The llama.cpp tests share about 38 GB of models. The HIP EP tests use a
separate model of about 42 GB. The Windows ROCm fallback can fetch an extra
1.68 GB of AMD libraries if the initial device list is empty. Leave space for
temporary runtime files. On a failed transfer, keep .part files for resumption.

Look under results for each run. Start with summary.txt and metrics.csv.
A partial run may contain useful successful groups. Check the status and the
missing list before comparing results. Keep raw logs private.

See TPS-README.txt for HIP EP and README.md for Linux and measured data.
