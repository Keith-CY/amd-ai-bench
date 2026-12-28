# Lapla Arena data: AMD

This branch holds the results shown in the AMD section of Lapla Arena, https://arena.lapla.si/amd/, and the workflow that builds the site. The tool lives on the `main` branch.

## Add a result

1. Run the benchmark: `amd-ai-bench run`
2. Check it and write the submission file: `amd-ai-bench submit <run folder>`
3. Add the file it wrote to `submissions/`, keeping the name it was given, and open a pull request against this branch. The command prints the name and these steps.

A check validates the file. Once merged, the site rebuilds on its own.

## Rules

- A pull request adds new files under `submissions/` and touches nothing else. Published results are never edited or deleted. To correct a result, submit a new run.
- The file is the one `amd-ai-bench submit` wrote, with its name and contents unchanged. One run is listed once.
- Only runs with the default settings and the pinned engine and model files are accepted. The check recomputes this.
- A run of a server you started yourself (`amd-ai-bench run --endpoint ...`) is accepted too, with any engine and any model. It is listed under the engine and channel it names, for example `ollama · ROCm` or `fastflowlm · NPU`. The server must be on the machine that is measured, and the built-in names `rocm` and `vulkan` cannot be used for it. What such an engine says about itself, such as how much of the model is on the GPU, is shown as its own claim.
- Sending the per-request records is optional: add `requests.jsonl` as `submissions/<same name>.requests.jsonl`. The check recomputes the ranked figures from them. If they match, the run is marked reproducible; if they do not, the pull request fails.
- A result more than 25% from the usual figure for the same machine, model, engine and channel is marked as needing review. It stays listed.

A submission contains the machine model, BIOS, kernel and driver versions and the measurements. It has no host name, serial number or user name. Everything in this branch is public.

Results are self-reported. A run is marked verified only when a maintainer lists its file name in `verified.txt`.
