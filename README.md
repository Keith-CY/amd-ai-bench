# Radeon Arena data

This branch holds the results shown on the Radeon Arena site and the workflow that builds it. The tool lives on the `main` branch.

## Add a result

1. Run the benchmark: `radeon-bench run`
2. Check it and write the submission file: `radeon-bench submit <run folder>`
3. Add the file it wrote to `submissions/`, keeping the name it was given, and open a pull request against this branch. The command prints the name and these steps.

A check validates the file. Once merged, the site rebuilds on its own.

## Rules

- A pull request adds new files under `submissions/` and touches nothing else. Published results are never edited or deleted. To correct a result, submit a new run.
- The file is the one `radeon-bench submit` wrote, with its name and contents unchanged. One run is listed once.
- Only runs with the default settings and the pinned engine and model files are accepted. The check recomputes this.
- Sending the per-request records is optional: add `requests.jsonl` as `submissions/<same name>.requests.jsonl`. The check recomputes the ranked figures from them. If they match, the run is marked reproducible; if they do not, the pull request fails.
- A result more than 25% from the usual figure for the same machine, model and backend is marked as needing review. It stays listed.

A submission contains the machine model, BIOS, kernel and driver versions and the measurements. It has no host name, serial number or user name. Everything in this branch is public.

Results are self-reported. A run is marked verified only when a maintainer lists its file name in `verified.txt`.
