# Radeon Arena data

This branch holds the results shown on the Radeon Arena site and the workflow that builds it. The tool lives on the `main` branch.

## Add a result

1. Run the benchmark: `radeon-bench run`
2. Check it and write the submission file: `radeon-bench submit <run folder>`
3. Copy `submission.json` to `submissions/<date>-<short name>.json` and open a pull request against this branch.

A check validates the file. Once merged, the site rebuilds on its own.

A submission contains the machine model, BIOS, kernel and driver versions and the measurements. It has no host name, serial number or user name. Everything in this branch is public.

Results are self-reported. A run is marked verified only when a maintainer lists its file name in `verified.txt`.
