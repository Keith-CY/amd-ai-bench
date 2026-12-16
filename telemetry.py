"""Best effort, machine-wide Windows sampling. Never changes power or driver settings."""

import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

POWERSHELL = (
    Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
)

# Format-independent CIM class names, no process names, no user files. Missing data stays absent.
SAMPLER = r"""
$ErrorActionPreference='SilentlyContinue'
[Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false)
$lhm=Get-CimClass -Namespace root/LibreHardwareMonitor -ClassName Sensor -OperationTimeoutSec 3
while (Get-Process -Id PARENT_PID) {
    $row=[ordered]@{at=[DateTimeOffset]::Now.ToString('o')}
    $eng=Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -OperationTimeoutSec 3 |
        Where-Object {$_.Name -match 'engtype_(3D|Compute)'} | Group-Object { $_.Name -replace '^pid_[0-9]+_', '' } |
        ForEach-Object { ($_.Group | Measure-Object -Property UtilizationPercentage -Sum).Sum }
    if ($null -ne $eng) { $row.peak_engine_pct=($eng | Measure-Object -Maximum).Maximum }
    $mem=Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -OperationTimeoutSec 3
    if ($null -ne $mem) {
        $row.dedicated_bytes=($mem | Measure-Object -Property DedicatedUsage -Sum).Sum
        $row.shared_bytes=($mem | Measure-Object -Property SharedUsage -Sum).Sum
    }
    if ($lhm) {
        $row.sensors=@(Get-CimInstance -Namespace root/LibreHardwareMonitor -ClassName Sensor -OperationTimeoutSec 3 |
            Where-Object { $_.Identifier -match '^/(gpu-amd|amdcpu)/[0-9]+/(temperature|power|clock)/[0-9]+$' -and
                          $_.Name -match 'GPU|CPU Package|Tctl|PPT|SoC' -and $null -ne $_.Value } |
            Select-Object Identifier,Name,SensorType,Value)
    }
    if ($row.Count -gt 1) { [Console]::WriteLine(($row | ConvertTo-Json -Compress -Depth 4)) }
    Start-Sleep -Seconds 5
}
"""


@contextmanager
def record(folder, info):
    if os.name != "nt" or info["mode"] in ("short", "quick"):
        yield
        return
    path = folder / "telemetry.jsonl"
    child = None
    with path.open("wb") as stream:
        try:
            child = subprocess.Popen(
                [
                    str(POWERSHELL),
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    SAMPLER.replace("PARENT_PID", str(os.getpid())),
                ],
                stdout=stream,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except OSError:
            print("Cannot start sensor collection. Continuing.")
        try:
            yield
        finally:
            if child and child.poll() is None:
                child.terminate()
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    samples = []
    for line in path.read_text("utf-8-sig", errors="ignore").splitlines():
        try:
            row = json.loads(line)
            if isinstance(row, dict) and row.get("at"):
                samples.append(row)
        except ValueError:
            continue
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples), encoding="utf8")
    info["telemetry"] = {
        "scope": "whole system, including idle/downloads",
        "samples": len(samples),
        "sensor_samples": sum(bool(row.get("sensors")) for row in samples),
    }
