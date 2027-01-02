//! Low-level description of an AMD host. Read-only. Unreadable values are null, never guessed.
//! Host names, serial numbers, MAC addresses and filesystem UUIDs are not collected.

use serde_json::{json, Map, Value};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

fn read(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn num(path: impl AsRef<Path>) -> Option<i64> {
    read(path)?.parse().ok()
}

fn dirs(path: &str) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = fs::read_dir(path).into_iter().flatten().flatten().map(|e| e.path()).collect();
    v.sort();
    v
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn distinct(attr: &str) -> Vec<String> {
    let set: BTreeSet<String> = dirs("/sys/devices/system/cpu").iter().filter_map(|p| read(p.join("cpufreq").join(attr))).collect();
    set.into_iter().collect()
}

fn cpu() -> Value {
    let info = read("/proc/cpuinfo").unwrap_or_default();
    let field = |name: &str| info.lines().find(|l| l.starts_with(name)).and_then(|l| l.split(':').nth(1)).map(|s| s.trim().to_string());
    let flags = field("flags").unwrap_or_default();
    let has = |f: &str| flags.split_whitespace().any(|x| x == f);
    let cores: BTreeSet<(String, String)> = info
        .split("\n\n")
        .filter_map(|block| {
            let get = |k: &str| block.lines().find(|l| l.starts_with(k)).and_then(|l| l.split(':').nth(1)).map(|s| s.trim().to_string());
            Some((get("physical id")?, get("core id")?))
        })
        .collect();
    json!({
        "model": field("model name"),
        "family": field("cpu family"),
        "microcode": field("microcode"),
        "logical": std::thread::available_parallelism().map(|n| n.get()).ok(),
        "cores": (!cores.is_empty()).then_some(cores.len()),
        "smt": read("/sys/devices/system/cpu/smt/control"),
        "simd": {"avx2": has("avx2"), "avx512f": has("avx512f"), "avx512_vnni": has("avx512_vnni"), "avx512_bf16": has("avx512_bf16")},
        "scaling_driver": distinct("scaling_driver"),
        "amd_pstate": read("/sys/devices/system/cpu/amd_pstate/status"),
        "governor": distinct("scaling_governor"),
        "energy_performance_preference": distinct("energy_performance_preference"),
        "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
        "max_frequency_khz": num("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"),
    })
}

fn memory() -> Value {
    let mut m = Map::new();
    for line in read("/proc/meminfo").unwrap_or_default().lines() {
        let mut p = line.split_whitespace();
        if let (Some(k), Some(v)) = (p.next(), p.next().and_then(|v| v.parse::<i64>().ok())) {
            if matches!(k, "MemTotal:" | "SwapTotal:" | "HugePages_Total:") {
                m.insert(k.trim_end_matches(':').to_string(), json!(v));
            }
        }
    }
    m.insert("unit".into(), json!("kiB, except HugePages_Total (pages)"));
    m.insert("transparent_hugepage".into(), json!(read("/sys/kernel/mm/transparent_hugepage/enabled")));
    m.insert("swappiness".into(), json!(num("/proc/sys/vm/swappiness")));
    m.insert("ttm_pages_limit".into(), json!(num("/sys/module/ttm/parameters/pages_limit")));
    Value::Object(m)
}

/// AMD GPUs seen by the kernel, with the memory split that decides what fits.
pub fn gpus() -> Vec<Value> {
    let mut out = Vec::new();
    for card in dirs("/sys/class/drm") {
        let name = card.file_name().unwrap_or_default().to_string_lossy().to_string();
        let dev = card.join("device");
        let is_card = name.strip_prefix("card").is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
        if !is_card || read(dev.join("vendor")).as_deref() != Some("0x1002") {
            continue;
        }
        let driver = fs::read_link(dev.join("driver")).ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()));
        let levels = |file: &str| read(dev.join(file)).map(|t| t.lines().map(|l| l.trim().to_string()).collect::<Vec<_>>());
        out.push(json!({
            "card": name,
            "pci_device": read(dev.join("device")),
            "pci_revision": read(dev.join("revision")),
            "subsystem": [read(dev.join("subsystem_vendor")), read(dev.join("subsystem_device"))],
            "driver": driver,
            "vbios_version": read(dev.join("vbios_version")),
            "integrated": kfd_properties(&dev).and_then(|p| integrated(&p)),
            "vram_total_bytes": num(dev.join("mem_info_vram_total")),
            "visible_vram_total_bytes": num(dev.join("mem_info_vis_vram_total")),
            "gtt_total_bytes": num(dev.join("mem_info_gtt_total")),
            "vram_used_bytes_at_probe": num(dev.join("mem_info_vram_used")),
            "busy_percent_at_probe": num(dev.join("gpu_busy_percent")),
            "dpm_force_performance_level": read(dev.join("power_dpm_force_performance_level")),
            "core_clock_levels": levels("pp_dpm_sclk"),
            "memory_clock_levels": levels("pp_dpm_mclk"),
            "pcie_link": [read(dev.join("current_link_speed")), read(dev.join("current_link_width"))],
        }));
    }
    out
}

/// Whether a GPU shares its package with the CPU, from its node in the ROCm kernel interface: a
/// chip with integrated graphics has no memory of its own there (`local_mem_size 0`, though the
/// firmware may set aside most of the RAM for it), a discrete card reports its VRAM.
pub fn integrated(kfd_properties: &str) -> Option<bool> {
    let size = kfd_properties.lines().find(|l| l.split_whitespace().next() == Some("local_mem_size"))?.split_whitespace().nth(1)?.parse::<i64>().ok()?;
    Some(size == 0)
}

/// The properties of a card's node in the ROCm kernel interface, matched by its render node.
fn kfd_properties(dev: &Path) -> Option<String> {
    let minor = dirs(&dev.join("drm").display().to_string()).iter().find_map(|p| p.file_name()?.to_str()?.strip_prefix("renderD")?.parse::<i64>().ok())?;
    dirs("/sys/class/kfd/kfd/topology/nodes").iter().filter_map(|n| read(n.join("properties"))).find(|p| p.lines().any(|l| l.split_whitespace().eq(["drm_render_minor", minor.to_string().as_str()])))
}

/// The AMD card whose counters a run reads: the one with the most memory of its own, so a
/// discrete card wins over the small graphics core of a desktop Ryzen beside it. Its device folder
/// and whether it shares the package with the CPU.
pub fn measured_card() -> Option<(String, std::path::PathBuf, Option<bool>)> {
    dirs("/sys/class/drm")
        .into_iter()
        .filter(|c| c.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("card")).is_some_and(|n| !n.is_empty() && n.chars().all(|ch| ch.is_ascii_digit())))
        .map(|c| (c.file_name().unwrap_or_default().to_string_lossy().to_string(), c.join("device")))
        .filter(|(_, dev)| read(dev.join("vendor")).as_deref() == Some("0x1002"))
        .max_by_key(|(_, dev)| num(dev.join("mem_info_vram_total")).unwrap_or(0))
        .map(|(name, dev)| {
            let integrated = kfd_properties(&dev).and_then(|p| integrated(&p));
            (name, dev, integrated)
        })
}

/// Compute nodes as the ROCm kernel interface describes them.
fn kfd_nodes() -> Vec<Value> {
    let mut out = Vec::new();
    for node in dirs("/sys/class/kfd/kfd/topology/nodes") {
        let props = read(node.join("properties")).unwrap_or_default();
        let get = |k: &str| props.lines().find(|l| l.split_whitespace().next() == Some(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<i64>().ok());
        if get("simd_count").unwrap_or(0) == 0 {
            continue; // CPU-only node
        }
        out.push(json!({
            "gfx_target_version": get("gfx_target_version"),
            "device_id": get("device_id").map(|d| format!("0x{d:04x}")),
            "simd_count": get("simd_count"),
            "max_waves_per_simd": get("max_waves_per_simd"),
            "array_count": get("array_count"),
            "local_mem_size_bytes": get("local_mem_size"),
            "max_engine_clk_ccompute_mhz": get("max_engine_clk_ccompute"),
            "fw_version": get("fw_version"),
            "sdma_fw_version": get("sdma_fw_version"),
        }));
    }
    out
}

fn amdgpu_parameters() -> Value {
    let mut m = Map::new();
    for p in dirs("/sys/module/amdgpu/parameters") {
        let key = p.file_name().unwrap_or_default().to_string_lossy().to_string();
        if matches!(key.as_str(), "gttsize" | "vramlimit" | "vm_size" | "ppfeaturemask" | "runpm" | "sched_policy" | "lockup_timeout" | "no_system_mem_limit" | "mes") {
            m.insert(key, json!(read(&p)));
        }
    }
    Value::Object(m)
}

fn npu() -> Value {
    let accel: Vec<String> = dirs("/sys/class/accel").iter().filter_map(|p| fs::read_link(p.join("device/driver")).ok()).filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).collect();
    json!({"accel_drivers": accel, "amdxdna_loaded": Path::new("/sys/module/amdxdna").is_dir(), "note": "Presence only. No workload here runs on the NPU."})
}

fn sensors() -> Value {
    let chips: Vec<Value> = dirs("/sys/class/hwmon")
        .iter()
        .map(|c| {
            let kinds: BTreeSet<String> = dirs(&c.display().to_string())
                .iter()
                .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
                .filter(|n| n.ends_with("_input"))
                .map(|n| n.trim_end_matches("_input").trim_end_matches(|ch: char| ch.is_ascii_digit()).to_string())
                .collect();
            json!({"name": read(c.join("name")), "kinds": kinds})
        })
        .collect();
    let rapl: Vec<Value> = dirs("/sys/class/powercap").iter().filter(|p| p.to_string_lossy().contains("-rapl:")).map(|z| json!({"name": read(z.join("name")), "readable_as_this_user": fs::File::open(z.join("energy_uj")).is_ok()})).collect();
    json!({"hwmon": chips, "rapl": rapl, "outlet_meter": null})
}

fn software() -> Value {
    let first = |t: Option<String>| t.and_then(|s| s.lines().next().map(String::from));
    let icd: Vec<String> = dirs("/usr/share/vulkan/icd.d").iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).collect();
    json!({
        "mesa_package": run("dpkg-query", &["-W", "-f=${Version}", "mesa-vulkan-drivers"]),
        "vulkan_icd_files": icd,
        "linux_firmware_package": run("dpkg-query", &["-W", "-f=${Version}", "linux-firmware"]),
        "curl": first(run("curl", &["--version"])),
        "rustc_used_to_build": option_env!("AMD_AI_BENCH_RUSTC"),
        "kfd_device_accessible": fs::OpenOptions::new().read(true).write(true).open("/dev/kfd").is_ok(),
        "render_nodes": dirs("/dev/dri").iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string())).filter(|n| n.starts_with("renderD")).collect::<Vec<_>>(),
    })
}

fn cmdline() -> Vec<String> {
    // Keep tuning switches, drop values that identify the installation.
    read("/proc/cmdline")
        .unwrap_or_default()
        .split_whitespace()
        .map(|w| match w.split_once('=') {
            Some((k, _)) if matches!(k, "root" | "resume" | "BOOT_IMAGE" | "cryptdevice") => format!("{k}=<redacted>"),
            _ => w.to_string(),
        })
        .collect()
}

fn os_release() -> Option<String> {
    read("/etc/os-release")?.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map(|v| v.trim_matches('"').to_string())
}

pub fn probe() -> Value {
    json!({
        "schema": "radeon-bench/probe/1",
        "tool_version": env!("CARGO_PKG_VERSION"),
        "system": {
            "os": os_release(),
            "kernel": read("/proc/sys/kernel/osrelease"),
            "cmdline": cmdline(),
            "vendor": read("/sys/class/dmi/id/sys_vendor"),
            "product": read("/sys/class/dmi/id/product_name"),
            "board": read("/sys/class/dmi/id/board_name"),
            "bios_version": read("/sys/class/dmi/id/bios_version"),
            "bios_date": read("/sys/class/dmi/id/bios_date"),
            "platform_profile": read("/sys/firmware/acpi/platform_profile"),
            "in_container": Path::new("/.dockerenv").exists() || Path::new("/run/.containerenv").exists(),
        },
        "cpu": cpu(),
        "memory": memory(),
        "gpus": gpus(),
        "kfd_nodes": kfd_nodes(),
        "amdgpu_parameters": amdgpu_parameters(),
        "npu": npu(),
        "sensors": sensors(),
        "software": software(),
        "loadavg_1m": read("/proc/loadavg").and_then(|l| l.split_whitespace().next().and_then(|v| v.parse::<f64>().ok())),
    })
}

/// Short human name of the benchmarked GPU, e.g. "Radeon 8050S (gfx1151, 96 GiB)".
pub fn gpu_label(probe: &Value) -> String {
    let cpu = probe["cpu"]["model"].as_str().unwrap_or("");
    let name = cpu.split("w/").nth(1).map(|s| s.trim().to_string());
    let gpu = &probe["gpus"][0];
    let vram = gpu["vram_total_bytes"].as_f64().map(|b| b / (1u64 << 30) as f64);
    let target = probe["kfd_nodes"][0]["gfx_target_version"].as_i64().map(|v| format!("gfx{}{}{:x}", v / 10000, v / 100 % 100, v % 100));
    let base = name.unwrap_or_else(|| format!("AMD GPU {}", gpu["pci_device"].as_str().unwrap_or("?")));
    match (target, vram) {
        (Some(t), Some(v)) => format!("{base} ({t}, {v:.0} GiB)"),
        (None, Some(v)) => format!("{base} ({v:.0} GiB)"),
        _ => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_decodes_the_gfx_target() {
        let p = json!({"cpu": {"model": "AMD RYZEN AI MAX 390 w/ Radeon 8050S"}, "gpus": [{"vram_total_bytes": 103079215104u64}], "kfd_nodes": [{"gfx_target_version": 110501}]});
        assert_eq!(gpu_label(&p), "Radeon 8050S (gfx1151, 96 GiB)");
        let bare = json!({"cpu": {"model": "AMD Ryzen 9 9950X"}, "gpus": [{"pci_device": "0x7550"}], "kfd_nodes": []});
        assert_eq!(gpu_label(&bare), "AMD GPU 0x7550");
    }

    #[test]
    fn a_gpu_with_no_memory_of_its_own_shares_the_package() {
        // The Radeon 8050S of a Ryzen AI Max 390 with 96 GiB set aside for it, then a discrete card.
        assert_eq!(integrated("cpu_cores_count 0\nsimd_count 64\nlocal_mem_size 0\ndrm_render_minor 128\n"), Some(true));
        assert_eq!(integrated("simd_count 192\nlocal_mem_size 25753026560\n"), Some(false));
        assert_eq!(integrated("simd_count 64\n"), None);
    }

    #[test]
    fn probe_never_panics_off_linux() {
        assert_eq!(probe()["schema"], "radeon-bench/probe/1");
    }
}
