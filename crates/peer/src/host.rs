//! Host observations are refreshed at both prepare and commit. Unknown readings
//! leave the local configured cap in force.
use super::*;

#[cfg(windows)]
fn observe() -> (Option<Budget>, bool) {
    use windows_sys::Win32::System::{Power::*, SystemInformation::*};
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    let mut power = SYSTEM_POWER_STATUS::default();
    // Windows writes to the two initialized, stack-owned result structs.
    unsafe {
        let ram = (GlobalMemoryStatusEx(&mut status) != 0)
            .then(|| Budget::automatic(status.ullTotalPhys, status.ullAvailPhys, false));
        let battery = GetSystemPowerStatus(&mut power) != 0 && power.ACLineStatus == 0;
        (ram, battery)
    }
}
#[cfg(target_os = "linux")]
fn observe() -> (Option<Budget>, bool) {
    use std::fs;
    let ram = fs::read_to_string("/proc/meminfo").ok().and_then(|text| {
        let get = |key: &str| {
            text.lines()
                .find_map(|line| line.strip_prefix(key))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        };
        Some(Budget::automatic(
            get("MemTotal:")?,
            get("MemAvailable:")?,
            false,
        ))
    });
    let battery = fs::read_dir("/sys/class/power_supply")
        .into_iter()
        .flatten()
        .flatten()
        .any(|s| {
            fs::read_to_string(s.path().join("status")).is_ok_and(|v| v.trim() == "Discharging")
        });
    (ram, battery)
}

impl Peer {
    pub fn effective_limits(&self) -> Limits {
        self.node.effective_limits()
    }
}
impl Node {
    pub(super) fn effective_limits(&self) -> Limits {
        let mut limits = *self.limits.lock().unwrap();
        let (ram, battery) = observe();
        if let Some(ram) = ram {
            let automatic = ram.available(0, 0);
            limits.host.cap = limits.host.cap.min(automatic);
        }
        limits.battery |= battery;
        limits
    }
}
