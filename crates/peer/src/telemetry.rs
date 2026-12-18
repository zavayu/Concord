use super::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Resources {
    pub incarnation: u64,
    pub idle_range: Option<(Artifact, u8, u8)>,
    pub pool: Pool,
    pub logical_threads: usize,
    pub cpu_busy_percent: Option<f64>,
    pub ram_free: Option<u64>,
    pub ram_total: Option<u64>,
    pub device_free: Option<u64>,
    pub device_total: Option<u64>,
    pub battery: bool,
    pub sharing_paused: bool,
    pub host_cap: u64,
    pub device_cap: u64,
    pub host_available: u64,
    pub device_available: u64,
    pub busy: bool,
    pub queued: usize,
}
#[cfg(windows)]
fn cpu_sample() -> Option<(u64, u64)> {
    use windows_sys::Win32::{Foundation::FILETIME, System::Threading::GetSystemTimes};
    let mut idle = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    // Each pointer references a distinct writable FILETIME.
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ticks = |v: FILETIME| (u64::from(v.dwHighDateTime) << 32) | u64::from(v.dwLowDateTime);
    Some((ticks(kernel) + ticks(user), ticks(idle)))
}
#[cfg(target_os = "linux")]
fn cpu_sample() -> Option<(u64, u64)> {
    let raw = std::fs::read_to_string("/proc/stat").ok()?;
    let values = raw
        .lines()
        .next()?
        .split_whitespace()
        .skip(1)
        .take(8)
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .ok()?;
    Some((values.iter().sum(), values.get(3)? + values.get(4)?))
}
impl Node {
    pub(super) fn gpu_memory(&self) -> Option<[u64; 2]> {
        let device = match self.pool {
            Pool::Cpu => return None,
            Pool::Vulkan => Device::Vulkan,
            Pool::Cuda => Device::Cuda,
        };
        let mut slot = self.probe.lock().unwrap();
        for _ in 0..2 {
            if slot.is_none() {
                *slot = Some(concord_runtime::DeviceProbe::new(device).ok()?);
            }
            if let Ok(reading) = slot.as_mut()?.read() {
                return Some(reading);
            }
            slot.take();
        }
        None
    }
    pub(super) fn resources(&self, caller: &str) -> Resources {
        let mut last = self.cpu_sample.lock().unwrap();
        let cpu_busy_percent = cpu_sample().and_then(|now| {
            let prior = last.replace(now)?;
            let total = now.0.checked_sub(prior.0)?;
            let idle = now.1.checked_sub(prior.1)?;
            (total != 0 && idle <= total).then(|| 100.0 * (total - idle) as f64 / total as f64)
        });
        drop(last);
        let (ram, battery) = host::observe();
        let gpu = self.gpu_memory();
        let limits = self.limits_for(ram, battery, gpu);
        let busy = self.busy.load(Ordering::Acquire);
        // Prepare takes the exclusive slot and drops an incompatible idle
        // worker before admission. Its policy allowance is reusable. Never
        // add estimated bytes to observed physical free memory.
        let idle_range = self
            .idle
            .lock()
            .unwrap()
            .as_ref()
            .and_then(|w| w.visible_range(self, caller));
        Resources {
            idle_range,
            incarnation: self.epoch,
            pool: self.pool,
            logical_threads: thread::available_parallelism().map_or(1, usize::from),
            cpu_busy_percent,
            ram_free: ram.and_then(|b| b.free),
            ram_total: ram.map(|b| b.cap + b.headroom),
            device_free: gpu.map(|x| x[0]),
            device_total: gpu.map(|x| x[1]),
            battery: limits.battery,
            sharing_paused: limits.battery && !limits.share_on_battery,
            host_cap: limits.host.cap,
            device_cap: limits.device.cap,
            host_available: if busy { 0 } else { limits.host.available(0, 0) },
            device_available: if busy || self.pool.cpu() {
                0
            } else {
                limits.device.available(0, 0)
            },
            busy,
            queued: self.queue.lock().unwrap().len(),
        }
    }
}
impl Peer {
    pub fn resources(&self, id: &str) -> Result<Resources> {
        if id == self.id() {
            return Ok(self.node.resources(id));
        }
        let mut p = self.node.dial(id)?;
        p.send(Msg::Resources)?;
        let Msg::ResourceReport(r) = p.recv()? else {
            return Err("invalid resource reply".into());
        };
        self.node.contact(id)?;
        Ok(r)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_and_cpu() -> Result<()> {
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![Artifact::Qwen], true)?;
        a.enroll(b.contact(), b.id())?;
        assert!(a.resources(b.id()).is_err());
        b.enroll(a.contact(), a.id())?;
        let r = a.resources(b.id())?;
        assert!(r.ram_total.is_some_and(|v| v > 0) && r.ram_free <= r.ram_total);
        assert!(r.device_total.is_none());
        thread::sleep(Duration::from_millis(80));
        let _slot = b.node.reserve()?;
        let r = a.resources(b.id())?;
        assert!(r.busy && r.host_available == 0);
        assert!(
            r.cpu_busy_percent
                .is_some_and(|v| (0.0..=100.0).contains(&v))
        );
        Ok(())
    }
    #[test]
    #[ignore = "requires rebuilt Vulkan worker and GPU"]
    fn vulkan_memory() -> Result<()> {
        let p = Peer::start_on(Pool::Vulkan, vec![], false)?;
        let first = p.resources(p.id())?;
        p.node.probe.lock().unwrap().as_mut().unwrap().test_kill()?;
        let r = p.resources(p.id())?;
        assert_eq!(first.device_total, r.device_total);
        assert!(
            r.device_total.is_some_and(|v| v > 0)
                && r.device_free.is_some_and(|v| v > 0)
                && r.device_free <= r.device_total
        );
        Ok(())
    }
}
