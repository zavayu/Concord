use super::*;

const MIB: u64 = 1 << 20;
pub(super) const HOLD: Duration = Duration::from_secs(10);
const TTL: Duration = Duration::from_secs(30);
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub cap: u64,
    pub free: Option<u64>,
    pub headroom: u64,
}
impl Budget {
    pub fn automatic(installed: u64, free: u64, device: bool) -> Self {
        let headroom = if device {
            (512 * MIB).max(installed.div_ceil(10))
        } else {
            (2048 * MIB).max((u128::from(installed) * 15).div_ceil(100) as u64)
        };
        Self {
            cap: installed.saturating_sub(headroom),
            free: Some(free.min(installed)),
            headroom,
        }
    }
    pub fn available(self, live: u64, pending: u64) -> u64 {
        let policy = self.cap.saturating_sub(live);
        let physical = self
            .free
            .map_or(policy, |f| f.saturating_sub(self.headroom));
        policy.min(physical).saturating_sub(pending)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub host: Budget,
    pub device: Budget,
    pub battery: bool,
    pub share_on_battery: bool,
    pub queue_depth: usize,
}
impl Default for Limits {
    fn default() -> Self {
        let cap = Budget {
            cap: 1024 * MIB,
            free: None,
            headroom: 0,
        };
        Self {
            host: cap,
            device: cap,
            battery: false,
            share_on_battery: false,
            queue_depth: 32,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Demand {
    pub host: u64,
    pub device: u64,
}
pub(super) fn stage_budget(model: Artifact, begin: u8, end: u8) -> Result<u64> {
    ensure(begin < end && end <= 24, "invalid range")?;
    struct Sizes {
        prefix: [u64; 25],
        whole: u64,
    }
    static TABLE: std::sync::LazyLock<[Sizes; 2]> = std::sync::LazyLock::new(|| {
        let index: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/m5-memory.json")).unwrap();
        [Artifact::Qwen, Artifact::Tied].map(|a| {
            let m = &index[a.name()];
            assert_eq!(m["sha256"], a.digest());
            let mut prefix = [0; 25];
            for i in 0..24 {
                prefix[i + 1] = prefix[i] + m["individual"][i].as_u64().unwrap();
            }
            Sizes {
                prefix,
                whole: m["whole"].as_u64().unwrap(),
            }
        })
    });
    let sizes = &TABLE[usize::from(model == Artifact::Tied)];
    // Whole tied weights are counted once, separate endpoint owners each need a copy.
    let weights = if begin == 0 && end == 24 {
        sizes.whole
    } else {
        sizes.prefix[end as usize] - sizes.prefix[begin as usize]
    };
    Ok(weights + (96 + u64::from(end - begin)) * MIB)
}
impl Span {
    pub fn demand(&self, model: Artifact) -> Result<Demand> {
        let stage = stage_budget(model, self.begin, self.end)?;
        let staging = 32 * MIB;
        Ok(if self.pool.cpu() {
            Demand {
                host: stage + staging,
                device: 0,
            }
        } else {
            Demand {
                host: staging + 96 * MIB,
                device: stage,
            }
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prepared,
    Committed,
    Running,
}
pub(super) struct Lease {
    pub(super) warm: Option<residency::Warm>,
    caller: String,
    binding: String,
    generation: u64,
    phase: Phase,
    expires: Instant,
    demand: Demand,
    local: bool,
    interrupt: Option<Arc<AtomicBool>>,
    participants: Vec<String>,
    artifact: Artifact,
}
#[derive(Debug, Clone, Copy)]
pub struct PoolStatus {
    pub phase: Option<Phase>,
    pub pending: Demand,
    pub live: Demand,
    pub exclusive: bool,
    pub queued: usize,
}
impl Peer {
    pub fn configure_limits(&self, limits: Limits) -> Result<()> {
        ensure(
            limits.host.cap > 0
                && (self.node.pool.cpu() || limits.device.cap > 0)
                && (1..=4096).contains(&limits.queue_depth),
            "invalid resource limits",
        )?;
        *self.node.limits.lock().unwrap() = limits;
        self.node.counting.lock().unwrap().take();
        self.node.sweep_idle(true);
        Ok(())
    }
    pub fn pool_status(&self) -> PoolStatus {
        let slot = self.node.lease.lock().unwrap();
        let mut status = PoolStatus {
            phase: None,
            pending: Demand::default(),
            live: Demand::default(),
            exclusive: self.node.busy.load(Ordering::Acquire),
            queued: self.node.queue.lock().unwrap().len(),
        };
        if let Some(l) = slot.as_ref() {
            status.phase = Some(l.phase);
            if l.phase == Phase::Running || l.warm.is_some() {
                status.live = l.demand
            } else {
                status.pending = l.demand
            }
        }
        if slot.is_none()
            && let Some(w) = self.node.idle.lock().unwrap().as_ref()
        {
            status.live = w.demand;
        }
        status
    }
}
impl Node {
    pub(super) fn admit(&self, caller: &str, demand: Demand, warm: bool) -> Result<()> {
        let limits = self.effective_limits();
        ensure(
            caller == self.id || !limits.battery || limits.share_on_battery,
            "sharing paused on battery",
        )?;
        ensure(
            [(limits.host, demand.host), (limits.device, demand.device)]
                .iter()
                .all(|(b, bytes)| {
                    *bytes == 0
                        || if warm {
                            *bytes <= b.cap && b.free.is_none_or(|f| f >= b.headroom)
                        } else {
                            *bytes <= b.available(0, 0)
                        }
                }),
            "insufficient memory budget",
        )
    }
    pub(super) fn prepare(&self, plan: &Plan, span: &Span, local: bool) -> Result<Guard<'_>> {
        let demand = span.demand(plan.artifact)?;
        let guard = self.claim()?;
        let warm = self.take_idle(plan, span);
        self.admit(&plan.origin, demand, warm.is_some())?;
        let generation = self.generation.fetch_add(1, Ordering::Relaxed);
        *self.lease.lock().unwrap() = Some(Lease {
            warm,
            caller: plan.origin.clone(),
            binding: plan.binding(),
            generation,
            phase: Phase::Prepared,
            expires: Instant::now() + HOLD,
            demand,
            local,
            interrupt: None,
            participants: plan
                .stages
                .iter()
                .map(|s| s.peer.clone())
                .filter(|id| self.contact(id).is_ok())
                .collect(),
            artifact: plan.artifact,
        });
        Ok(guard)
    }
    pub(super) fn renew(&self, caller: &str, binding: &str, generation: u64) -> Result<()> {
        self.contact(caller)?;
        let mut slot = self.lease.lock().unwrap();
        let l = slot.as_mut().ok_or("no lease")?;
        let now = Instant::now();
        ensure(
            !l.local
                && l.generation == generation
                && caller == l.caller
                && binding == l.binding
                && now < l.expires
                && l.phase != Phase::Prepared,
            "stale renewal",
        )?;
        l.expires = now + TTL;
        Ok(())
    }
}
impl Guard<'_> {
    pub(super) fn attach(&self, socket: Option<Arc<AtomicBool>>) {
        self.0.lease.lock().unwrap().as_mut().unwrap().interrupt = socket;
    }
    pub(super) fn generation(&self) -> u64 {
        self.0.lease.lock().unwrap().as_ref().unwrap().generation
    }
    pub(super) fn commit(&self, generation: u64) -> Result<()> {
        let mut slot = self.0.lease.lock().unwrap();
        let l = slot.as_mut().ok_or("no hold")?;
        ensure(
            l.generation == generation && Instant::now() < l.expires && l.phase == Phase::Prepared,
            "stale commit",
        )?;
        self.0.admit(&l.caller, l.demand, l.warm.is_some())?;
        l.phase = Phase::Committed;
        l.expires = Instant::now() + TTL;
        Ok(())
    }
    pub(super) fn running(&self, bytes: u64) -> Result<()> {
        let mut slot = self.0.lease.lock().unwrap();
        let l = slot.as_mut().ok_or("no lease")?;
        ensure(
            l.phase == Phase::Committed && Instant::now() < l.expires,
            "expired load",
        )?;
        let expected = if self.0.pool.cpu() {
            l.demand.host - 32 * MIB
        } else {
            l.demand.device
        };
        ensure(bytes == expected, "backend memory estimate mismatch")?;
        l.phase = Phase::Running;
        Ok(())
    }
    pub(super) fn check(&self) -> Result<()> {
        let slot = self.0.lease.lock().unwrap();
        let l = slot.as_ref().ok_or("no lease")?;
        ensure(l.local || Instant::now() < l.expires, "expired lease")
    }
}

pub(super) struct Renewals {
    stop: mpsc::Sender<()>,
}
impl Renewals {
    pub(super) fn start(node: &Arc<Node>, leases: Vec<(String, u64)>, binding: String) -> Self {
        let weak = Arc::downgrade(node);
        let (stop, wait) = mpsc::channel();
        thread::spawn(move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                wait.recv_timeout(Duration::from_secs(10))
            {
                let Some(node) = weak.upgrade() else { break };
                for (id, generation) in &leases {
                    if wait.try_recv() != Err(mpsc::TryRecvError::Empty) {
                        return;
                    }
                    let refresh = || -> Result<()> {
                        let mut p = node.dial(id)?;
                        p.binding = binding.clone();
                        p.send(Msg::Renew(*generation))?;
                        p.expect_ok()
                    };
                    if refresh().is_err() {
                        return;
                    }
                }
            }
        });
        Self { stop }
    }
}
impl Drop for Renewals {
    fn drop(&mut self) {
        let _ = self.stop.send(());
    }
}
#[cfg(test)]
impl Node {
    pub(super) fn expire_for_test(&self) {
        self.lease.lock().unwrap().as_mut().unwrap().expires = Instant::now();
    }
}

// Signal the reader to stop at the next bounded poll. The execution guard keeps the
// pool unavailable until pending links and the owned worker have been dropped.
pub(super) fn watchdog(node: Arc<Node>) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        loop {
            thread::park_timeout(Duration::from_millis(100));
            node.channels.sweep();
            node.sweep_vocabulary();
            node.sweep_idle(false);
            let stopping = node.stop.load(Ordering::Acquire);
            if let Some(l) = node.lease.lock().unwrap().as_mut()
                && !l.local
                && (stopping
                    || Instant::now() >= l.expires
                    || node.contact(&l.caller).is_err()
                    || !node.permits(l.artifact, &l.caller)
                    || l.participants.iter().any(|id| node.contact(id).is_err()))
            {
                l.expires = Instant::now();
                if let Some(s) = l.interrupt.take() {
                    s.store(true, Ordering::Release);
                }
            }
            if stopping {
                break;
            }
        }
    })
}
