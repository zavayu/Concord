//! Concord peer execution, local policy, model inventory and admission.
use concord_runtime::{Model, Output, Session, WIDTH};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};
mod planner;
pub use planner::{Choice, Decision, Mode};
mod automatic;
mod inspection;
pub use automatic::{AutoRequest, AutomaticReport, PlanningError, PlanningTimes, Scheduler};
mod admission;
pub use admission::{Budget, Demand, Limits, Phase, PoolStatus};
mod queue;
pub use queue::{QueueError, QueueOptions, Sampling};
pub use state::{read_credentials, write_credentials};
mod capacity;
mod registry;
mod residency;
pub use registry::{Inventory, ModelInfo, ModelWatch, Scan, Sharing};
mod coordinator;
pub use capacity::verified_capacity_model;
mod qualification;
pub use qualification::{Case, Qualification};
mod discovery;
pub use discovery::{Candidate, Discovery};
mod executor;
mod gguf;
pub use gguf::{Metadata, inspect_gguf};
mod host;
mod state;
mod telemetry;
pub use telemetry::Resources;
mod tls;
mod wire;
use concord_runtime::Device;
pub use coordinator::{Profile, Report};
use wire::*;
#[derive(Clone, Copy, Default, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Pool {
    #[default]
    Cpu,
    Vulkan,
    Cuda,
}
impl Pool {
    fn cpu(&self) -> bool {
        *self == Self::Cpu
    }
}
fn abi(spans: &[Span]) -> &'static str {
    if spans.iter().all(|s| s.pool.cpu()) {
        ABI
    } else if spans.iter().any(|s| s.pool == Pool::Cuda) {
        "qwen2-b13382-chat-v1-cuda-vk-cpu-f32le-896-2048-512-greedy"
    } else {
        "qwen2-b13382-chat-v1-vk-cpu-f32le-896-2048-512-greedy"
    }
}
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const WAIT: Duration = Duration::from_secs(15);
const ABI: &str = "qwen2-b13382-chat-v1-cpu-f32le-896-2048-512-greedy";
fn ensure(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}
fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug, Hash)]
pub enum Artifact {
    Qwen,
    Tied,
}
impl Artifact {
    fn name(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Tied => "tied",
        }
    }
    fn model(self) -> Model {
        match self {
            Self::Qwen => Model::Qwen,
            Self::Tied => Model::Tied,
        }
    }
    pub fn digest(self) -> String {
        static INDEX: std::sync::LazyLock<serde_json::Value> = std::sync::LazyLock::new(|| {
            serde_json::from_str(include_str!("../../../fixtures/m0.json")).unwrap()
        });
        let index = &*INDEX;
        index["models"][self.name()]["sha256"]
            .as_str()
            .unwrap()
            .to_owned()
    }
    fn spawn_stage(
        self,
        pool: Pool,
        begin: u8,
        end: u8,
        selected: Option<&std::path::Path>,
    ) -> Result<(Session, u64)> {
        let mut worker = Session::worker_for(match pool {
            Pool::Cpu => Device::Cpu,
            Pool::Vulkan => Device::Vulkan,
            Pool::Cuda => Device::Cuda,
        })?;
        worker.timeout = WAIT;
        if let Some(path) = selected {
            worker.local_artifact(path)?;
        }
        worker.set_budget(admission::stage_budget(self, begin, end)?)?;
        let bytes = worker.load(self.model(), begin.into(), end.into())?;
        Ok((worker, bytes))
    }
}
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub peer: String,
    #[serde(default, skip_serializing_if = "Pool::cpu")]
    pub pool: Pool,
    pub begin: u8,
    pub end: u8,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    sampling: Sampling,
    origin: String,
    request: u64,
    attempt: u32,
    abi: String,
    artifact: Artifact,
    digest: String,
    stages: Vec<Span>,
    limit: usize,
}
impl Plan {
    fn binding(&self) -> String {
        hash(&serde_json::to_vec(self).unwrap())
    }
    #[cfg(test)]
    fn validate(&self) -> Result<()> {
        self.validate_on(None)
    }
    fn validate_on(&self, node: Option<&Node>) -> Result<()> {
        self.sampling.validate()?;
        ensure(
            self.abi == abi(&self.stages)
                && self.attempt == 1
                && self.request > 0
                && self.digest == self.artifact.digest()
                && (1..=512).contains(&self.limit),
            "incompatible plan",
        )?;
        let mut next = 0;
        let mut seen = HashSet::new();
        for s in &self.stages {
            ensure(
                s.peer.len() == 64
                    && seen.insert(&s.peer)
                    && s.begin == next
                    && s.end > s.begin
                    && s.end <= 24,
                "coverage",
            )?;
            next = s.end;
        }
        ensure(next == 24, "missing layers")?;
        if self.stages.iter().any(|s| s.pool == Pool::Cuda) {
            ensure(
                self.stages.len() <= 2,
                "CUDA chains beyond two stages are unqualified",
            )?;
            if self.stages.iter().any(|s| s.pool == Pool::Vulkan) {
                return node.ok_or("unqualified pair")?.require_qualification(self);
            }
            if let [left, right] = self.stages.as_slice() {
                let rejected: serde_json::Value =
                    serde_json::from_str(include_str!("../../../fixtures/m4-cuda-rejected.json"))?;
                let order = format!(
                    "{}{}",
                    if left.pool.cpu() { "c" } else { "g" },
                    if right.pool.cpu() { "c" } else { "g" }
                );
                let cuts = rejected["orders"][self.artifact.name()][&order]
                    .as_array()
                    .ok_or("missing CUDA qualification record")?;
                ensure(
                    !cuts.iter().any(|cut| *cut == left.end),
                    "CPU/CUDA split failed numerical validation",
                )?;
            }
        }
        // Both the origin and each executor enforce known desktop failures.
        if let [left, right] = self.stages.as_slice()
            && left.pool == Pool::Vulkan
            && right.pool == Pool::Cpu
        {
            let rejected: serde_json::Value =
                serde_json::from_str(include_str!("../../../fixtures/m4-rejected.json"))?;
            let cuts = &rejected["vulkan_to_cpu"][self.artifact.name()];
            ensure(
                !cuts
                    .as_array()
                    .ok_or("missing placement record")?
                    .iter()
                    .any(|cut| *cut == left.end),
                "Vulkan to CPU split failed numerical validation",
            )?;
        }
        Ok(())
    }
}
#[derive(Default, Serialize, Deserialize, Debug)]
pub struct Stats {
    #[serde(default)]
    pub load_us: u64,
    #[serde(default)]
    pub prefill_us: u64,
    #[serde(default)]
    pub decode_us: u64,
    #[serde(default, skip_serializing_if = "Pool::cpu")]
    pub pool: Pool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_device: Option<u64>,
    pub begin: u8,
    pub end: u8,
    pub calls: usize,
    pub positions: usize,
    pub activation_in: usize,
    pub activation_out: usize,
    pub data_headers: usize,
    pub estimated_cpu: u64,
    #[serde(default)]
    pub reused: bool,
}
#[derive(Clone)]
pub struct Contact {
    cert: rustls::pki_types::CertificateDer<'static>,
    addr: SocketAddr,
}
pub fn private_endpoint(addr: SocketAddr) -> bool {
    match addr.ip() {
        std::net::IpAddr::V4(ip) => {
            ip.is_loopback()
                || ip.is_private()
                || (ip.octets()[0] == 100 && (64..=127).contains(&ip.octets()[1]))
        }
        std::net::IpAddr::V6(ip) => ip.is_loopback() || ip.is_unique_local(),
    }
}
impl Contact {
    /// Public certificate and private endpoint only. Enrollment is a separate action.
    pub fn export(&self) -> (SocketAddr, Vec<u8>) {
        (self.addr, self.cert.to_vec())
    }
    pub fn import((addr, der): (SocketAddr, Vec<u8>)) -> Result<Self> {
        ensure(
            private_endpoint(addr) && addr.port() != 0 && (1..=8192).contains(&der.len()),
            "invalid contact",
        )?;
        Ok(Self {
            addr,
            cert: der.into(),
        })
    }
    pub fn fingerprint(&self) -> String {
        hash(&self.cert)
    }
}
/// One result per enrolled peer for the two-origin M4 benchmark.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    pub cuts: [u8; 2],
    pub outputs: [[u8; 32]; 2],
    pub elapsed_us: [u64; 2],
}
struct Node {
    trials: Mutex<HashMap<String, Trial>>,
    qualified: Mutex<HashSet<String>>,
    pool: Pool,
    tls: tls::Identity,
    store: Mutex<Option<state::Store>>,
    epoch: u64,
    id: String,
    book: Mutex<HashMap<String, Contact>>,
    models: Vec<Artifact>,
    shared: bool,
    rules: Mutex<Vec<(Artifact, Sharing)>>,
    sent: Mutex<HashMap<String, Inventory>>,
    catalog: Mutex<Option<registry::Catalog>>,
    scanning: Mutex<()>,
    channels: inspection::Channels,
    counting: Mutex<Option<registry::Vocabulary>>,
    cpu_sample: Mutex<Option<(u64, u64)>>,
    probe: Mutex<Option<concord_runtime::DeviceProbe>>,
    limits: Mutex<Limits>,
    lease: Mutex<Option<admission::Lease>>,
    idle: Mutex<Option<residency::Warm>>,
    retention: Mutex<Duration>,
    generation: AtomicU64,
    queue: Mutex<Vec<queue::Waiter>>,
    busy: AtomicBool,
    stop: AtomicBool,
    serial: AtomicU64,
    last: Mutex<HashMap<String, u64>>,
    pending: Mutex<Option<Pending>>,
    #[cfg(test)]
    kill: AtomicBool,
}
struct Pending {
    capacity: bool,
    binding: String,
    from: String,
    tx: mpsc::SyncSender<Pipe>,
}
struct Guard<'a>(&'a Node);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.pending.lock().unwrap().take();
        self.0.lease.lock().unwrap().take();
        self.0.busy.store(false, Ordering::Release);
    }
}
impl Node {
    fn reserve(&self) -> Result<Guard<'_>> {
        let guard = self.claim()?;
        self.idle.lock().unwrap().take();
        Ok(guard)
    }
    fn claim(&self) -> Result<Guard<'_>> {
        if self.busy.swap(true, Ordering::Acquire) {
            return Err(QueueError::Busy.into());
        }
        Ok(Guard(self))
    }
    fn contact(&self, id: &str) -> Result<Contact> {
        self.book
            .lock()
            .unwrap()
            .get(id)
            .cloned()
            .ok_or_else(|| "not enrolled".into())
    }
}
pub struct Peer {
    node: Arc<Node>,
    addr: SocketAddr,
    listener: Option<thread::JoinHandle<()>>,
    watchdog: Option<thread::JoinHandle<()>>,
}
impl Peer {
    pub fn start(models: Vec<Artifact>, shared: bool) -> Result<Self> {
        Self::start_on(Pool::Cpu, models, shared)
    }
    pub fn start_on(pool: Pool, models: Vec<Artifact>, shared: bool) -> Result<Self> {
        Self::bind_on(pool, models, shared, "127.0.0.1:0".parse()?)
    }
    /// Bind only an explicitly selected private interface. No discovery or firewall changes.
    pub fn bind_on(
        pool: Pool,
        models: Vec<Artifact>,
        shared: bool,
        addr: SocketAddr,
    ) -> Result<Self> {
        Self::bind_with_setup(pool, models, shared, addr, |_, _| Ok(()))
    }
    /// Allow a one-time public contact exchange before the TLS accept loop.
    pub fn bind_with_setup(
        pool: Pool,
        models: Vec<Artifact>,
        shared: bool,
        addr: SocketAddr,
        setup: impl FnOnce(&TcpListener, Contact) -> Result<()>,
    ) -> Result<Self> {
        Self::bind_state(
            pool,
            models,
            shared,
            addr,
            state::Startup::ephemeral()?,
            setup,
        )
    }
    fn bind_state(
        pool: Pool,
        models: Vec<Artifact>,
        shared: bool,
        addr: SocketAddr,
        startup: state::Startup,
        setup: impl FnOnce(&TcpListener, Contact) -> Result<()>,
    ) -> Result<Self> {
        ensure(
            private_endpoint(addr),
            "explicit private bind address required",
        )?;
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        let tls = startup.identity;
        let base = startup.epoch << 32;
        let id = hash(&tls.cert);
        setup(
            &listener,
            Contact {
                addr,
                cert: tls.cert.clone(),
            },
        )?;
        let node = Arc::new(Node {
            trials: Mutex::default(),
            qualified: Mutex::default(),
            pool,
            tls,
            id,
            models,
            shared,
            book: Mutex::new(startup.contacts),
            epoch: startup.epoch,
            store: Mutex::new(startup.store),
            rules: Mutex::new(startup.rules),
            sent: Mutex::default(),
            catalog: Mutex::new((startup.epoch != 0).then(registry::Catalog::default)),
            scanning: Mutex::default(),
            channels: Default::default(),
            counting: Mutex::default(),
            cpu_sample: Mutex::default(),
            probe: Mutex::default(),
            limits: Mutex::default(),
            lease: Mutex::default(),
            idle: Mutex::default(),
            retention: Mutex::default(),
            generation: (base + 1).into(),
            queue: Mutex::default(),
            busy: false.into(),
            stop: false.into(),
            serial: (base + 1).into(),
            last: Mutex::default(),
            pending: Mutex::default(),
            #[cfg(test)]
            kill: false.into(),
        });
        let me = Self {
            node: node.clone(),
            addr,
            watchdog: Some(admission::watchdog(node.clone())),
            listener: Some(thread::spawn(move || {
                let mut tasks: Vec<thread::JoinHandle<()>> = Vec::new();
                for socket in listener.incoming().flatten() {
                    if node.stop.load(Ordering::Acquire) {
                        break;
                    }
                    tasks.retain(|t| !t.is_finished());
                    if tasks.len() >= 16 {
                        continue;
                    }
                    let n = node.clone();
                    tasks.push(thread::spawn(move || {
                        if let Ok(p) = n.accept(socket) {
                            let _ = n.handle(p);
                        }
                    }));
                }
                for t in tasks {
                    let _ = t.join();
                }
            })),
        };
        me.enroll(me.contact(), me.id())?;
        Ok(me)
    }
    pub fn ids(&self) -> Vec<String> {
        self.node.book.lock().unwrap().keys().cloned().collect()
    }
    pub fn conversation(messages: &[(String, String)]) -> Result<String> {
        Ok(Session::conversation(messages)?)
    }
    pub fn incarnation(&self) -> u64 {
        self.node.epoch
    }
    pub fn id(&self) -> &str {
        &self.node.id
    }
    pub fn contact(&self) -> Contact {
        Contact {
            cert: self.node.tls.cert.clone(),
            addr: self.addr,
        }
    }
    pub fn enroll(&self, peer: Contact, confirmed: &str) -> Result<()> {
        ensure(
            private_endpoint(peer.addr) && peer.fingerprint() == confirmed,
            "fingerprint mismatch",
        )?;
        let mut book = self.node.book.lock().unwrap();
        if confirmed != self.id() {
            self.node.save_contact(confirmed, Some(&peer))?;
        }
        self.node.channels.invalidate(confirmed);
        book.insert(confirmed.into(), peer);
        Ok(())
    }
    pub fn revoke(&self, id: &str) -> Result<()> {
        ensure(id != self.id(), "cannot revoke self")?;
        let mut book = self.node.book.lock().unwrap();
        book.remove(id);
        self.node.channels.invalidate(id);
        self.node.sent.lock().unwrap().remove(id);
        let result = self.node.save_contact(id, None);
        drop(book);
        self.evict_idle();
        self.node.qualified.lock().unwrap().clear();
        self.node.trials.lock().unwrap().remove(id);
        result
    }
    pub fn send_trial(&self, id: &str, trial: Trial) -> Result<()> {
        let mut p = self.node.dial(id)?;
        p.send(Msg::Trial(trial))?;
        p.expect_ok()
    }
    pub fn trial(&self, id: &str) -> Option<Trial> {
        self.node.trials.lock().unwrap().get(id).cloned()
    }
    /// Consume a completed test phase before the next paired trial.
    pub fn take_trial(&self, id: &str) -> Option<Trial> {
        self.node.trials.lock().unwrap().remove(id)
    }
    pub fn span(&self, begin: u8, end: u8) -> Span {
        Span {
            pool: self.node.pool,
            peer: self.id().to_owned(),
            begin,
            end,
        }
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        self.node.stop.store(true, Ordering::Release);
        self.node.channels.shutdown();
        if let Some(w) = self.watchdog.take() {
            w.thread().unpark();
            let _ = w.join();
        }
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.listener.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests;
