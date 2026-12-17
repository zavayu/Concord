//! Explicit, ephemeral loopback peers for the M3 acceptance harness.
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
mod coordinator;
mod executor;
mod tls;
mod wire;
pub use coordinator::{Profile, Report};
use wire::*;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const WAIT: Duration = Duration::from_secs(15);
const ABI: &str = "qwen2-b13382-chat-v1-cpu-f32le-896-2048-512-greedy";
fn ensure(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg.into()) }
}
fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
#[derive(Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Debug)]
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
    fn digest(self) -> String {
        let index: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/m0.json")).unwrap();
        index["models"][self.name()]["sha256"]
            .as_str()
            .unwrap()
            .to_owned()
    }
    fn check_file(self) -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(format!("{}.gguf", self.name()));
        let mut fd = std::fs::File::open(path)?;
        let mut h = Sha256::new();
        std::io::copy(&mut fd, &mut h)?;
        ensure(
            format!("{:x}", h.finalize()) == self.digest(),
            "local artifact changed",
        )
    }
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub peer: String,
    pub begin: u8,
    pub end: u8,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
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
    fn validate(&self) -> Result<()> {
        ensure(
            self.abi == ABI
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
        ensure(next == 24, "missing layers")
    }
}
#[derive(Default, Serialize, Deserialize, Debug)]
pub struct Stats {
    pub begin: u8,
    pub end: u8,
    pub calls: usize,
    pub positions: usize,
    pub activation_in: usize,
    pub activation_out: usize,
    pub data_headers: usize,
    pub estimated_cpu: u64,
}
#[derive(Clone)]
pub struct Contact {
    cert: rustls::pki_types::CertificateDer<'static>,
    addr: SocketAddr,
}
impl Contact {
    pub fn fingerprint(&self) -> String {
        hash(&self.cert)
    }
}
struct Node {
    tls: tls::Identity,
    id: String,
    book: Mutex<HashMap<String, Contact>>,
    models: Vec<Artifact>,
    shared: bool,
    busy: AtomicBool,
    stop: AtomicBool,
    serial: AtomicU64,
    last: Mutex<HashMap<String, u64>>,
    pending: Mutex<Option<Pending>>,
    #[cfg(test)]
    kill: AtomicBool,
}
struct Pending {
    binding: String,
    from: String,
    tx: mpsc::SyncSender<Pipe>,
}
struct Guard<'a>(&'a Node);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.pending.lock().unwrap().take();
        self.0.busy.store(false, Ordering::Release);
    }
}
impl Node {
    fn reserve(&self) -> Result<Guard<'_>> {
        ensure(!self.busy.swap(true, Ordering::Acquire), "busy")?;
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
}
impl Peer {
    pub fn start(models: Vec<Artifact>, shared: bool) -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let addr = listener.local_addr()?;
        let tls = tls::Identity::new()?;
        let id = hash(&tls.cert);
        let node = Arc::new(Node {
            tls,
            id,
            models,
            shared,
            book: Mutex::default(),
            busy: false.into(),
            stop: false.into(),
            serial: 1.into(),
            last: Mutex::default(),
            pending: Mutex::default(),
            #[cfg(test)]
            kill: false.into(),
        });
        let me = Self {
            node: node.clone(),
            addr,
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
            peer.addr.ip().is_loopback() && peer.fingerprint() == confirmed,
            "fingerprint mismatch",
        )?;
        self.node
            .book
            .lock()
            .unwrap()
            .insert(confirmed.into(), peer);
        Ok(())
    }
    pub fn revoke(&self, id: &str) {
        self.node.book.lock().unwrap().remove(id);
    }
    pub fn span(&self, begin: u8, end: u8) -> Span {
        Span {
            peer: self.id().to_owned(),
            begin,
            end,
        }
    }
}
impl Drop for Peer {
    fn drop(&mut self) {
        self.node.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.addr);
        if let Some(t) = self.listener.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests;
