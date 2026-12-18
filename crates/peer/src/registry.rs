//! Local, digest-pinned model registry. Paths never enter the peer wire schema.
use super::*;
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Sharing {
    Shared,
    LocalOnly,
    Restricted(HashSet<String>),
    Disabled,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelInfo {
    pub artifact: Artifact,
    pub id: String,
    pub bytes: u64,
    pub metadata: Metadata,
    pub runtime_context: u32,
    pub pool: Pool,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    pub revision: String,
    pub incarnation: u64,
    pub models: Vec<ModelInfo>,
}
#[derive(Default, Debug)]
pub struct Scan {
    pub hashed: usize,
    pub reused: usize,
    pub rejected: usize,
}
#[derive(PartialEq, Eq, Clone)]
struct Stamp {
    identity: (u64, u64),
    len: u64,
    modified: std::time::SystemTime,
    change: i128,
}
fn stamp(file: &File) -> Result<Stamp> {
    let m = file.metadata()?;
    ensure(m.is_file(), "regular file required")?;
    #[cfg(windows)]
    let (identity, change) = {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::*;
        let mut info = BY_HANDLE_FILE_INFORMATION::default();
        let mut basic = FILE_BASIC_INFO::default();
        // Both calls borrow the live file and write fixed-size local result structs.
        unsafe {
            if GetFileInformationByHandle(file.as_raw_handle(), &mut info) == 0
                || GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    FileBasicInfo,
                    (&mut basic as *mut FILE_BASIC_INFO).cast(),
                    std::mem::size_of_val(&basic) as u32,
                ) == 0
            {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        (
            (
                info.dwVolumeSerialNumber as u64,
                (info.nFileIndexHigh as u64) << 32 | info.nFileIndexLow as u64,
            ),
            basic.ChangeTime as i128,
        )
    };
    #[cfg(unix)]
    let (identity, change) = {
        use std::os::unix::fs::MetadataExt;
        (
            (m.dev(), m.ino()),
            i128::from(m.ctime()) * 1_000_000_000 + i128::from(m.ctime_nsec()),
        )
    };
    Ok(Stamp {
        identity,
        change,
        len: m.len(),
        modified: m.modified()?,
    })
}
fn link(m: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        m.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        m.is_symlink()
    }
}
fn open(root: &Path, path: &Path) -> Result<File> {
    ensure(
        !link(&fs::symlink_metadata(root)?) && root.canonicalize()? == root,
        "changed root",
    )?;
    let m = fs::symlink_metadata(path)?;
    ensure(
        m.is_file() && !link(&m) && path.canonicalize()? == path && path.starts_with(root),
        "external artifact",
    )?;
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(1);
    }
    Ok(options.open(path)?)
}
fn digest(fd: &mut File) -> Result<String> {
    let mut h = Sha256::new();
    let mut block = vec![0u8; 1024 * 1024];
    loop {
        let n = fd.read(&mut block)?;
        if n == 0 {
            break;
        }
        h.update(&block[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Entry {
    root: PathBuf,
    path: PathBuf,
    stamp: Stamp,
    metadata: Metadata,
    artifact: Artifact,
}
impl Entry {
    pub(super) fn load(&self, pool: Pool, begin: u8, end: u8) -> Result<(Session, u64)> {
        let mut file = open(&self.root, &self.path)?;
        ensure(
            stamp(&file)? == self.stamp && digest(&mut file)? == self.artifact.digest(),
            "artifact changed",
        )?;
        let result = self
            .artifact
            .spawn_stage(pool, begin, end, Some(&self.path))?;
        ensure(
            stamp(&file)? == self.stamp && self.current(),
            "artifact replaced during load",
        )?;
        Ok(result)
    }
    fn current(&self) -> bool {
        open(&self.root, &self.path)
            .and_then(|f| stamp(&f))
            .is_ok_and(|s| s == self.stamp)
    }
}
#[derive(Default, Clone)]
pub(super) struct Catalog {
    roots: Vec<PathBuf>,
    entries: Vec<Entry>,
}
impl Catalog {
    fn scan(roots: &[PathBuf], models: &[Artifact], previous: &Self) -> Result<(Self, Scan)> {
        ensure(!roots.is_empty(), "no model roots")?;
        let mut next = Self::default();
        let mut stats = Scan::default();
        let index: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/m0.json"))?;
        for root in roots {
            ensure(!link(&fs::symlink_metadata(root)?), "linked root")?;
            let root = root.canonicalize()?;
            next.roots.push(root.clone());
            let mut dirs = vec![root.clone()];
            while let Some(dir) = dirs.pop() {
                ensure(
                    dir.canonicalize()? == dir && dir.starts_with(&root),
                    "changed directory",
                )?;
                for item in fs::read_dir(dir)? {
                    let path = item?.path();
                    let m = fs::symlink_metadata(&path)?;
                    if link(&m) {
                        stats.rejected += 1;
                        continue;
                    }
                    if m.is_dir() {
                        dirs.push(path);
                        continue;
                    }
                    if !m.is_file()
                        || !path
                            .extension()
                            .is_some_and(|v| v.eq_ignore_ascii_case("gguf"))
                    {
                        continue;
                    }
                    let Some(&candidate) = models
                        .iter()
                        .find(|a| index["models"][a.name()]["bytes"] == m.len())
                    else {
                        stats.rejected += 1;
                        continue;
                    };
                    let mut fd = open(&root, &path)?;
                    let before = stamp(&fd)?;
                    let metadata =
                        if let Some(cached) = previous.entries.iter().find(|e| {
                            e.path == path && e.stamp == before && e.artifact == candidate
                        }) {
                            stats.reused += 1;
                            cached.metadata.clone()
                        } else {
                            stats.hashed += 1;
                            if digest(&mut fd)? != candidate.digest() {
                                stats.rejected += 1;
                                continue;
                            }
                            let metadata = gguf::read_header(&mut fd)?;
                            ensure(stamp(&fd)? == before, "changed during metadata read")?;
                            metadata
                        };
                    next.entries.push(Entry {
                        root: root.clone(),
                        path,
                        stamp: before,
                        metadata,
                        artifact: candidate,
                    });
                }
            }
        }
        next.entries.sort_by(|a, b| a.path.cmp(&b.path));
        Ok((next, stats))
    }
}
impl Node {
    pub(super) fn permits(&self, artifact: Artifact, caller: &str) -> bool {
        let local = caller == self.id;
        self.models.contains(&artifact)
            && (local || self.shared)
            && self
                .rules
                .lock()
                .unwrap()
                .iter()
                .filter(|(a, _)| *a == artifact)
                .all(|(_, rule)| match rule {
                    Sharing::Shared => true,
                    Sharing::LocalOnly => local,
                    Sharing::Disabled => false,
                    Sharing::Restricted(ids) => local || ids.contains(caller),
                })
    }
    pub(super) fn resolve(&self, a: Artifact, caller: &str) -> Result<Option<Entry>> {
        ensure(self.permits(a, caller), "sharing policy")?;
        let registry = self.catalog.lock().unwrap();
        match &*registry {
            None => Ok(None),
            Some(c) => Ok(Some(
                c.entries
                    .iter()
                    .find(|e| e.artifact == a && e.current())
                    .ok_or("model unavailable")?
                    .clone(),
            )),
        }
    }
    pub(super) fn load_model(
        &self,
        artifact: Artifact,
        caller: &str,
        pool: Pool,
        begin: u8,
        end: u8,
    ) -> Result<(Session, u64)> {
        let result = match self.resolve(artifact, caller)? {
            Some(entry) => entry.load(pool, begin, end)?,
            None => {
                if cfg!(feature = "bundle") {
                    return Err("bundled services require a registered artifact".into());
                }
                let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models")
                    .canonicalize()?;
                let path = root.join(format!("{}.gguf", artifact.name()));
                let mut file = open(&root, &path)?;
                let before = stamp(&file)?;
                ensure(
                    digest(&mut file)? == artifact.digest(),
                    "local artifact changed",
                )?;
                let result = artifact.spawn_stage(pool, begin, end, None)?;
                ensure(
                    stamp(&file)? == before && stamp(&open(&root, &path)?)? == before,
                    "artifact replaced during load",
                )?;
                result
            }
        };
        self.resolve(artifact, caller)?;
        Ok(result)
    }
    pub(super) fn inventory(&self, caller: &str) -> Result<Inventory> {
        self.contact(caller)?;
        let entries = self
            .catalog
            .lock()
            .unwrap()
            .as_ref()
            .ok_or("registry not configured")?
            .entries
            .clone();
        let mut models = Vec::new();
        for e in entries {
            if self.permits(e.artifact, caller)
                && e.current()
                && !models.iter().any(|m: &ModelInfo| m.artifact == e.artifact)
            {
                models.push(ModelInfo {
                    artifact: e.artifact,
                    id: format!("sha256:{}", e.artifact.digest()),
                    bytes: e.stamp.len,
                    metadata: e.metadata,
                    runtime_context: 2048,
                    pool: self.pool,
                });
            }
        }
        models.sort_by(|a, b| a.id.cmp(&b.id));
        let revision = hash(&serde_json::to_vec(&(&self.id, self.epoch, &models))?);
        Ok(Inventory {
            models,
            revision,
            incarnation: self.epoch,
        })
    }
}
impl Peer {
    pub fn rules(&self) -> Vec<(Artifact, Sharing)> {
        self.node.rules.lock().unwrap().clone()
    }
    pub fn visible_inventory(&self, id: &str) -> Result<Inventory> {
        if id == self.id() {
            self.node.inventory(id)
        } else {
            self.sync_inventory(id, None)
        }
    }
    pub fn set_rules(&self, rules: Vec<(Artifact, Sharing)>) -> Result<()> {
        for (a, r) in &rules {
            ensure(self.node.models.contains(a), "unknown model")?;
            if let Sharing::Restricted(ids) = r {
                for id in ids {
                    self.node.contact(id)?;
                }
            }
        }
        let mut active = self.node.rules.lock().unwrap();
        self.node.save_rules(&rules)?;
        *active = rules;
        drop(active);
        self.node.counting.lock().unwrap().take();
        self.evict_idle();
        self.node.qualified.lock().unwrap().clear();
        Ok(())
    }
    pub fn reconcile(&self, roots: &[PathBuf]) -> Result<Scan> {
        self.node.refresh(Some(roots))
    }
    /// Reconcile once, watch for changes, and periodically recover missed notifications.
    pub fn watch_models(&self, roots: &[PathBuf], interval: Duration) -> Result<ModelWatch> {
        ensure(
            interval >= Duration::from_millis(100),
            "invalid scan interval",
        )?;
        use notify::{RecursiveMode, Watcher};
        let (stop, wait) = mpsc::sync_channel(1);
        let signal = stop.clone();
        let mut watcher =
            notify::recommended_watcher(move |event: notify::Result<notify::Event>| {
                if !matches!(event,Ok(e) if e.kind.is_access()) {
                    let _ = signal.try_send(true);
                }
            })?;
        for root in roots {
            ensure(!link(&fs::symlink_metadata(root)?), "linked root")?;
            watcher.watch(root, RecursiveMode::Recursive)?;
        }
        self.reconcile(roots)?;
        let weak = Arc::downgrade(&self.node);
        let thread = thread::spawn(move || {
            let _watcher = watcher;
            loop {
                match wait.recv_timeout(interval) {
                    Ok(false) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Ok(true) => thread::sleep(Duration::from_millis(70)),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
                let Some(node) = weak.upgrade() else { break };
                if node.stop.load(Ordering::Acquire) {
                    break;
                }
                let _ = node.refresh(None);
            }
        });
        Ok(ModelWatch {
            stop,
            thread: Some(thread),
        })
    }
    pub fn inventory(&self, id: &str, known: Option<&str>) -> Result<Option<Inventory>> {
        let mut pipe = self.node.dial(id)?;
        pipe.send(Msg::InventoryRequest {
            known: known.map(String::from),
        })?;
        let Msg::InventoryResult(result) = pipe.recv()? else {
            return Err("inventory reply".into());
        };
        self.node.contact(id)?;
        if let Some(ref inv) = result {
            inv.valid(id)?;
        } else {
            ensure(known.is_some(), "missing snapshot")?;
        }
        Ok(result)
    }
}

pub struct ModelWatch {
    stop: mpsc::SyncSender<bool>,
    thread: Option<thread::JoinHandle<()>>,
}
impl Drop for ModelWatch {
    fn drop(&mut self) {
        let _ = self.stop.send(false);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
impl Node {
    fn refresh(&self, roots: Option<&[PathBuf]>) -> Result<Scan> {
        let _serial = self.scanning.lock().unwrap();
        let previous = self.catalog.lock().unwrap().clone().unwrap_or_default();
        let (catalog, stats) =
            Catalog::scan(roots.unwrap_or(&previous.roots), &self.models, &previous)?;
        *self.catalog.lock().unwrap() = Some(catalog);
        self.counting.lock().unwrap().take();
        self.sweep_idle(true);
        Ok(stats)
    }
}

impl Inventory {
    pub(super) fn valid(&self, id: &str) -> Result<()> {
        ensure(
            self.models.len() <= 2
                && self.models.windows(2).all(|p| p[0].id < p[1].id)
                && self.revision
                    == hash(&serde_json::to_vec(&(id, self.incarnation, &self.models))?)
                && self
                    .models
                    .iter()
                    .all(|m| m.id == format!("sha256:{}", m.artifact.digest())),
            "inventory identity",
        )
    }
}
impl Node {
    pub(super) fn delta(&self, id: &str, base: Option<String>) -> Result<Msg> {
        let current = self.inventory(id)?;
        let book = self.book.lock().unwrap();
        ensure(book.contains_key(id), "revoked")?;
        let mut sent = self.sent.lock().unwrap();
        let old = sent.insert(id.to_owned(), current.clone());
        let Some(prior) = old.filter(|v| Some(&v.revision) == base.as_ref()) else {
            return Ok(Msg::InventoryResult(Some(current)));
        };
        let removed = prior
            .models
            .iter()
            .filter(|m| !current.models.iter().any(|v| v.id == m.id))
            .map(|v| v.id.clone())
            .collect();
        let updated = current
            .models
            .into_iter()
            .filter(|m| !prior.models.contains(m))
            .collect();
        Ok(Msg::Delta {
            base: prior.revision,
            revision: current.revision,
            removed,
            updated,
        })
    }
}
impl Peer {
    pub fn sync_inventory(&self, id: &str, previous: Option<&Inventory>) -> Result<Inventory> {
        let mut p = self.node.dial(id)?;
        let prior = previous.filter(|v| v.valid(id).is_ok());
        p.send(Msg::SyncInventory(prior.map(|v| v.revision.clone())))?;
        let result = match p.recv()? {
            Msg::InventoryResult(Some(snapshot)) => snapshot,
            Msg::Delta {
                base,
                revision,
                removed,
                updated,
            } => {
                let old = prior
                    .filter(|v| v.revision == base)
                    .ok_or("inventory base mismatch")?;
                let mut models = old.models.clone();
                models
                    .retain(|m| !removed.contains(&m.id) && !updated.iter().any(|u| u.id == m.id));
                models.extend(updated);
                models.sort_by(|a, b| a.id.cmp(&b.id));
                Inventory {
                    incarnation: old.incarnation,
                    revision,
                    models,
                }
            }
            _ => return Err("invalid inventory message".into()),
        };
        self.node.contact(id)?;
        result.valid(id)?;
        Ok(result)
    }
}

const VOCAB_IDLE: Duration = Duration::from_secs(60);
pub(super) struct Vocabulary {
    entry: Entry,
    worker: concord_runtime::VocabularyWorker,
    used: Instant,
    checked: Instant,
}
impl Node {
    // Leave room for the largest admitted stage even if the next request
    // changes models. Physical free RAM already excludes a resident worker.
    fn spare_vocabulary_ram(&self) -> bool {
        let (ram, battery) = host::observe();
        let limits = self.limits_for(ram, battery, None);
        if limits.battery || limits.host.free.is_none() {
            return false;
        }
        self.models.iter().all(|&model| {
            let full = Span {
                peer: self.id.clone(),
                begin: 0,
                end: 24,
                pool: self.pool,
            };
            full.demand(model)
                .is_ok_and(|d| limits.host.available(0, 0) >= d.host + (192 << 20))
        })
    }
    pub(super) fn sweep_vocabulary(&self) {
        if let Ok(mut cache) = self.counting.try_lock()
            && let Some(v) = cache.as_mut()
        {
            if v.used.elapsed() >= VOCAB_IDLE {
                cache.take();
            } else if v.checked.elapsed() >= Duration::from_secs(2) {
                v.checked = Instant::now();
                if !self.spare_vocabulary_ram() || !v.entry.current() {
                    cache.take();
                }
            }
        }
    }
    pub(super) fn count_prompt(
        &self,
        caller: &str,
        artifact: Artifact,
        text: &str,
    ) -> Result<usize> {
        self.contact(caller)?;
        let entry = self
            .resolve(artifact, caller)?
            .ok_or("tokenizer requires registry")?;
        let mut cache =
            self.counting
                .try_lock()
                .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> {
                    match e {
                        std::sync::TryLockError::WouldBlock => QueueError::Busy.into(),
                        std::sync::TryLockError::Poisoned(_) => "tokenizer unavailable".into(),
                    }
                })?;
        let pinned = open(&entry.root, &entry.path)?;
        ensure(stamp(&pinned)? == entry.stamp, "changed tokenizer")?;
        let mut retain = None;
        let n = if let Some(n) = self.warm_count(caller, artifact, text)? {
            if caller == self.id {
                cache.take();
            }
            n
        } else {
            // Remote callers cannot allocate a retained vocabulary or reuse a local session.
            let local = caller == self.id;
            let prior = if local {
                cache
                    .take()
                    .filter(|v| v.entry == entry && v.used.elapsed() < VOCAB_IDLE)
            } else {
                None
            };
            let (n, worker) =
                match prior.and_then(|mut v| v.worker.count(text).ok().map(|n| (n, v.worker))) {
                    Some(pair) => pair,
                    None => {
                        let mut worker = concord_runtime::VocabularyWorker::new(&entry.path)?;
                        let n = worker.count(text)?;
                        (n, worker)
                    }
                };
            if local && self.spare_vocabulary_ram() {
                retain = Some(worker);
            }
            n
        };
        self.contact(caller)?;
        ensure(
            self.resolve(artifact, caller)?.as_ref() == Some(&entry)
                && stamp(&pinned)? == entry.stamp,
            "tokenizer withdrawn",
        )?;
        if let Some(worker) = retain {
            let now = Instant::now();
            *cache = Some(Vocabulary {
                entry,
                worker,
                used: now,
                checked: now,
            });
        }
        Ok(n)
    }
}

#[cfg(test)]
mod vocabulary_tests {
    use super::*;
    #[test]
    #[ignore = "requires pinned model and rebuilt CPU worker"]
    fn local_vocabulary_lifecycle() -> Result<()> {
        let q = Artifact::Qwen;
        let a = Peer::start(vec![q], true)?;
        let roots = [PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")];
        a.reconcile(&roots)?;
        let count = |s| a.node.count_prompt(a.id(), q, s);
        let ocean = "Write a paragraph about the ocean and its wildlife.";
        let mut fresh = vec![];
        let mut reused = vec![];
        for _ in 0..4 {
            a.node.counting.lock().unwrap().take();
            let start = Instant::now();
            assert_eq!(count(ocean)?, 39);
            fresh.push(start.elapsed().as_micros());
            for _ in 0..5 {
                let start = Instant::now();
                assert_eq!(count(ocean)?, 39);
                reused.push(start.elapsed().as_micros());
            }
            assert_ne!(count("Hello")?, 39);
        }
        println!("tokenizer_us fresh={fresh:?} reused={reused:?}");
        a.node
            .counting
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .worker
            .test_kill()?;
        assert_eq!(count(ocean)?, 39);
        a.node.counting.lock().unwrap().as_mut().unwrap().used -= VOCAB_IDLE;
        a.node.sweep_vocabulary();
        assert!(a.node.counting.lock().unwrap().is_none());
        count(ocean)?;
        a.reconcile(&roots)?;
        assert!(a.node.counting.lock().unwrap().is_none());
        let mut low = Limits::default();
        low.host.cap = 420 << 20;
        a.configure_limits(low)?;
        assert_eq!(count(ocean)?, 39);
        assert!(a.node.counting.lock().unwrap().is_none());
        a.configure_limits(Limits::default())?;
        count(ocean)?;
        a.set_rules(vec![(q, Sharing::Disabled)])?;
        assert!(count(ocean).is_err());
        assert!(a.node.counting.lock().unwrap().is_none());
        Ok(())
    }
}
