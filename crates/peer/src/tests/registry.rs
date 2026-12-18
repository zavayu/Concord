use super::*;
use std::{fs, path::PathBuf};

// Hard-link creation/removal changes the shared source file change time.
static LINKS: Mutex<()> = Mutex::new(());
struct Scratch(PathBuf);
impl Scratch {
    fn new(id: &str) -> Result<Self> {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("registry-{id}"));
        fs::create_dir(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn empty_registry_and_policy_fail_closed() -> Result<()> {
    let (a, b) = peers()?;
    let dir = Scratch::new(b.id())?;
    fs::write(dir.0.join("bad.gguf"), b"GGUF")?;
    fs::write(dir.0.join("unfinished.gguf.part"), b"GGUF")?;
    let stats = b.reconcile(std::slice::from_ref(&dir.0))?;
    assert_eq!((stats.hashed, stats.rejected), (0, 1));
    let snap = a.inventory(b.id(), None)?.unwrap();
    assert!(snap.models.is_empty());
    assert!(a.inventory(b.id(), Some(&snap.revision))?.is_none());
    assert!(hold(&a, &b, &a.plan(Artifact::Qwen, vec![b.span(0, 24)], 1)).is_err());
    assert!(b.reconcile(&[]).is_err());
    assert_eq!(a.inventory(b.id(), None)?.unwrap(), snap);
    b.revoke(a.id())?;
    assert!(a.inventory(b.id(), None).is_err());
    Ok(())
}
#[test]
#[ignore = "requires pinned model and rebuilt CPU worker"]
fn discovered_alias_and_withdrawal() -> Result<()> {
    let _serial = LINKS.lock().unwrap();
    let (a, b) = peers()?;
    let c = Peer::start(vec![], false)?;
    pair(&b, &c)?;
    let dir = Scratch::new(b.id())?;
    let path = dir.0.join("renamed.gguf");
    let roots = std::slice::from_ref(&dir.0);
    let _watch = b.watch_models(roots, Duration::from_secs(30))?;
    fs::hard_link(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen.gguf"),
        &path,
    )?;
    let deadline = Instant::now() + Duration::from_secs(8);
    while b.node.resolve(Artifact::Qwen, a.id()).is_err() {
        assert!(Instant::now() < deadline, "model notification missed");
        thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(b.reconcile(roots)?.reused, 1);
    let q = Artifact::Qwen;
    b.set_rules(vec![(
        q,
        Sharing::Restricted(HashSet::from([a.id().into()])),
    )])?;
    assert!(
        b.set_rules(vec![(
            q,
            Sharing::Restricted(HashSet::from(["unknown".into()]))
        )])
        .is_err()
    );
    let visible = a.inventory(b.id(), None)?.unwrap();
    assert_eq!(visible.models.len(), 1);
    let base = a.sync_inventory(b.id(), None)?;
    assert_eq!(base, visible);
    assert_eq!(a.sync_inventory(b.id(), Some(&base))?, base);
    assert_eq!(base.models[0].metadata.layer_bytes.len(), 24);
    assert!(!serde_json::to_string(&visible)?.contains("renamed"));
    assert!(c.inventory(b.id(), None)?.unwrap().models.is_empty());
    assert!(hold(&c, &b, &c.plan(q, vec![b.span(0, 24)], 1)).is_err());
    let n = b.node.count_prompt(a.id(), q, "Hello")?;
    assert!(b.node.count_prompt(c.id(), q, "Hello").is_err());
    let report = a.generate(q, vec![b.span(0, 24)], "Hello", 1, |_, _| Ok(()))?;
    assert_eq!(report.generated, 1);
    assert_eq!(report.prompt_tokens, n);
    assert!(report.stages[0].prefill_us > 0);
    let mut slot = hold(&a, &b, &a.plan(q, vec![b.span(0, 24)], 1))?;
    b.set_rules(vec![(q, Sharing::LocalOnly), (q, Sharing::Shared)])?;
    slot.send(Msg::Load)?;
    assert!(slot.recv().is_err());
    idle(&b);
    assert!(
        a.inventory(b.id(), Some(&visible.revision))?
            .unwrap()
            .models
            .is_empty()
    );
    let empty = a.sync_inventory(b.id(), Some(&base))?;
    assert!(empty.models.is_empty());
    assert_eq!(b.inventory(b.id(), None)?.unwrap().models.len(), 1);
    b.set_rules(vec![(q, Sharing::Disabled)])?;
    assert!(b.inventory(b.id(), None)?.unwrap().models.is_empty());
    b.set_rules(vec![])?;
    assert_eq!(a.sync_inventory(b.id(), Some(&empty))?, base);
    assert_eq!(a.sync_inventory(b.id(), Some(&empty))?, base);
    fs::remove_file(&path)?;
    fs::write(&path, b"changed")?;
    assert!(a.inventory(b.id(), None)?.unwrap().models.is_empty());
    assert_eq!(b.reconcile(roots)?.rejected, 1);
    Ok(())
}

#[test]
#[ignore = "requires CPU worker and pinned model"]
fn reuse_resets_kv_and_evicts() -> Result<()> {
    let _serial = LINKS.lock().unwrap();
    let (a, b) = peers()?;
    let dir = Scratch::new(a.id())?;
    fs::hard_link(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen.gguf"),
        dir.0.join("model.gguf"),
    )?;
    b.reconcile(std::slice::from_ref(&dir.0))?;
    b.retain_for(Duration::from_secs(30));
    let run = || -> Result<_> {
        let mut ids = vec![];
        let r = a.generate(Artifact::Qwen, vec![b.span(0, 24)], "Hello", 3, |id, _| {
            ids.push(id);
            Ok(())
        })?;
        Ok((r.stages[0].reused, ids))
    };
    let (reused, ids) = run()?;
    assert!(!reused && !ids.is_empty());
    assert_eq!(b.pool_status().live, b.span(0, 24).demand(Artifact::Qwen)?);
    assert_eq!(
        a.resources(b.id())?.idle_range,
        Some((Artifact::Qwen, 0, 24))
    );
    let other = Peer::start(vec![], false)?;
    pair(&b, &other)?;
    assert_eq!(other.resources(b.id())?.idle_range, None);
    assert_eq!(run()?, (true, ids));
    let mut limits = Limits::default();
    limits.host.free = Some(0);
    b.configure_limits(limits)?;
    assert_eq!(b.pool_status().live, Demand::default());
    b.configure_limits(Limits::default())?;
    assert!(!run()?.0);
    b.retain_for(Duration::from_millis(100));
    let deadline = Instant::now() + Duration::from_secs(2);
    while b.pool_status().live != Demand::default() {
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}
