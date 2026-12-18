//! Keep only authenticated transports, never inspection results.
use super::*;
type Reply = Option<(Inventory, Resources)>;
const IDLE: Duration = Duration::from_secs(8);
const MAX_IDLE: usize = 4;

#[derive(Default)]
pub(super) struct Channels {
    outgoing: Mutex<HashMap<String, (Instant, Pipe)>>,
    incoming: Mutex<HashMap<String, Arc<AtomicBool>>>,
}
impl Channels {
    pub fn sweep(&self) {
        self.outgoing
            .lock()
            .unwrap()
            .retain(|_, (at, _)| at.elapsed() < IDLE);
    }
    pub fn invalidate(&self, id: &str) {
        self.outgoing.lock().unwrap().remove(id);
        if let Some(stop) = self.incoming.lock().unwrap().get(id) {
            stop.store(true, Ordering::Release);
        }
    }
    pub fn shutdown(&self) {
        self.outgoing.lock().unwrap().clear();
        for stop in self.incoming.lock().unwrap().values() {
            stop.store(true, Ordering::Release);
        }
    }
}
fn query(pipe: &mut Pipe, artifact: Artifact) -> Result<Reply> {
    pipe.send(Msg::Inspect(artifact))?;
    let Msg::Inspection(reply) = pipe.recv()? else {
        return Err("invalid inspection".into());
    };
    Ok(reply.map(|pair| *pair))
}
impl Node {
    pub(super) fn remote_inspection(&self, id: &str, artifact: Artifact) -> Result<Reply> {
        let contact = self.contact(id)?;
        // Take exclusive ownership. Never hold the channel map over I/O.
        let cached = self.channels.outgoing.lock().unwrap().remove(id);
        let reused = cached
            .filter(|(at, _)| at.elapsed() < IDLE)
            .and_then(|(_, mut p)| query(&mut p, artifact).ok().map(|reply| (p, reply)));
        let (p, reply) = match reused {
            Some(pair) => pair,
            None => {
                // A stale socket can be retried once. Inspections are read-only.
                let mut p = self.dial(id)?;
                let reply = query(&mut p, artifact)?;
                (p, reply)
            }
        };
        let book = self.book.lock().unwrap();
        ensure(
            book.get(id).is_some_and(|c| c.addr == contact.addr),
            "inspection endpoint changed",
        )?;
        let mut cache = self.channels.outgoing.lock().unwrap();
        if cache.len() < MAX_IDLE {
            cache.entry(id.into()).or_insert((Instant::now(), p));
        }
        Ok(reply)
    }

    pub(super) fn serve_inspections(&self, mut p: Pipe, mut model: Artifact) -> Result<()> {
        let id = p.peer.clone();
        let keep = {
            let mut active = self.channels.incoming.lock().unwrap();
            ensure(!self.stop.load(Ordering::Acquire), "peer stopping")?;
            if active.len() < MAX_IDLE
                && !active.contains_key(&id)
                && let Some(flag) = &p.interrupt
            {
                active.insert(id.clone(), flag.clone());
                true
            } else {
                false
            }
        };
        let result = (|| loop {
            let result = self.inspect_artifact(&id, model)?;
            p.send(Msg::Inspection(result.map(Box::new)))?;
            if !keep {
                return Ok(());
            }
            let Msg::Inspect(next) = p.recv()? else {
                return Err("inspection channel only".into());
            };
            model = next;
        })();
        if keep {
            self.channels.incoming.lock().unwrap().remove(&id);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires verified model"]
    fn inspection_channel_lifecycle() -> Result<()> {
        let q = Artifact::Qwen;
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![q], true)?;
        a.enroll(b.contact(), b.id())?;
        b.enroll(a.contact(), a.id())?;
        b.reconcile(&[std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")])?;
        let read = || a.node.remote_inspection(b.id(), q);
        let mut fresh = vec![];
        let mut reused = vec![];
        for _ in 0..4 {
            a.node.channels.invalidate(b.id());
            let start = Instant::now();
            assert!(read()?.is_some());
            fresh.push(start.elapsed().as_micros());
            for _ in 0..5 {
                let start = Instant::now();
                assert!(read()?.is_some());
                reused.push(start.elapsed().as_micros());
            }
        }
        println!("connection_us fresh={fresh:?} reused={reused:?}");
        let guard = b.node.reserve()?;
        assert!(read()?.unwrap().1.busy);
        drop(guard);
        assert!(!read()?.unwrap().1.busy);
        b.set_rules(vec![(q, Sharing::LocalOnly)])?;
        assert!(read()?.is_none());
        b.set_rules(vec![])?;
        assert!(read()?.is_some());
        b.node.channels.invalidate(a.id());
        let deadline = Instant::now() + Duration::from_secs(2);
        while b
            .node
            .channels
            .incoming
            .lock()
            .unwrap()
            .contains_key(a.id())
        {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(read()?.is_some());
        a.node
            .channels
            .outgoing
            .lock()
            .unwrap()
            .get_mut(b.id())
            .unwrap()
            .0 -= IDLE;
        a.node.channels.sweep();
        assert!(a.node.channels.outgoing.lock().unwrap().is_empty());
        assert!(read()?.is_some());
        b.revoke(a.id())?;
        assert!(read().is_err());
        Ok(())
    }
}
