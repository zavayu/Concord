use super::*;
use concord_runtime::ParkedWorker;

pub(super) struct Warm {
    owner: String,
    artifact: Artifact,
    entry: registry::Entry,
    begin: u8,
    end: u8,
    worker: ParkedWorker,
    pub demand: Demand,
    pub bytes: u64,
    since: Instant,
    checked: Instant,
}
impl Peer {
    /// A zero timeout disables retention and evicts idle weights immediately.
    pub fn retain_for(&self, timeout: Duration) {
        *self.node.retention.lock().unwrap() = timeout;
        self.node.sweep_idle(true);
    }
    pub fn evict_idle(&self) {
        self.node.idle.lock().unwrap().take();
    }
}
impl Warm {
    pub(super) fn visible_range(&self, node: &Node, caller: &str) -> Option<(Artifact, u8, u8)> {
        (caller == self.owner && self.valid(node)).then_some((self.artifact, self.begin, self.end))
    }
    fn valid(&self, node: &Node) -> bool {
        self.since.elapsed() < *node.retention.lock().unwrap()
            && node.contact(&self.owner).is_ok()
            && node
                .resolve(self.artifact, &self.owner)
                .is_ok_and(|e| e.as_ref() == Some(&self.entry))
    }
}
impl Node {
    pub(super) fn warm_count(
        &self,
        caller: &str,
        model: Artifact,
        text: &str,
    ) -> Result<Option<usize>> {
        let mut slot = self.idle.lock().unwrap();
        if let Some(w) = slot.as_mut()
            && w.owner == caller
            && w.artifact == model
            && w.begin == 0
            && w.valid(self)
        {
            return match w.worker.chat_length(text) {
                Ok(n) => Ok(Some(n)),
                Err(e) => {
                    slot.take();
                    Err(e.into())
                }
            };
        }
        Ok(None)
    }
    pub(super) fn take_idle(&self, plan: &Plan, span: &Span) -> Option<Warm> {
        self.idle.lock().unwrap().take().filter(|w| {
            w.owner == plan.origin
                && w.artifact == plan.artifact
                && w.begin == span.begin
                && w.end == span.end
                && span.pool == self.pool
                && w.valid(self)
        })
    }
    pub(super) fn sweep_idle(&self, force: bool) {
        let mut idle = self.idle.lock().unwrap();
        if let Some(w) = idle.as_mut() {
            if w.since.elapsed() >= *self.retention.lock().unwrap() {
                idle.take();
            } else if force || w.checked.elapsed() >= Duration::from_secs(5) {
                w.checked = Instant::now();
                if !w.valid(self) || self.admit(&w.owner, w.demand, true).is_err() {
                    idle.take();
                }
            }
        }
    }
}
impl Guard<'_> {
    pub(super) fn load(&self, plan: &Plan, span: &Span) -> Result<(Session, u64, bool)> {
        let warm = self.0.lease.lock().unwrap().as_mut().unwrap().warm.take();
        if let Some(w) = warm {
            ensure(w.valid(self.0), "retained model withdrawn")?;
            return Ok((w.worker.resume(), w.bytes, true));
        }
        let (worker, bytes) =
            self.0
                .load_model(plan.artifact, &plan.origin, span.pool, span.begin, span.end)?;
        Ok((worker, bytes, false))
    }
    pub(super) fn finish(&self, plan: &Plan, span: &Span, w: Session, bytes: u64) -> Result<()> {
        self.check()?;
        let entry = self.0.resolve(plan.artifact, &plan.origin)?;
        let retain = !self.0.retention.lock().unwrap().is_zero();
        if let Some(entry) = entry
            && retain
        {
            let worker = w.park()?;
            self.check()?;
            let now = Instant::now();
            *self.0.idle.lock().unwrap() = Some(Warm {
                owner: plan.origin.clone(),
                artifact: plan.artifact,
                entry,
                begin: span.begin,
                end: span.end,
                worker,
                demand: span.demand(plan.artifact)?,
                bytes,
                since: now,
                checked: now,
            });
            Ok(())
        } else {
            w.shutdown().map_err(Into::into)
        }
    }
}
