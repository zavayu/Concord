use super::*;

#[derive(Debug, PartialEq, Eq)]
pub enum QueueError {
    Busy,
    Full,
    Cancelled,
    Deadline,
}
impl std::fmt::Display for QueueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Busy => "executor busy",
            Self::Full => "coordinator queue full, retry later",
            Self::Cancelled => "request cancelled",
            Self::Deadline => "queue deadline exceeded while waiting for executors",
        })
    }
}
impl std::error::Error for QueueError {}
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u32,
}
impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.,
            top_p: 1.,
            seed: 42,
        }
    }
}
impl Sampling {
    pub fn validate(self) -> Result<()> {
        ensure(
            (self.temperature == 0. || (0.0001..=2.).contains(&self.temperature))
                && self.top_p > 0.
                && self.top_p <= 1.
                && self.seed != u32::MAX,
            "invalid sampling",
        )
    }
    pub(super) fn apply(self, w: &mut Session) -> Result<()> {
        if self.temperature > 0. {
            w.sample_with(self.temperature, self.top_p, self.seed)?;
        }
        Ok(())
    }
}
#[derive(Clone)]
pub struct QueueOptions {
    pub sampling: Sampling,
    pub mode: Option<Mode>,
    pub allowed_peers: Option<HashSet<String>>,
    pub context: usize,
    pub chosen: Arc<Mutex<Option<Mode>>>,
    pub finish: Arc<AtomicBool>,
    pub eos: Arc<AtomicBool>,
    pub deadline: Instant,
    pub cancelled: Arc<AtomicBool>,
}
impl QueueOptions {
    pub fn until(deadline: Instant) -> Self {
        Self {
            sampling: Sampling::default(),
            mode: None,
            allowed_peers: None,
            context: 2048,
            chosen: Default::default(),
            finish: Default::default(),
            eos: Default::default(),
            deadline,
            cancelled: Arc::new(false.into()),
        }
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    pub(super) fn stopped(&self, eos: bool) -> bool {
        self.eos.store(eos, Ordering::Release);
        self.finish.load(Ordering::Acquire)
    }
    pub fn check(&self) -> Result<()> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(QueueError::Cancelled.into());
        }
        if Instant::now() >= self.deadline {
            return Err(QueueError::Deadline.into());
        }
        Ok(())
    }
}
pub(super) struct Waiter {
    key: u64,
    peers: Vec<String>,
}
struct Ticket<'a>(&'a Node, u64);
impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap().retain(|x| x.key != self.1);
    }
}
impl Peer {
    /// FIFO among overlapping plans on this coordinator. Never retain partial holds on retry.
    pub fn generate_queued(
        &self,
        artifact: Artifact,
        stages: Vec<Span>,
        prompt: &str,
        limit: usize,
        options: &QueueOptions,
        mut emit: impl FnMut(i32, &[u8]) -> Result<()>,
    ) -> Result<Report> {
        options.check()?;
        self.plan(artifact, stages.clone(), limit)
            .validate_on(Some(&self.node))?;
        ensure(prompt.len() <= 60000 && !prompt.contains("<|"), "prompt")?;
        for span in &stages {
            self.node.contact(&span.peer)?;
        }
        let node = &self.node;
        let depth = node.limits.lock().unwrap().queue_depth;
        let key = node.serial.fetch_add(1, Ordering::Relaxed);
        {
            let mut q = node.queue.lock().unwrap();
            if q.len() >= depth {
                return Err(QueueError::Full.into());
            }
            q.push(Waiter {
                key,
                peers: stages.iter().map(|s| s.peer.clone()).collect(),
            });
        }
        let _ticket = Ticket(node, key);
        let mut retry = 0;
        loop {
            options.check()?;
            let eligible = !node
                .queue
                .lock()
                .unwrap()
                .iter()
                .take_while(|w| w.key != key)
                .any(|w| stages.iter().any(|s| w.peers.contains(&s.peer)));
            if eligible {
                let mut emitted = false;
                let result = self.attempt(
                    artifact,
                    stages.clone(),
                    prompt,
                    limit,
                    Some(options),
                    |token, piece| {
                        emitted = true;
                        emit(token, piece)
                    },
                );
                match result {
                    Err(e)
                        if !emitted
                            && e.downcast_ref::<QueueError>() == Some(&QueueError::Busy) => {}
                    other => return other,
                }
            }
            retry += 1;
            let jitter = key.wrapping_add(retry).wrapping_mul(7) % 13;
            let delay = Duration::from_millis(10 + jitter);
            thread::sleep(delay.min(options.deadline.saturating_duration_since(Instant::now())));
        }
    }
}
