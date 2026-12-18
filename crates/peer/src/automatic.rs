use super::*;
use planner::{Link, Machine, Rates, Request, Sample, Snapshot};
use std::collections::VecDeque;

const FRESH: Duration = Duration::from_secs(30);
const MAX_PEERS: usize = 12;
const BUDGET: usize = 12_000;

#[derive(Debug)]
pub enum PlanningError {
    Infeasible(Box<Decision>),
    SearchLimit(Box<Decision>),
    Unavailable(Box<Decision>),
}
impl std::fmt::Display for PlanningError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Infeasible(_) => "no feasible placement for this model",
            Self::SearchLimit(_) => "placement search budget exhausted",
            Self::Unavailable(_) => "no usable placement among responding peers",
        })
    }
}
impl std::error::Error for PlanningError {}

/// Disjoint coordinator wall times, summed across retries. Inspection includes
/// parallel inventory and resource queries. Links include cache hits.
#[derive(Debug, Default, Serialize)]
pub struct PlanningTimes {
    pub inspection_us: u64,
    pub links_us: u64,
    pub ranking_us: u64,
    pub tokenizer_us: u64,
}

#[derive(Debug, Serialize)]
pub struct AutomaticReport {
    pub decision: Decision,
    pub actual: Report,
    pub predicted_tokens: usize,
    pub planning_us: u64,
    pub phases: PlanningTimes,
    pub completion_us: u64,
    pub prediction_error_us: i128,
    pub tokenizer: String,
    pub fallbacks: usize,
    pub previous_failure: Option<Mode>,
    pub session_observations: usize,
}
struct RemoteTiming {
    origin: String,
    generated: usize,
    elapsed_us: u64,
}
struct Observation {
    id: String,
    epoch: u64,
    battery: bool,
    pool: Pool,
    model: Artifact,
    begin: u8,
    end: u8,
    rows: usize,
    at: Instant,
    reused: bool,
    cpu_busy: Option<f64>,
    remote: Option<RemoteTiming>,
    sample: Sample,
}
struct Activity {
    key: u64,
    model: Artifact,
    at: Instant,
    tokens: usize,
}
/// Reuse one scheduler per coordinator. No prompts, token IDs or output are retained.
#[derive(Default)]
pub struct Scheduler {
    observations: Mutex<VecDeque<Observation>>,
    activity: Mutex<VecDeque<Activity>>,
    links: Mutex<HashMap<(String, String), (Instant, Link)>>,
}
fn bucket(rows: usize) -> usize {
    rows.max(16).next_power_of_two()
}
fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

impl Node {
    // Never probe an accelerator or disclose telemetry for an unavailable model.
    pub(super) fn inspect_artifact(
        &self,
        caller: &str,
        artifact: Artifact,
    ) -> Result<Option<(Inventory, Resources)>> {
        let inventory = self.inventory(caller)?;
        if !inventory.models.iter().any(|m| m.artifact == artifact) {
            return Ok(None);
        }
        ensure(self.shared || caller == self.id, "sharing disabled")?;
        let resources = self.resources(caller);
        self.contact(caller)?;
        // Policy can change while a device probe starts.
        ensure(
            inventory
                .models
                .iter()
                .all(|m| self.permits(m.artifact, caller)),
            "sharing changed",
        )?;
        Ok(Some((inventory, resources)))
    }
}
impl Scheduler {
    fn collect_samples(
        &self,
        id: &str,
        r: &Resources,
        req: Request<'_>,
    ) -> HashMap<(u8, u8), Sample> {
        let Request {
            artifact: model,
            rows,
            ..
        } = req;
        let mut recent = Vec::with_capacity(3);
        let mut counts = HashMap::new();
        let mut samples = HashMap::new();
        for v in self.observations.lock().unwrap().iter().rev() {
            if v.id != id
                || v.epoch != r.incarnation
                || v.battery != r.battery
                || v.pool != r.pool
                || v.model != model
                || v.reused != (r.idle_range == Some((model, v.begin, v.end)))
                || (r.pool.cpu()
                    && v.cpu_busy
                        .zip(r.cpu_busy_percent)
                        .is_some_and(|(old, new)| (old - new).abs() >= 25.))
                || bucket(v.rows) != bucket(rows)
                || v.at.elapsed() > Duration::from_secs(300)
            {
                continue;
            }
            let key = (v.begin, v.end);
            let n = counts.entry(key).or_insert(0u64);
            if *n >= 8 {
                continue;
            }
            if let Some(t) = &v.remote
                && recent.len() < 3
                && t.origin == req.origin
                && t.generated == req.limit
                && v.rows == rows
                && v.at.elapsed() < FRESH
            {
                recent.push(t.elapsed_us);
            }
            let mut s = v.sample;
            s.prefill = s.prefill * rows as u64 / v.rows as u64;
            let avg = samples.entry(key).or_insert(s);
            let combine = |a: u64, b: u64| {
                if b == 0 {
                    a
                } else if a == 0 {
                    b
                } else {
                    (a * *n + b) / (*n + 1)
                }
            };
            avg.deviation = combine(avg.deviation, avg.prefill.abs_diff(s.prefill));
            avg.prefill = combine(avg.prefill, s.prefill);
            avg.load = combine(avg.load, s.load);
            avg.decode_step = combine(avg.decode_step, s.decode_step);
            *n += 1;
        }
        // Two corroborating observations avoid reacting to one cold kernel or transient stall.
        if recent.len() >= 2
            && let Some(full) = samples.get_mut(&(0, 24))
        {
            recent.sort_unstable();
            full.remote_floor_us = recent[(recent.len() - 1) / 2];
        }
        samples
    }
    fn forecast(&self, key: Option<u64>, model: Artifact, limit: usize) -> (usize, usize) {
        let Some(key) = key else { return (limit, 0) };
        let mut values: Vec<_> = self
            .activity
            .lock()
            .unwrap()
            .iter()
            .rev()
            .filter(|v| {
                v.key == key && v.model == model && v.at.elapsed() < Duration::from_secs(600)
            })
            .take(5)
            .map(|v| v.tokens)
            .collect();
        values.sort();
        let n = values.len();
        (
            if n < 2 {
                limit
            } else {
                values[n / 2].clamp(1, limit)
            },
            n,
        )
    }
    fn remember(
        &self,
        report: &Report,
        choice: &Choice,
        snap: &[Resources],
        request: AutoRequest<'_>,
        origin: &str,
        callback_us: u128,
    ) {
        let model = request.artifact;
        let key = request.session;
        let mut history = self.observations.lock().unwrap();
        for ((span, s), r) in choice.stages.iter().zip(&report.stages).zip(snap) {
            if history.len() == 256 {
                history.pop_front();
            }
            history.push_back(Observation {
                id: span.peer.clone(),
                epoch: r.incarnation,
                battery: r.battery,
                model,
                pool: span.pool,
                begin: span.begin,
                end: span.end,
                rows: report.prompt_tokens,
                at: Instant::now(),
                reused: s.reused,
                cpu_busy: r.cpu_busy_percent,
                remote: (choice.mode == Mode::Remote && s.reused && choice.queue_us == 0).then(
                    || RemoteTiming {
                        origin: origin.to_owned(),
                        generated: report.generated,
                        elapsed_us: report
                            .elapsed_us
                            .saturating_sub(callback_us)
                            .min(u64::MAX as u128) as u64,
                    },
                ),
                sample: Sample {
                    remote_floor_us: 0,
                    load: if s.reused {
                        0
                    } else {
                        s.load_us.min(120_000_000)
                    },
                    prefill: s.prefill_us.min(120_000_000),
                    decode_step: s
                        .decode_us
                        .checked_div(report.generated.saturating_sub(1) as u64)
                        .unwrap_or(0)
                        .min(60_000_000),
                    deviation: 0,
                },
            });
        }
        if let Some(key) = key {
            let mut activity = self.activity.lock().unwrap();
            if activity.len() == 128 {
                activity.pop_front();
            }
            activity.push_back(Activity {
                key,
                model,
                at: Instant::now(),
                tokens: report.generated,
            });
        }
    }
    fn link(&self, peer: &Peer, from: &str, to: &str) -> Result<Link> {
        let key = (from.to_owned(), to.to_owned());
        if let Some((at, v)) = self.links.lock().unwrap().get(&key)
            && at.elapsed() < FRESH
        {
            return Ok(*v);
        }
        let profile = if from == peer.id() {
            peer.profile(to)?
        } else {
            let mut p = peer.node.dial(from)?;
            p.send(Msg::LinkProfile {
                target: to.to_owned(),
            })?;
            let Msg::LinkResult(v) = p.recv()? else {
                return Err("link unavailable".into());
            };
            v
        };
        let link = Link::from(profile);
        let mut links = self.links.lock().unwrap();
        links.retain(|_, (at, _)| at.elapsed() < FRESH);
        if links.len() >= 256 {
            links.clear()
        }
        links.insert(key, (Instant::now(), link));
        Ok(link)
    }
    fn inspect(peer: &Peer, id: &str, artifact: Artifact) -> Result<Option<Resources>> {
        let result = if id == peer.id() {
            peer.node.inspect_artifact(id, artifact)?
        } else {
            peer.node.remote_inspection(id, artifact)?
        };
        let Some((inv, r)) = result else {
            return Ok(None);
        };
        inv.valid(id)?;
        let m = inv
            .models
            .iter()
            .find(|m| m.artifact == artifact)
            .ok_or("missing requested artifact")?;
        ensure(
            m.runtime_context == 2048
                && m.metadata.layer_bytes.len() == 24
                && m.metadata.vocabulary == 151936,
            "unsupported execution metadata",
        )?;
        ensure(
            r.incarnation == inv.incarnation && m.pool == r.pool,
            "changed executor",
        )?;
        Ok(Some(r))
    }
    fn discover(
        &self,
        peer: &Peer,
        artifact: Artifact,
        opts: &QueueOptions,
        phases: &mut PlanningTimes,
        preflight: Option<&str>,
    ) -> Result<View> {
        let inspection = Instant::now();
        let mut ids: Vec<_> = peer.node.book.lock().unwrap().keys().cloned().collect();
        ids.retain(|id| {
            id == peer.id()
                || (opts.mode != Some(Mode::Local)
                    && opts
                        .allowed_peers
                        .as_ref()
                        .is_none_or(|set| set.contains(id)))
        });
        ids.sort_by_key(|id| (id != peer.id(), id.clone()));
        let mut view = View {
            mode: opts.mode,
            limited: ids.len() > MAX_PEERS,
            ..Default::default()
        };
        ids.truncate(MAX_PEERS);
        let readings = thread::scope(|scope| {
            let jobs: Vec<_> = ids
                .iter()
                .map(|id| scope.spawn(move || Self::inspect(peer, id, artifact)))
                .collect();
            jobs.into_iter()
                .map(|j| {
                    j.join()
                        .unwrap_or_else(|_| Err("profile task failed".into()))
                })
                .collect::<Vec<_>>()
        });
        phases.inspection_us += elapsed(inspection);
        opts.check()?;
        // Overlap a local vocabulary lookup with uncached link probes. A peer
        // never sees text from this optimization. Charge only unhidden wait.
        let overlap = preflight.filter(|_| {
            ids.len() > 1
                && ids[0] == peer.id()
                && readings[0]
                    .as_ref()
                    .is_ok_and(|r| r.as_ref().is_some_and(|r| r.host_available >= 128 << 20))
                && readings[1..].iter().any(|r| matches!(r, Ok(Some(_))))
                && self.links.lock().unwrap().is_empty()
        });
        thread::scope(|scope| -> Result<()> {
            let links = Instant::now();
            let pending = overlap
                .map(|text| scope.spawn(move || peer.node.count_prompt(peer.id(), artifact, text)));
            for (id, reading) in ids.into_iter().zip(readings) {
                opts.check()?;
                let r = match reading {
                    Ok(Some(r)) => r,
                    Ok(None) => {
                        view.reasons.push("model unavailable or hidden");
                        continue;
                    }
                    Err(_) => {
                        view.reasons.push("inventory or telemetry unavailable");
                        view.missing = true;
                        continue;
                    }
                };
                if r.sharing_paused && id != peer.id() {
                    view.reasons.push("battery policy");
                    continue;
                }
                let warm = r
                    .idle_range
                    .filter(|(a, _, _)| *a == artifact)
                    .map(|(_, b, e)| (b, e));
                if id != peer.id() && !view.measure(self, peer, peer.id(), &id) {
                    continue;
                }
                let m = Machine {
                    id: id.clone(),
                    pool: r.pool,
                    host: if r.busy { r.host_cap } else { r.host_available },
                    device: if r.busy {
                        r.device_cap
                    } else {
                        r.device_available
                    },
                    warm,
                    wait: if r.busy {
                        1_000_000 * (1 + r.queued.min(4096) as u64)
                    } else {
                        0
                    },
                    cpu_busy: r.cpu_busy_percent.unwrap_or(0.),
                    rates: Rates::prior(r.pool),
                    samples: HashMap::new(),
                };
                view.readings.insert(id, r);
                view.snapshot.machines.push(m);
            }
            let ids: Vec<_> = view
                .snapshot
                .machines
                .iter()
                .map(|m| m.id.clone())
                .collect();
            for left in &ids {
                for right in &ids {
                    if left != right && left != peer.id() {
                        opts.check()?;
                        view.measure(self, peer, left, right);
                    }
                }
            }
            phases.links_us += elapsed(links);
            if let Some(job) = pending {
                let wait = Instant::now();
                match job.join().map_err(|_| "count task failed")? {
                    Ok(n) => view.local_count = Some(n),
                    Err(e) if e.downcast_ref::<QueueError>() == Some(&QueueError::Busy) => {}
                    Err(e) => return Err(e),
                }
                phases.tokenizer_us += elapsed(wait);
            }
            Ok(())
        })?;
        Ok(view)
    }
    /// Choose and execute the user's exact artifact. Session keys are optional
    /// content-free hints scoped to the caller's scheduler.
    pub fn generate(
        &self,
        peer: &Peer,
        request: AutoRequest<'_>,
        options: &QueueOptions,
        mut emit: impl FnMut(i32, &[u8]) -> Result<()>,
    ) -> Result<AutomaticReport> {
        let AutoRequest {
            artifact,
            prompt,
            limit,
            session,
        } = request;
        let start = Instant::now();
        options.check()?;
        ensure(
            (1..=512).contains(&limit) && prompt.len() <= 60000 && !prompt.contains("<|"),
            "invalid automatic request",
        )?;
        options.sampling.validate()?;
        ensure(
            options.context <= 2048 && options.context > limit,
            "context exceeded",
        )?;
        let (predicted_tokens, session_observations) = self.forecast(session, artifact, limit);
        let mut count = None;
        let mut tokenizer = String::new();
        let mut failed: Option<Vec<Span>> = None;
        let mut planning_us = 0;
        let mut phases = PlanningTimes::default();
        let mut previous_failure = None;
        for attempt in 0..2 {
            let planning = Instant::now();
            let mut view = self.discover(
                peer,
                artifact,
                options,
                &mut phases,
                count.is_none().then_some(prompt),
            )?;
            if let Some(n) = view.local_count {
                ensure(
                    (1..=options.context - limit).contains(&n),
                    "context exceeded",
                )?;
                count = Some(n);
                tokenizer = peer.id().to_owned();
            }
            let mut req = Request {
                origin: peer.id(),
                artifact,
                rows: count.unwrap_or((prompt.len() / 4 + 24).min(options.context - limit)),
                limit: predicted_tokens,
            };
            if count.is_none() {
                tokenizer = if view
                    .readings
                    .get(peer.id())
                    .is_some_and(|r| r.host_available >= 128 << 20)
                {
                    peer.id().to_owned()
                } else {
                    let rank = Instant::now();
                    let initial = view.choose(peer, self, req, None)?;
                    phases.ranking_us += elapsed(rank);
                    initial.winner.unwrap().stages.remove(0).peer
                };
                let counting = Instant::now();
                let mut delay = Duration::from_millis(10);
                let n = loop {
                    options.check()?;
                    if tokenizer == peer.id() {
                        match peer.node.count_prompt(peer.id(), artifact, prompt) {
                            Ok(n) => break n,
                            Err(e) if e.downcast_ref::<QueueError>() == Some(&QueueError::Busy) => {
                            }
                            Err(e) => return Err(e),
                        }
                    } else {
                        let mut p = peer.node.dial(&tokenizer)?;
                        p.send(Msg::TokenCount {
                            artifact,
                            text: prompt.into(),
                        })?;
                        match p.recv()? {
                            Msg::Count(n) => break n,
                            Msg::Busy => (),
                            _ => return Err("tokenizer failed".into()),
                        }
                    }
                    thread::sleep(
                        delay.min(options.deadline.saturating_duration_since(Instant::now())),
                    );
                    delay = (delay * 2).min(Duration::from_millis(100));
                };
                ensure(
                    (1..=options.context - limit).contains(&n),
                    "context exceeded",
                )?;
                req.rows = n;
                count = Some(n);
                phases.tokenizer_us += elapsed(counting);
            }
            let rank = Instant::now();
            let decision = view.choose(peer, self, req, failed.as_deref())?;
            phases.ranking_us += elapsed(rank);
            let choice = decision.winner.as_ref().unwrap();
            planning_us += elapsed(planning);
            options.check()?;
            let mut emitted = false;
            let mut callback_us = 0;
            *options.chosen.lock().unwrap() = Some(choice.mode);
            let result = peer.generate_queued(
                artifact,
                choice.stages.clone(),
                prompt,
                limit,
                options,
                |id, piece| {
                    emitted = true;
                    let before = Instant::now();
                    let result = emit(id, piece);
                    callback_us += before.elapsed().as_micros();
                    result
                },
            );
            match result {
                Ok(actual) => {
                    let completion_us = elapsed(start);
                    let inputs: Vec<_> = choice
                        .stages
                        .iter()
                        .map(|s| view.readings[&s.peer].clone())
                        .collect();
                    self.remember(&actual, choice, &inputs, request, peer.id(), callback_us);
                    return Ok(AutomaticReport {
                        completion_us,
                        planning_us,
                        phases,
                        predicted_tokens,
                        tokenizer,
                        session_observations,
                        prediction_error_us: i128::from(completion_us - planning_us)
                            - i128::from(choice.total_us),
                        decision,
                        actual,
                        fallbacks: attempt,
                        previous_failure,
                    });
                }
                Err(e) if attempt == 0 && !emitted && e.downcast_ref::<QueueError>().is_none() => {
                    previous_failure = Some(choice.mode);
                    failed = Some(choice.stages.clone());
                    self.links.lock().unwrap().clear();
                }
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
}
#[derive(Clone, Copy)]
pub struct AutoRequest<'a> {
    pub artifact: Artifact,
    pub prompt: &'a str,
    pub limit: usize,
    pub session: Option<u64>,
}

#[derive(Default)]
struct View {
    mode: Option<Mode>,
    local_count: Option<usize>,
    snapshot: Snapshot,
    readings: HashMap<String, Resources>,
    reasons: Vec<&'static str>,
    limited: bool,
    missing: bool,
}
impl View {
    fn measure(&mut self, s: &Scheduler, p: &Peer, a: &str, b: &str) -> bool {
        match s.link(p, a, b) {
            Ok(link) => {
                self.snapshot.links.insert((a.into(), b.into()), link);
                true
            }
            Err(_) => {
                self.missing = true;
                self.reasons.push("unreachable link");
                false
            }
        }
    }
    fn choose(
        &mut self,
        p: &Peer,
        scheduler: &Scheduler,
        req: Request<'_>,
        failed: Option<&[Span]>,
    ) -> Result<Decision> {
        for m in &mut self.snapshot.machines {
            m.samples = scheduler.collect_samples(&m.id, &self.readings[&m.id], req);
        }
        let validate = |spans: &[Span]| -> Result<()> {
            let mode = if spans.len() > 1 {
                Mode::Partitioned
            } else if spans[0].peer == p.id() {
                Mode::Local
            } else {
                Mode::Remote
            };
            ensure(self.mode.is_none_or(|m| m == mode), "mode restriction")?;
            ensure(failed != Some(spans), "failed prior attempt")?;
            ensure(
                spans.len() <= 2 || spans.iter().all(|s| s.pool.cpu()),
                "unqualified GPU chain",
            )?;
            let plan = Plan {
                sampling: Default::default(),
                origin: p.id().into(),
                request: 1,
                attempt: 1,
                abi: abi(spans).into(),
                artifact: req.artifact,
                digest: req.artifact.digest(),
                stages: spans.to_vec(),
                limit: req.limit,
            };
            plan.validate_on(Some(&p.node))
        };
        let mut d = self.snapshot.rank(req, BUDGET, validate);
        if d.truncated && d.winner.is_none() {
            d = self.snapshot.rank(req, BUDGET * 10, validate);
            d.widened = true;
        }
        d.truncated |= self.limited;
        for reason in &self.reasons {
            d.reject(reason)
        }
        if d.winner.is_some() {
            return Ok(d);
        }
        let error = if d.truncated {
            PlanningError::SearchLimit(Box::new(d))
        } else if self.missing || failed.is_some() {
            PlanningError::Unavailable(Box::new(d))
        } else {
            PlanningError::Infeasible(Box::new(d))
        };
        Err(error.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn warm_remote_cost_changes_the_winner_and_expires() -> Result<()> {
        // Synthetic timings around the two reported laptop-origin controls.
        // No accelerator or network timing assumptions enter the assertion via a live run.
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![], false)?;
        let model = Artifact::Qwen;
        let mut r = b.resources(b.id())?;
        r.pool = Pool::Vulkan;
        r.idle_range = Some((model, 0, 24));
        let req = Request {
            origin: a.id(),
            artifact: model,
            rows: 39,
            limit: 32,
        };
        let request = AutoRequest {
            artifact: model,
            prompt: "",
            limit: 32,
            session: None,
        };
        let machine = |p: &Peer, pool| Machine {
            id: p.id().into(),
            pool,
            host: 1 << 30,
            device: 1 << 30,
            warm: Some((0, 24)),
            wait: 0,
            cpu_busy: 0.,
            rates: Rates::prior(pool),
            samples: HashMap::new(),
        };
        let mut snapshot = Snapshot {
            machines: vec![machine(&a, Pool::Cuda), machine(&b, Pool::Vulkan)],
            links: HashMap::from([(
                (a.id().into(), b.id().into()),
                Link {
                    rtt: 1000,
                    transfer: 100,
                },
            )]),
        };
        let scheduler = Scheduler::default();
        let rank = |v: &mut Snapshot| {
            v.machines[1].samples = scheduler.collect_samples(b.id(), &r, req);
            v.rank(req, 1000, |stages| {
                ensure(stages.len() == 1, "single device recheck")
            })
        };
        let first = rank(&mut snapshot).winner.unwrap();
        assert_eq!(first.mode, Mode::Remote);
        let record = |observed| {
            let report = Report {
                stages: vec![Stats {
                    begin: 0,
                    end: 24,
                    reused: true,
                    pool: Pool::Vulkan,
                    prefill_us: 7_000,
                    decode_us: 93_000,
                    ..Default::default()
                }],
                prompt_tokens: 39,
                generated: 32,
                first_us: 0,
                control_bytes: 0,
                init_control_bytes: 0,
                elapsed_us: observed + 50_000u128,
            };
            scheduler.remember(
                &report,
                &first,
                std::slice::from_ref(&r),
                request,
                a.id(),
                50_000,
            );
        };
        record(207_480);
        record(299_260);
        assert_eq!(rank(&mut snapshot).winner.unwrap().mode, Mode::Remote);
        record(310_000);
        let result = rank(&mut snapshot);
        assert_eq!(result.winner.unwrap().mode, Mode::Local);
        let remote = result.runner_up.unwrap();
        assert_eq!(remote.total_us, 299_260);
        assert!(remote.remote_adjustment_us > 0);
        for changed in [
            Request {
                origin: "other",
                ..req
            },
            Request { rows: 40, ..req },
            Request { limit: 31, ..req },
        ] {
            assert_eq!(
                scheduler.collect_samples(b.id(), &r, changed)[&(0, 24)].remote_floor_us,
                0
            );
        }
        for v in scheduler.observations.lock().unwrap().iter_mut() {
            v.at -= FRESH;
        }
        assert_eq!(rank(&mut snapshot).winner.unwrap().mode, Mode::Remote);
        Ok(())
    }

    #[test]
    fn calibration_expires_and_tracks_conditions() -> Result<()> {
        let a = Peer::start(vec![], false)?;
        let mut r = a.resources(a.id())?;
        let scheduler = Scheduler::default();
        let model = Artifact::Qwen;
        scheduler
            .observations
            .lock()
            .unwrap()
            .push_back(Observation {
                id: a.id().into(),
                epoch: r.incarnation,
                battery: r.battery,
                pool: r.pool,
                model,
                begin: 0,
                end: 24,
                rows: 39,
                at: Instant::now(),
                reused: false,
                cpu_busy: Some(10.),
                remote: None,
                sample: Sample {
                    remote_floor_us: 0,
                    prefill: 390,
                    load: 100,
                    decode_step: 10,
                    deviation: 0,
                },
            });
        let samples = |r: &Resources| {
            scheduler.collect_samples(
                a.id(),
                r,
                Request {
                    origin: a.id(),
                    artifact: model,
                    rows: 50,
                    limit: 32,
                },
            )
        };
        r.cpu_busy_percent = Some(12.);
        assert_eq!(samples(&r)[&(0, 24)].prefill, 500);
        r.cpu_busy_percent = Some(80.);
        assert!(samples(&r).is_empty());
        r.cpu_busy_percent = Some(10.);
        r.idle_range = Some((model, 0, 24));
        assert!(samples(&r).is_empty());
        r.idle_range = None;
        r.battery = !r.battery;
        assert!(samples(&r).is_empty());
        r.battery = !r.battery;
        r.incarnation ^= 1;
        assert!(samples(&r).is_empty());
        r.incarnation ^= 1;
        scheduler.observations.lock().unwrap()[0].at -= Duration::from_secs(301);
        assert!(samples(&r).is_empty());
        Ok(())
    }
    #[test]
    fn stale_link_needs_a_live_peer() -> Result<()> {
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![], false)?;
        a.enroll(b.contact(), b.id())?;
        b.enroll(a.contact(), a.id())?;
        let s = Scheduler::default();
        let id = b.id().to_owned();
        s.link(&a, a.id(), &id)?;
        drop(b);
        s.links.lock().unwrap().values_mut().next().unwrap().0 -= FRESH;
        assert!(s.link(&a, a.id(), &id).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires the pinned model directory"]
    fn live_inspection_comparison() -> Result<()> {
        let a = Peer::start(vec![], false)?;
        let b = Peer::start(vec![Artifact::Qwen], true)?;
        a.enroll(b.contact(), b.id())?;
        b.enroll(a.contact(), a.id())?;
        b.reconcile(&[std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")])?;
        let model = Artifact::Qwen;
        let mut before = vec![];
        let mut after = vec![];
        for i in 0..21 {
            for combined in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                let r = if combined {
                    Scheduler::inspect(&a, b.id(), model)?.unwrap()
                } else {
                    let inv = a.sync_inventory(b.id(), None)?;
                    assert_eq!(inv.models[0].artifact, model);
                    let r = a.resources(b.id())?;
                    assert_eq!(inv.incarnation, r.incarnation);
                    r
                };
                let us = elapsed(start);
                assert_eq!(r.incarnation, b.incarnation());
                assert_eq!(r.pool, Pool::Cpu);
                if i > 0 {
                    if combined {
                        after.push(us)
                    } else {
                        before.push(us)
                    }
                }
            }
        }
        println!("inspection_us before={before:?} after={after:?}");
        b.set_rules(vec![(model, Sharing::LocalOnly)])?;
        assert!(Scheduler::inspect(&a, b.id(), model)?.is_none());
        assert!(Scheduler::inspect(&b, b.id(), model)?.is_some());
        b.revoke(a.id())?;
        assert!(Scheduler::inspect(&a, b.id(), model).is_err());
        Ok(())
    }
}
