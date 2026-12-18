use super::*;

#[derive(Serialize, Debug)]
pub struct Report {
    pub stages: Vec<Stats>,
    pub prompt_tokens: usize,
    pub generated: usize,
    pub init_control_bytes: usize,
    pub control_bytes: usize,
    pub first_us: u128,
    pub elapsed_us: u128,
}
#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub struct Profile {
    pub median_ping_us: u128,
    pub upload_65536_us: u128,
}
impl Peer {
    pub fn profile(&self, id: &str) -> Result<Profile> {
        self.node.probe(id)
    }
}
impl Node {
    pub(super) fn probe(&self, id: &str) -> Result<Profile> {
        let mut p = self.dial(id)?;
        p.send(Msg::Ping)?;
        p.expect_ok()?;
        let mut times = [0; 5];
        for t in &mut times {
            let start = Instant::now();
            p.send(Msg::Ping)?;
            p.expect_ok()?;
            *t = start.elapsed().as_micros();
        }
        times.sort();
        let data = vec![0; 65536];
        let start = Instant::now();
        p.send(Msg::Probe)?;
        p.io.write_all(&data)?;
        p.io.flush()?;
        p.expect_ok()?;
        Ok(Profile {
            median_ping_us: times[2],
            upload_65536_us: start.elapsed().as_micros(),
        })
    }
}
impl Peer {
    pub(super) fn plan(&self, artifact: Artifact, stages: Vec<Span>, limit: usize) -> Plan {
        Plan {
            sampling: Default::default(),
            origin: self.id().into(),
            request: self.node.serial.fetch_add(1, Ordering::Relaxed),
            attempt: 1,
            abi: abi(&stages).into(),
            artifact,
            digest: artifact.digest(),
            stages,
            limit,
        }
    }
    pub fn generate(
        &self,
        artifact: Artifact,
        stages: Vec<Span>,
        prompt: &str,
        limit: usize,
        emit: impl FnMut(i32, &[u8]) -> Result<()>,
    ) -> Result<Report> {
        self.attempt(artifact, stages, prompt, limit, None, emit)
    }
    pub(super) fn attempt(
        &self,
        artifact: Artifact,
        stages: Vec<Span>,
        prompt: &str,
        limit: usize,
        options: Option<&QueueOptions>,
        mut emit: impl FnMut(i32, &[u8]) -> Result<()>,
    ) -> Result<Report> {
        let start = Instant::now();
        let mut plan = self.plan(artifact, stages, limit);
        if let Some(q) = options {
            plan.sampling = q.sampling;
        }
        plan.validate_on(Some(&self.node))?;
        ensure(prompt.len() <= 60000 && !prompt.contains("<|"), "prompt")?;
        if plan.stages.len() == 1 && plan.stages[0].peer == self.id() {
            return self.local(&plan, prompt, emit, start, options);
        }
        let mut ids: Vec<_> = plan.stages.iter().map(|s| s.peer.clone()).collect();
        ids.sort();
        let mut held = HashMap::new();
        let mut leases = Vec::new();
        let binding = plan.binding();
        // No executor may load until the origin holds every exclusive slot.
        for id in ids {
            if let Some(q) = options {
                q.check()?;
            }
            let mut c = self.node.dial(&id)?;
            c.binding = binding.clone();
            c.send(Msg::Hello { plan: plan.clone() })?;
            let generation = match c.recv()? {
                Msg::Held(g) => g,
                Msg::Busy => return Err(QueueError::Busy.into()),
                _ => return Err("reservation".into()),
            };
            leases.push((id.clone(), generation));
            held.insert(id, c);
        }
        for (id, generation) in &leases {
            if let Some(q) = options {
                q.check()?;
            }
            let ctl = held.get_mut(id).unwrap();
            ctl.send(Msg::Commit(*generation))?;
            ctl.expect_ok()?;
        }
        let _renewals = admission::Renewals::start(&self.node, leases, binding);
        let mut links: Vec<_> = plan
            .stages
            .iter()
            .map(|s| held.remove(&s.peer).unwrap())
            .collect();
        for c in &mut links {
            c.send(Msg::Load)?;
        }
        for c in &mut links {
            ensure(
                matches!(c.recv()?,Msg::Ready{bytes} if bytes>0 && bytes<=1<<30),
                "not ready",
            )?;
        }
        for c in &mut links {
            c.send(Msg::Wire)?;
        }
        for c in &mut links {
            c.expect_ok()?;
        }
        let init_control_bytes = links.iter().map(|p| p.headers).sum();
        links[0].send(Msg::Prompt(prompt.into()))?;
        let Msg::Count(n) = links[0].recv()? else {
            return Err("prompt count".into());
        };
        ensure((1..=2048 - limit).contains(&n), "context")?;
        let (mut pos, mut generated, mut token, mut first_us) = (0, 0, None, 0);
        while generated < limit {
            if let Some(q) = options {
                q.check()?;
            }
            let rows = if pos < n { (n - pos).min(512) } else { 1 };
            for (i, c) in links.iter_mut().enumerate() {
                self.node.contact(&c.peer)?;
                c.send(Msg::Step {
                    prefill: pos < n,
                    pos,
                    rows,
                    token: if i == 0 { token } else { None },
                })?;
            }
            pos += rows;
            let mut sampled = None;
            let count = links.len();
            for (i, c) in links.iter_mut().enumerate() {
                let Msg::Done { position, result } = c.recv()? else {
                    return Err("stage failed".into());
                };
                ensure(
                    position == pos && result.is_some() == (i + 1 == count),
                    "position or head",
                )?;
                sampled = result;
            }
            if pos < n {
                continue;
            }
            let piece = sampled.ok_or("no output")?;
            ensure(
                (0..151936).contains(&piece.id) && piece.text.len() <= 512,
                "invalid piece",
            )?;
            if generated == 0 {
                first_us = start.elapsed().as_micros();
            }
            emit(piece.id, &piece.text)?;
            generated += 1;
            token = Some(piece.id);
            if options.is_some_and(|q| q.stopped(piece.eos)) || piece.eos {
                break;
            }
        }
        let elapsed_us = start.elapsed().as_micros();
        for c in &mut links {
            c.send(Msg::Finish)?;
        }
        let mut stages = Vec::new();
        for (s, c) in plan.stages.iter().zip(&mut links) {
            let Msg::Released(stats) = c.recv()? else {
                return Err("unreleased".into());
            };
            ensure(
                stats.pool == s.pool
                    && stats.begin == s.begin
                    && stats.end == s.end
                    && stats.positions == pos
                    && stats.calls == n.div_ceil(512) + generated - 1
                    && stats.activation_in == if s.begin == 0 { 0 } else { pos * WIDTH * 4 }
                    && stats.activation_out == if s.end == 24 { 0 } else { pos * WIDTH * 4 },
                "inconsistent accounting",
            )?;
            stages.push(stats);
        }
        Ok(Report {
            stages,
            prompt_tokens: n,
            generated,
            init_control_bytes,
            control_bytes: links.iter().map(|p| p.headers).sum(),
            first_us,
            elapsed_us,
        })
    }
    fn local(
        &self,
        plan: &Plan,
        prompt: &str,
        mut emit: impl FnMut(i32, &[u8]) -> Result<()>,
        start: Instant,
        options: Option<&QueueOptions>,
    ) -> Result<Report> {
        let guard = self.node.prepare(plan, &plan.stages[0], true)?;
        guard.commit(guard.generation())?;
        ensure(
            self.node.models.contains(&plan.artifact),
            "missing local model",
        )?;
        let pool = self.node.pool;
        ensure(plan.stages[0].pool == pool, "wrong local pool")?;
        let load = Instant::now();
        let (mut w, bytes, reused) = guard.load(plan, &plan.stages[0])?;
        plan.sampling.apply(&mut w)?;
        guard.running(bytes)?;
        let mut stats = Stats {
            load_us: load.elapsed().as_micros() as u64,
            reused,
            end: 24,
            pool,
            estimated_device: (!pool.cpu()).then_some(bytes),
            estimated_cpu: if pool.cpu() { bytes } else { 0 },
            ..Default::default()
        };
        let ids = w.chat(prompt)?;
        ensure(ids.len() + plan.limit <= 2048, "context")?;
        let (mut generated, mut first_us, mut token) = (0, 0, 0);
        while generated < plan.limit {
            if let Some(q) = options {
                q.check()?;
            }
            self.node.resolve(plan.artifact, self.id())?;
            let rows = if stats.positions < ids.len() {
                &ids[stats.positions..ids.len().min(stats.positions + 512)]
            } else {
                std::slice::from_ref(&token)
            };
            let computing = Instant::now();
            let Output::Token(id) = w.tokens(rows)? else {
                return Err("missing projection".into());
            };
            let elapsed = computing.elapsed().as_micros() as u64;
            if stats.positions < ids.len() {
                stats.prefill_us += elapsed
            } else {
                stats.decode_us += elapsed
            }
            stats.calls += 1;
            stats.positions += rows.len();
            if stats.positions < ids.len() {
                continue;
            }
            let (piece, eos) = w.piece(id)?;
            if generated == 0 {
                first_us = start.elapsed().as_micros();
            }
            emit(id, &piece)?;
            generated += 1;
            token = id;
            if options.is_some_and(|q| q.stopped(eos)) || eos {
                break;
            }
        }
        let elapsed_us = start.elapsed().as_micros();
        guard.finish(plan, &plan.stages[0], w, bytes)?;
        Ok(Report {
            stages: vec![stats],
            prompt_tokens: ids.len(),
            generated,
            init_control_bytes: 0,
            control_bytes: 0,
            first_us,
            elapsed_us,
        })
    }
}
