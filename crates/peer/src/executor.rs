use super::*;
const PROBE: usize = 65536;

impl Node {
    pub fn handle(&self, mut ctl: Pipe) -> Result<()> {
        let Msg::Hello { plan } = (match ctl.recv()? {
            Msg::TokenCount { artifact, text } => {
                return match self.count_prompt(&ctl.peer, artifact, &text) {
                    Ok(n) => ctl.send(Msg::Count(n)),
                    Err(e) if e.downcast_ref::<QueueError>() == Some(&QueueError::Busy) => {
                        ctl.send(Msg::Busy)
                    }
                    Err(e) => Err(e),
                };
            }
            Msg::LinkProfile { target } => {
                self.contact(&ctl.peer)?;
                ensure(self.shared && target != self.id, "invalid link probe")?;
                let p = self.probe(&target)?;
                self.contact(&ctl.peer)?;
                return ctl.send(Msg::LinkResult(p));
            }
            Msg::Inspect(artifact) => {
                let result = self.inspect_artifact(&ctl.peer, artifact)?;
                return ctl.send(Msg::Inspection(result.map(Box::new)));
            }
            Msg::Resources => {
                self.contact(&ctl.peer)?;
                ensure(self.shared || ctl.peer == self.id, "sharing disabled")?;
                let reading = self.resources(&ctl.peer);
                self.contact(&ctl.peer)?;
                return ctl.send(Msg::ResourceReport(reading));
            }
            Msg::SyncInventory(base) => return ctl.send(self.delta(&ctl.peer, base)?),
            Msg::InventoryRequest { known } => {
                let snapshot = self.inventory(&ctl.peer)?;
                let changed = known.as_ref() != Some(&snapshot.revision);
                return ctl.send(Msg::InventoryResult(changed.then_some(snapshot)));
            }
            Msg::Renew(generation) => {
                self.renew(&ctl.peer, &ctl.binding, generation)?;
                return ctl.send(Msg::Ok);
            }
            Msg::Trial(trial) => {
                let book = self.book.lock().unwrap();
                ensure(
                    book.contains_key(&ctl.peer) && trial.cuts.iter().all(|&c| c < 24),
                    "invalid trial",
                )?;
                let mut trials = self.trials.lock().unwrap();
                ensure(!trials.contains_key(&ctl.peer), "duplicate trial")?;
                trials.insert(ctl.peer.clone(), trial);
                drop(trials);
                drop(book);
                return ctl.send(Msg::Ok);
            }
            Msg::Qualify(test) => return self.run_check(ctl, test, false).map(|_| ()),
            Msg::CapacityHello => {
                let peer = self.contact(&ctl.peer)?;
                let compatible = self.models.is_empty()
                    && ctl.binding == capacity::binding(peer.addr.ip().is_loopback());
                return ctl.send(if compatible {
                    Msg::Ok
                } else {
                    Msg::CapacityMismatch
                });
            }
            kind @ (Msg::CapacityLink | Msg::Link) => {
                let capacity_link = matches!(kind, Msg::CapacityLink);
                let mut lock = self.pending.lock().unwrap();
                if capacity_link {
                    if !self.models.is_empty()
                        || lock
                            .as_ref()
                            .is_some_and(|s| s.from != ctl.peer || s.binding != ctl.binding)
                    {
                        drop(lock);
                        return ctl.send(Msg::CapacityMismatch);
                    }
                    if lock.is_none() {
                        drop(lock);
                        return ctl.send(Msg::CapacityWaiting);
                    }
                }
                let slot = lock.as_ref().ok_or("unsolicited link")?;
                ensure(
                    slot.capacity == capacity_link
                        && slot.binding == ctl.binding
                        && slot.from == ctl.peer,
                    "wrong neighbor",
                )?;
                let slot = lock.take().unwrap();
                drop(lock);
                ctl.send(Msg::Ok)?;
                return slot.tx.try_send(ctl).map_err(|_| "expired link".into());
            }
            Msg::Ping => {
                ctl.send(Msg::Ok)?;
                for _ in 0..5 {
                    self.contact(&ctl.peer)?;
                    ensure(matches!(ctl.recv()?, Msg::Ping), "ping")?;
                    ctl.send(Msg::Ok)?;
                }
                ensure(matches!(ctl.recv()?, Msg::Probe), "probe")?;
                let mut data = vec![0; PROBE];
                ctl.io.read_exact(&mut data)?;
                ensure(data.iter().all(|x| *x == 0), "probe bytes")?;
                return ctl.send(Msg::Ok);
            }
            other => other,
        }) else {
            return Err("expected hello".into());
        };
        plan.validate_on(Some(self))?;
        ensure(
            plan.origin == ctl.peer && ctl.binding == plan.binding(),
            "plan identity",
        )?;
        let index = plan
            .stages
            .iter()
            .position(|s| s.peer == self.id)
            .ok_or("not a participant")?;
        let span = &plan.stages[index];
        ensure(span.pool == self.pool, "wrong execution pool")?;
        let prev = index.checked_sub(1).map(|i| &plan.stages[i].peer);
        let next = plan.stages.get(index + 1).map(|s| &s.peer);
        let authorized = || -> Result<()> {
            self.resolve(plan.artifact, &plan.origin)?;
            ensure(!self.stop.load(Ordering::Acquire), "stopping")?;
            for id in [Some(&plan.origin), prev, next].into_iter().flatten() {
                self.contact(id)?;
            }
            Ok(())
        };
        authorized()?;
        let guard = match self.prepare(&plan, span, false) {
            Err(e) if e.downcast_ref::<QueueError>() == Some(&QueueError::Busy) => {
                return ctl.send(Msg::Busy);
            }
            other => other?,
        };
        {
            let mut last = self.last.lock().unwrap();
            let seq = last.entry(plan.origin.clone()).or_default();
            ensure(plan.request > *seq, "replayed request")?;
            *seq = plan.request;
        }
        guard.attach(ctl.interrupt.take());
        ctl.send(Msg::Held(guard.generation()))?;
        let Msg::Commit(generation) = ctl.recv()? else {
            return Err("commit required".into());
        };
        authorized()?;
        guard.commit(generation)?;
        ctl.send(Msg::Ok)?;
        ensure(matches!(ctl.recv()?, Msg::Load), "expected load")?;
        authorized()?;
        guard.check()?;
        let load = Instant::now();
        let (mut worker, bytes, reused) = guard.load(&plan, span)?;
        guard.running(bytes)?;
        let mut stats = Stats {
            load_us: load.elapsed().as_micros() as u64,
            reused,
            begin: span.begin,
            end: span.end,
            pool: self.pool,
            estimated_device: (!self.pool.cpu()).then_some(bytes),
            estimated_cpu: if self.pool.cpu() { bytes } else { 0 },
            ..Default::default()
        };
        let (tx, rx) = mpsc::sync_channel(1);
        if let Some(from) = prev {
            *self.pending.lock().unwrap() = Some(Pending {
                capacity: false,
                from: from.clone(),
                binding: ctl.binding.clone(),
                tx,
            });
        }
        ctl.send(Msg::Ready { bytes })?;
        ensure(matches!(ctl.recv()?, Msg::Wire), "expected wiring")?;
        authorized()?;
        guard.check()?;
        let mut output = if let Some(id) = next {
            let mut p = self.dial(id)?;
            p.binding = ctl.binding.clone();
            p.send(Msg::Link)?;
            p.expect_ok()?;
            Some(p)
        } else {
            None
        };
        let mut input = if prev.is_some() {
            Some(rx.recv_timeout(WAIT)?)
        } else {
            None
        };
        ctl.send(Msg::Ok)?;
        let mut prompt = Vec::new();
        if prev.is_none() {
            let Msg::Prompt(text) = ctl.recv()? else {
                return Err("missing prompt".into());
            };
            authorized()?;
            guard.check()?;
            prompt = worker.chat(&text)?;
            ensure(prompt.len() + plan.limit <= 2048, "context")?;
            ctl.send(Msg::Count(prompt.len()))?;
        }
        let mut decode = 0;
        loop {
            let msg = ctl.recv()?;
            authorized()?;
            guard.check()?;
            if matches!(msg, Msg::Finish) {
                break;
            }
            let Msg::Step {
                pos,
                rows,
                token,
                prefill,
            } = msg
            else {
                return Err("expected step".into());
            };
            ensure(
                pos == stats.positions && (1..=512).contains(&rows) && pos + rows <= 2048,
                "step order",
            )?;
            #[cfg(test)]
            if self.kill.swap(false, Ordering::AcqRel) {
                worker.test_kill()?;
            }
            let computing;
            let out = if let Some(p) = input.as_mut() {
                ensure(token.is_none(), "unexpected token")?;
                let v = p.get_rows(pos, rows)?;
                stats.activation_in += v.len() * 4;
                computing = Instant::now();
                worker.rows(&v)?
            } else if pos < prompt.len() {
                ensure(
                    token.is_none() && pos + rows <= prompt.len(),
                    "prefill order",
                )?;
                computing = Instant::now();
                worker.tokens(&prompt[pos..pos + rows])?
            } else {
                decode += 1;
                ensure(rows == 1 && decode < plan.limit, "decode limit")?;
                computing = Instant::now();
                worker.tokens(&[token.ok_or("missing decode token")?])?
            };
            let elapsed = computing.elapsed().as_micros() as u64;
            if prefill {
                stats.prefill_us += elapsed
            } else {
                stats.decode_us += elapsed
            }
            authorized()?;
            guard.check()?;
            let result = match out {
                Output::Rows(v) => {
                    output.as_mut().ok_or("missing next")?.put_rows(pos, &v)?;
                    stats.activation_out += v.len() * 4;
                    None
                }
                Output::Token(id) => {
                    let (text, eos) = worker.piece(id)?;
                    Some(Piece { id, text, eos })
                }
            };
            stats.positions += rows;
            stats.calls += 1;
            ctl.send(Msg::Done {
                position: stats.positions,
                result,
            })?;
        }
        stats.data_headers = input.iter().chain(output.iter()).map(|p| p.headers).sum();
        guard.finish(&plan, span, worker, bytes)?;
        drop(guard);
        ctl.send(Msg::Released(stats))
    }
}
