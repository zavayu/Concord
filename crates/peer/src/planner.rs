//! Deterministic placement over the existing one-contiguous-span-per-peer ABI.
//! All costs are in microseconds. Planning never acquires a lease.
use super::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
pub enum Mode {
    Local,
    Remote,
    Partitioned,
}

#[derive(Clone, Debug, Serialize)]
pub struct Choice {
    pub stages: Vec<Span>,
    pub mode: Mode,
    pub queue_us: u64,
    pub startup_us: u64,
    pub prefill_us: u64,
    pub decode_us: u64,
    pub network_us: u64,
    pub remote_adjustment_us: u64,
    pub total_us: u64,
    pub uncertainty_us: u64,
    pub activation_bytes: u64,
    pub calibrated_stages: usize,
}
impl Choice {
    fn order(&self, other: &Self) -> std::cmp::Ordering {
        let key = |p: &Self| (p.total_us, p.stages.len(), p.startup_us);
        key(self).cmp(&key(other)).then_with(|| {
            self.stages
                .iter()
                .map(|s| (&s.peer, s.end))
                .cmp(other.stages.iter().map(|s| (&s.peer, s.end)))
        })
    }
}
#[derive(Default, Debug, Serialize)]
pub struct Decision {
    pub winner: Option<Choice>,
    pub runner_up: Option<Choice>,
    pub candidates: usize,
    pub visited: usize,
    pub truncated: bool,
    pub widened: bool,
    pub rejected: BTreeMap<String, usize>,
}
impl Decision {
    pub(super) fn reject(&mut self, reason: &str) {
        *self.rejected.entry(reason.into()).or_default() += 1;
    }
    fn consider(&mut self, c: Choice) {
        if self.winner.as_ref().is_none_or(|w| c.order(w).is_lt()) {
            self.runner_up = self.winner.replace(c);
        } else if self.runner_up.as_ref().is_none_or(|w| c.order(w).is_lt()) {
            self.runner_up = Some(c);
        }
    }
}

/// Phase measurements for this exact range and request shape.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub remote_floor_us: u64,
    pub load: u64,
    pub prefill: u64,
    pub decode_step: u64,
    pub deviation: u64,
}
#[derive(Clone, Debug)]
pub(super) struct Machine {
    pub id: String,
    pub pool: Pool,
    pub host: u64,
    pub device: u64,
    pub warm: Option<(u8, u8)>,
    pub wait: u64,
    pub cpu_busy: f64,
    pub rates: Rates,
    pub samples: HashMap<(u8, u8), Sample>,
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Rates {
    pub startup: u64,
    pub prefill_per_row: u64,
    pub decode: u64,
}
impl Rates {
    pub fn prior(pool: Pool) -> Self {
        // Ocean trace priors, rounded. Cold intercept includes process startup,
        // digest verification and first-use kernels. See docs/m6.md.
        let (startup, prefill_per_row, decode) = match pool {
            Pool::Cpu => (830_000, 10_180, 26_110),
            Pool::Vulkan => (1_241_000, 176, 4_888),
            Pool::Cuda => (1_581_000, 572, 6_693),
        };
        Self {
            startup,
            prefill_per_row,
            decode,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Link {
    pub rtt: u64,
    pub transfer: u64,
}
impl From<Profile> for Link {
    fn from(p: Profile) -> Self {
        Self {
            rtt: p.median_ping_us.clamp(1, 60_000_000) as u64,
            transfer: p
                .upload_65536_us
                .saturating_sub(p.median_ping_us)
                .clamp(1, 60_000_000) as u64,
        }
    }
}
impl Link {
    fn data(self, bytes: u64) -> u64 {
        (bytes * self.transfer).div_ceil(65536)
    }
}

#[derive(Default)]
pub(super) struct Snapshot {
    pub machines: Vec<Machine>,
    pub links: HashMap<(String, String), Link>,
}
#[derive(Clone, Copy)]
pub(super) struct Request<'a> {
    pub origin: &'a str,
    pub artifact: Artifact,
    pub rows: usize,
    pub limit: usize,
}
struct Search<'a, F> {
    snapshot: &'a Snapshot,
    request: Request<'a>,
    budget: usize,
    decision: Decision,
    validate: F,
    path: Vec<Span>,
    used: Vec<bool>,
}
impl Snapshot {
    pub fn rank(
        &self,
        request: Request<'_>,
        budget: usize,
        validate: impl Fn(&[Span]) -> Result<()>,
    ) -> Decision {
        let mut search = Search {
            snapshot: self,
            request,
            budget,
            validate,
            decision: Decision::default(),
            path: vec![],
            used: vec![false; self.machines.len()],
        };
        // Cover every singleton and ordered pair before exploring longer paths.
        for depth in 1..=self.machines.len().min(24) {
            search.walk(0, depth);
            if search.decision.truncated {
                break;
            }
        }
        search.decision
    }
}
impl<F: Fn(&[Span]) -> Result<()>> Search<'_, F> {
    fn walk(&mut self, begin: u8, remaining: usize) {
        let last = remaining == 1;
        let max_end = 25 - remaining as u8;
        for (idx, m) in self.snapshot.machines.iter().enumerate() {
            if self.used[idx] {
                continue;
            }
            if let Some(prev) = self.path.last()
                && !self
                    .snapshot
                    .links
                    .contains_key(&(prev.peer.clone(), m.id.clone()))
            {
                self.decision.reject("missing directional link");
                continue;
            }
            for end in (if last { 24 } else { begin + 1 })..=max_end {
                if self.decision.visited >= self.budget {
                    self.decision.truncated = true;
                    return;
                }
                self.decision.visited += 1;
                let span = Span {
                    peer: m.id.clone(),
                    pool: m.pool,
                    begin,
                    end,
                };
                let Ok(d) = span.demand(self.request.artifact) else {
                    self.decision.reject("unsupported geometry");
                    continue;
                };
                if m.warm != Some((begin, end)) && (d.host > m.host || d.device > m.device) {
                    self.decision.reject("memory");
                    continue;
                }
                self.used[idx] = true;
                self.path.push(span);
                if last {
                    self.decision.candidates += 1;
                    if let Err(e) = (self.validate)(&self.path) {
                        self.decision.reject(&e.to_string())
                    } else if let Some(c) = self.score() {
                        self.decision.consider(c)
                    } else {
                        self.decision.reject("missing control link")
                    }
                } else {
                    self.walk(end, remaining - 1)
                }
                self.path.pop();
                self.used[idx] = false;
                if self.decision.truncated {
                    return;
                }
            }
        }
    }
    fn score(&self) -> Option<Choice> {
        let req = self.request;
        let rows = req.rows as u64;
        let steps = (req.limit as u64).saturating_sub(1);
        let chunks = rows.div_ceil(512);
        let calls = chunks + steps;
        let mut wait = 0;
        let mut setup = 0;
        let mut prefill = 0;
        let mut decode = 0;
        let mut control = 0;
        let mut step_rtt = 0;
        let mut network = 0;
        let mut calibrated = 0;
        let mut remote_floor_us = 0;
        let mut error = 0;
        let mut bytes = 0;
        let mode = if self.path.len() > 1 {
            Mode::Partitioned
        } else if self.path[0].peer == req.origin {
            Mode::Local
        } else {
            Mode::Remote
        };
        for (i, s) in self.path.iter().enumerate() {
            let m = self.snapshot.machines.iter().find(|m| m.id == s.peer)?;
            let key = (s.begin, s.end);
            let warm = m.warm == Some(key);
            let rates = m.rates;
            let blocks = u64::from(s.end - s.begin);
            // Endpoint-specific operators and the vocabulary projection have nonzero cost.
            let units = blocks * 10 + u64::from(s.begin == 0) * 3 + u64::from(s.end == 24) * 27;
            let stage = admission::stage_budget(req.artifact, s.begin, s.end).ok()?;
            let full = admission::stage_budget(req.artifact, 0, 24).ok()?;
            // GPU first-use kernels dominate small layer changes. Scaling the
            // whole intercept by bytes rewarded unnecessary one-block CPU splits.
            let cold = if m.pool.cpu() {
                rates.startup / 2 + (rates.startup / 2) * stage / full
            } else if let Some(full) = m.samples.get(&(0, 24)).filter(|s| s.load > 0) {
                // The same accelerator pays first-use costs even if a CPU takes
                // one block. Use its observed intercept for unmeasured cuts.
                full.load
                    .saturating_add(full.prefill.saturating_sub(rates.prefill_per_row * rows))
            } else {
                rates.startup
            };
            let busy = if s.pool.cpu() {
                (m.cpu_busy.clamp(0., 100.) * 2.) as u64
            } else {
                0
            };
            let scale = |us: u64| us * units * (100 + busy) / 27000;
            let first = scale(rates.prefill_per_row * rows) + chunks * 40;
            let step = scale(rates.decode) * (8192 + rows + steps / 2) / 8192 + 40;
            let (load, p, d) = if let Some(sample) = m.samples.get(&key) {
                calibrated += 1;
                if mode == Mode::Remote && warm {
                    remote_floor_us = sample.remote_floor_us;
                }
                error += sample.deviation;
                (
                    if sample.load == 0 { cold } else { sample.load },
                    sample.prefill,
                    if sample.decode_step == 0 {
                        step
                    } else {
                        sample.decode_step
                    },
                )
            } else {
                error += (first + step * steps + if warm { 0 } else { cold }) / 3;
                (cold, first, step)
            };
            wait = wait.max(m.wait);
            setup = setup.max(if warm { 0 } else { load });
            prefill += p;
            decode += d * steps;
            if s.peer != req.origin {
                let link = self
                    .snapshot
                    .links
                    .get(&(req.origin.to_owned(), s.peer.clone()))?;
                // Dial, prepare and commit are serialized. Step controls fan out.
                control += 5 * link.rtt;
                step_rtt = step_rtt.max(link.rtt);
                if i == 0 {
                    control += link.rtt + link.data(rows * 4)
                }
                if s.end == 24 {
                    control += link.data((steps + 1) * 32)
                }
            }
            if i > 0 {
                let left = &self.path[i - 1];
                let link = self
                    .snapshot
                    .links
                    .get(&(left.peer.clone(), s.peer.clone()))?;
                let payload = (rows + steps) * WIDTH as u64 * 4;
                bytes += payload;
                network += calls * (link.rtt.div_ceil(2) + 35) + link.data(payload) + link.rtt * 2;
            }
        }
        network += control + step_rtt * (calls + 3);
        let execution = setup + prefill + decode + network;
        // The measured path already includes compute and transport. Correct only the shortfall.
        let remote_adjustment_us = remote_floor_us.saturating_sub(execution);
        let total = wait.saturating_add(execution.max(remote_floor_us));
        Some(Choice {
            stages: self.path.clone(),
            mode,
            queue_us: wait,
            startup_us: setup,
            prefill_us: prefill,
            decode_us: decode,
            network_us: network,
            remote_adjustment_us,
            total_us: total,
            activation_bytes: bytes,
            uncertainty_us: error + network / 4 + wait / 2,
            calibrated_stages: calibrated,
        })
    }
}
#[cfg(test)]
mod tests;
