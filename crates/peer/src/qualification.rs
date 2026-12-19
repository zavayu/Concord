//! Fixed, teacher-forced diagnostics. Logits stay on the head host.
use super::*;
use concord_runtime::ScoreInput;

const LIMITS: &str = include_str!("../../../fixtures/m4-cross.json");
// The head's unsplit CPU oracle must follow its platform's pinned
// trajectory. The fixture is also part of the qualification binding.
const GOLD: &str = if cfg!(windows) {
    include_str!("../../../fixtures/windows.json")
} else {
    include_str!("../../../fixtures/linux.json")
};
const SUFFIX: &str = " The red boat sailed across the quiet lake.";

#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Case {
    Ocean,
    Shared,
    Long,
}
impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::Ocean => "ocean",
            Self::Shared => "shared",
            Self::Long => "long",
        }
    }
    fn artifact(self) -> Artifact {
        if self == Self::Shared {
            Artifact::Tied
        } else {
            Artifact::Qwen
        }
    }
}
fn order(a: Pool, b: Pool) -> Result<&'static str> {
    match (a, b) {
        (Pool::Vulkan, Pool::Cuda) => Ok("vg"),
        (Pool::Cuda, Pool::Vulkan) => Ok("gv"),
        (Pool::Vulkan, Pool::Vulkan) => Ok("vv"),
        (Pool::Cpu, Pool::Cpu) => Ok("cc"),
        (Pool::Cuda, Pool::Cuda) => Ok("gg"),
        _ => Err("unsupported qualification pair".into()),
    }
}
#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub(super) struct Check {
    case: Case,
    cut: u8,
    first: String,
    last: String,
    left: Pool,
    right: Pool,
    request: u64,
    digest: String,
    protocol: String,
}
impl Check {
    fn new(
        case: Case,
        cut: u8,
        first: &str,
        last: &str,
        left: Pool,
        right: Pool,
        request: u64,
    ) -> Self {
        Self {
            case,
            cut,
            first: first.into(),
            last: last.into(),
            left,
            right,
            request,
            digest: case.artifact().digest(),
            protocol: hash(format!("score-v1/{LIMITS}/{GOLD}/{SUFFIX}").as_bytes()),
        }
    }
    fn key(&self) -> String {
        hash(&serde_json::to_vec(self).unwrap())
    }
    fn grant(&self) -> String {
        let mut t = self.clone();
        t.request = 0;
        t.key()
    }
}
#[derive(Default, Serialize, Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub(super) struct Evidence {
    calls: usize,
    positions: usize,
    boundary: f64,
    relative: f64,
    logit: f64,
    trajectory: f64,
    heldout: f64,
    mean_top5: f64,
    min_top5: f64,
    different_ids: usize,
    targets: usize,
    suffix: usize,
}
#[derive(Serialize, Debug)]
pub struct Qualification {
    case: Case,
    cut: u8,
    order: String,
    pub accepted: bool,
    activation_bytes: usize,
    metrics: Evidence,
}

fn top(v: &[f32]) -> [usize; 5] {
    let mut ids = [usize::MAX; 5];
    for (i, &x) in v.iter().enumerate() {
        if ids[4] != usize::MAX && x <= v[ids[4]] {
            continue;
        }
        let mut j = 4;
        while j > 0 && (ids[j - 1] == usize::MAX || x > v[ids[j - 1]]) {
            ids[j] = ids[j - 1];
            j -= 1;
        }
        ids[j] = i;
    }
    ids
}
fn loss(v: &[f32], target: usize) -> f64 {
    let peak = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    peak - v[target] as f64 + v.iter().map(|&x| (x as f64 - peak).exp()).sum::<f64>().ln()
}
impl Evidence {
    fn hidden(&mut self, a: &[f32], b: &[f32]) -> Result<()> {
        self.residual(a, b, Model::Qwen)
    }
    pub(super) fn residual(&mut self, a: &[f32], b: &[f32], model: Model) -> Result<()> {
        let width = model.geometry().width;
        ensure(a.len() == b.len() && a.len().is_multiple_of(width), "shape")?;
        for (x, y) in a.chunks(width).zip(b.chunks(width)) {
            let (mut norm, mut sum) = (0., 0.);
            for (&u, &v) in x.iter().zip(y) {
                let d = u as f64 - v as f64;
                self.boundary = self.boundary.max(d.abs());
                sum += d * d;
                norm += (u as f64).powi(2);
            }
            ensure(norm > 0. && sum.is_finite(), "invalid boundary")?;
            self.relative = self.relative.max((sum / norm).sqrt());
        }
        Ok(())
    }
    fn scores(&mut self, a: &[f32], b: &[f32], label: Option<(i32, bool)>) -> Result<()> {
        self.projection(a, b, label, Model::Qwen)
    }
    pub(super) fn projection(
        &mut self,
        a: &[f32],
        b: &[f32],
        label: Option<(i32, bool)>,
        model: Model,
    ) -> Result<()> {
        ensure(
            a.len() == model.geometry().vocab as usize && b.len() == a.len(),
            "vocabulary",
        )?;
        let (one, two) = (top(a), top(b));
        for (&x, &y) in a.iter().zip(b) {
            ensure(x.is_finite() && y.is_finite(), "nonfinite score")?;
            self.logit = self.logit.max((x as f64 - y as f64).abs());
        }
        let overlap = one.iter().filter(|i| two.contains(i)).count() as f64 / 5.;
        self.mean_top5 += overlap;
        self.min_top5 = self.min_top5.min(overlap);
        if let Some((target, held)) = label {
            let id = target as usize;
            let delta = loss(b, id) - loss(a, id);
            if held {
                self.heldout += delta;
                self.suffix += 1;
            } else {
                ensure(one[0] == id, "oracle differs from golden")?;
                self.different_ids += usize::from(two[0] != id);
                self.trajectory += delta;
                self.targets += 1;
            }
        }
        Ok(())
    }
    pub(super) fn capacity() -> Self {
        Self {
            min_top5: 1.,
            ..Default::default()
        }
    }
    pub(super) fn boundary_report(&self) -> serde_json::Value {
        serde_json::json!({"boundary":self.boundary,"relative":self.relative})
    }
    pub(super) fn boundary_passes(&self, limits: &serde_json::Value) -> Result<bool> {
        Ok(self.boundary
            <= limits["boundary"]
                .as_f64()
                .ok_or("missing boundary limit")?
            && self.relative
                <= limits["relative"]
                    .as_f64()
                    .ok_or("missing relative limit")?)
    }
    pub(super) fn finish_capacity(&mut self, limits: &serde_json::Value) -> Result<bool> {
        ensure(self.targets == 32 && self.suffix == 9, "capacity evidence")?;
        self.calls = self.targets + self.suffix;
        self.positions = 39 + self.calls - 1;
        self.mean_top5 /= self.calls as f64;
        self.trajectory = self.trajectory.abs() / self.targets as f64;
        self.heldout = self.heldout.abs() / self.suffix as f64;
        self.within(|key| {
            limits[key]
                .as_f64()
                .ok_or_else(|| "missing capacity bound".into())
        })
    }
    fn accepted(&self, o: &str, case: Case) -> Result<bool> {
        let manifest: serde_json::Value = serde_json::from_str(LIMITS)?;
        let exact = matches!(o, "cc");
        let l = &manifest[match o {
            "vv" => "vg",
            "gg" => "gv",
            other => other,
        }][case.name()];
        let bound = |key: &str| -> Result<f64> {
            if exact {
                return Ok(match key {
                    "different_ids" => 0.,
                    "mean_top5" | "min_top5" => 1.,
                    _ => 1e-5,
                });
            }
            let limits = if o == "vv" {
                &manifest["gv"][case.name()]
            } else if o == "gg" {
                &manifest["vg"][case.name()]
            } else {
                l
            };
            let row = if matches!(key, "relative" | "boundary") {
                l
            } else {
                limits
            };
            row[key].as_f64().ok_or_else(|| "missing gate".into())
        };
        self.within(bound)
    }
    fn within(&self, bound: impl Fn(&str) -> Result<f64>) -> Result<bool> {
        Ok(self.boundary <= bound("boundary")?
            && self.relative <= bound("relative")?
            && self.logit <= bound("logit")?
            && self.trajectory <= bound("trajectory")?
            && self.heldout <= bound("heldout")?
            && self.different_ids as f64 <= bound("different_ids")?
            && self.mean_top5 >= bound("mean_top5")?
            && self.min_top5 >= bound("min_top5")?)
    }
}

impl Peer {
    pub fn qualify(
        &self,
        pin: &str,
        other: Pool,
        first: bool,
        case: Case,
        cut: u8,
    ) -> Result<Qualification> {
        ensure(pin != self.id(), "distinct peers required")?;
        let (left, right, a, b) = if first {
            (self.node.pool, other, self.id(), pin)
        } else {
            (other, self.node.pool, pin, self.id())
        };
        let test = Check::new(
            case,
            cut,
            a,
            b,
            left,
            right,
            self.node.serial.fetch_add(1, Ordering::Relaxed),
        );
        let mut pipe = self.node.dial(pin)?;
        pipe.binding = test.key();
        pipe.send(Msg::Qualify(test.clone()))?;
        self.node.run_check(pipe, test, true)
    }
}
impl Node {
    pub(super) fn require_qualification(&self, plan: &Plan) -> Result<()> {
        let [a, b] = plan.stages.as_slice() else {
            return Err("two endpoints required".into());
        };
        ensure(
            (plan.origin == a.peer || plan.origin == b.peer)
                && (self.id == a.peer || self.id == b.peer),
            "origin must participate",
        )?;
        let grants = self.qualified.lock().unwrap();
        for case in [Case::Ocean, Case::Shared, Case::Long] {
            if case.artifact() != plan.artifact || (case == Case::Long && a.end != 12) {
                continue;
            }
            let key = Check::new(case, a.end, &a.peer, &b.peer, a.pool, b.pool, 0).grant();
            ensure(grants.contains(&key), "pair needs numerical qualification")?;
        }
        Ok(())
    }
    pub(super) fn run_check(
        &self,
        mut p: Pipe,
        t: Check,
        initiator: bool,
    ) -> Result<Qualification> {
        let first = self.id == t.first;
        let peer = if first { &t.last } else { &t.first };
        let artifact = t.case.artifact();
        let o = order(t.left, t.right)?;
        ensure(
            t.first != t.last
                && *peer == p.peer
                && (first || self.id == t.last)
                && self.pool == if first { t.left } else { t.right }
                && self.permits(artifact, peer),
            "qualification policy",
        )?;
        ensure(
            t.request > 0
                && (1..24).contains(&t.cut)
                && (t.case != Case::Long || t.cut == 12)
                && p.binding == t.key()
                && t.key()
                    == Check::new(t.case, t.cut, &t.first, &t.last, t.left, t.right, t.request)
                        .key(),
            "qualification binding",
        )?;
        let guard = self.reserve()?;
        self.contact(peer)?;
        self.resolve(artifact, peer)?;
        if !initiator {
            let mut last = self.last.lock().unwrap();
            let old = last.entry(peer.clone()).or_default();
            ensure(t.request > *old, "qualification replay")?;
            *old = t.request;
        }
        self.qualified.lock().unwrap().remove(&t.grant());
        if initiator {
            p.expect_ok()?
        } else {
            p.send(Msg::Ok)?
        }
        let (begin, end) = if first { (0, t.cut) } else { (t.cut, 24) };
        let (mut device, _) = self.load_model(artifact, peer, self.pool, begin, end)?;
        let (mut cpu, _) = self.load_model(artifact, peer, Pool::Cpu, 0, end)?;
        let gold: serde_json::Value = serde_json::from_str(GOLD)?;
        let g = &gold[t.case.name()];
        let prompt: Vec<i32> = serde_json::from_value(g["prompt_ids"].clone())?;
        let targets: Vec<i32> = serde_json::from_value(g["generated_ids"].clone())?;
        let suffix = cpu.tokenize(SUFFIX)?;
        let mut inputs = prompt.clone();
        inputs.extend_from_slice(&targets);
        inputs.extend_from_slice(&suffix[..suffix.len() - 1]);
        let mut e = Evidence {
            min_top5: 1.,
            ..Default::default()
        };
        while e.positions < inputs.len() {
            self.contact(peer)?;
            self.resolve(artifact, peer)?;
            let pos = e.positions;
            let n = if pos < prompt.len() {
                (prompt.len() - pos).min(512)
            } else {
                1
            };
            let batch = &inputs[pos..pos + n];
            if first {
                let Output::Rows(actual) = device.tokens(batch)? else {
                    return Err("no boundary".into());
                };
                let Output::Rows(expected) = cpu.tokens(batch)? else {
                    return Err("no reference".into());
                };
                e.hidden(&expected, &actual)?;
                p.put_rows(pos, &actual)?;
                p.expect_ok()?;
            } else {
                let v = p.get_rows(pos, n)?;
                let actual = device.scores(ScoreInput::Rows(&v))?;
                let expected = cpu.scores(ScoreInput::Tokens(batch))?;
                let label = (pos + n).checked_sub(prompt.len()).map(|i| {
                    if i < targets.len() {
                        (targets[i], false)
                    } else {
                        (suffix[i - targets.len()], true)
                    }
                });
                e.scores(&expected, &actual, label)?;
                p.send(Msg::Ok)?;
            }
            e.positions += n;
            e.calls += 1;
        }
        device.shutdown()?;
        cpu.shutdown()?;
        if !first {
            e.trajectory = e.trajectory.abs() / e.targets as f64;
            e.heldout = e.heldout.abs() / e.suffix as f64;
            e.mean_top5 /= e.calls as f64;
        }
        p.send(Msg::Evidence(e.clone()))?;
        let Msg::Evidence(remote) = p.recv()? else {
            return Err("missing evidence".into());
        };
        ensure(
            remote.positions == e.positions && remote.calls == e.calls,
            "incomplete comparison",
        )?;
        let (mut head, boundary) = if first { (remote, e) } else { (e, remote) };
        head.boundary = boundary.boundary;
        head.relative = boundary.relative;
        ensure(
            head.targets == targets.len()
                && head.suffix == suffix.len()
                && head.different_ids <= head.targets
                && (0.0..=1.0).contains(&head.mean_top5)
                && (0.0..=head.mean_top5).contains(&head.min_top5)
                && [
                    head.boundary,
                    head.relative,
                    head.logit,
                    head.trajectory,
                    head.heldout,
                ]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.),
            "invalid evidence",
        )?;
        let accepted = head.accepted(o, t.case)?;
        self.contact(peer)?;
        self.resolve(artifact, peer)?;
        if accepted {
            self.qualified.lock().unwrap().insert(t.grant());
        }
        drop(guard);
        if initiator {
            p.expect_ok()?
        } else {
            p.send(Msg::Ok)?
        }
        Ok(Qualification {
            case: t.case,
            cut: t.cut,
            order: o.into(),
            accepted,
            activation_bytes: head.positions * WIDTH * 4,
            metrics: head,
        })
    }
}
