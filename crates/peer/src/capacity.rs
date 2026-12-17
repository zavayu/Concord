//! Fixed M4 trial with independently launched endpoints. Never grants general execution.
use super::*;
use concord_runtime::ScoreInput;
use qualification::Evidence;
use serde_json::{Value, json};

const REFERENCE: &str = include_str!("../../../fixtures/m4-capacity-reference.json");
const GATES: &str = include_str!("../../../fixtures/m4-capacity-gates.json");
const PIN: &str = include_str!("../../../fixtures/m4-capacity.json");
const MODEL: Model = Model::Qwen32;
const GEOMETRY: concord_runtime::Geometry = MODEL.geometry();

pub fn verified_capacity_model() -> Result<std::fs::File> {
    let pin: serde_json::Value = serde_json::from_str(PIN)?;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen32.gguf");
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(1);
    }
    let mut f = opts.open(&path)?;
    if !path.symlink_metadata()?.is_file() || pin["bytes"] != f.metadata()?.len() {
        return Err("unexpected model file".into());
    }
    let mut hash = Sha256::new();
    std::io::copy(&mut f, &mut hash)?;
    if pin["sha256"] != format!("{:x}", hash.finalize()) {
        return Err("wrong model digest".into());
    }
    Ok(f)
}

fn ids(gold: &Value, key: &str, n: usize) -> Result<Vec<i32>> {
    let v: Vec<i32> = serde_json::from_value(gold[key].clone())?;
    ensure(
        v.len() == n && v.iter().all(|&id| (0..GEOMETRY.vocab as i32).contains(&id)),
        "capacity fixture",
    )?;
    Ok(v)
}

// Windows fresh checkouts can use CRLF while the originating worktree contains
// mixed line endings. Preserve all other bytes, including numerical literals.
fn manifest_binding(cut: u64, files: [&str; 3]) -> String {
    let normalized = files.map(|s| s.replace("\r\n", "\n"));
    hash(&serde_json::to_vec(&("capacity-v2", cut, normalized)).unwrap())
}
pub(super) fn binding(local: bool) -> String {
    manifest_binding(if local { 27 } else { 22 }, [REFERENCE, GATES, PIN])
}
// Every selected cut is present in the pinned full graph. No interpolation.
#[derive(Clone, Copy, Debug)]
struct Middle {
    first: u64,
    device: Device,
}
const CONTROL: Middle = Middle {
    first: 24,
    device: Device::Cpu,
};
const CUDA_STARTS: [u64; 3] = [19, 22, 24];

fn middle_rows(
    worker: &mut Session,
    pipe: &mut Pipe,
    first: u64,
    pos: usize,
    ids: &[i32],
) -> Result<Vec<f32>> {
    let out = if first == 0 {
        worker.tokens(ids)?
    } else {
        let rows = pipe.receive_rows(pos, ids.len(), MODEL)?;
        worker.rows(&rows)?
    };
    let Output::Rows(v) = out else {
        return Err("expected residual".into());
    };
    Ok(v)
}
fn prefix_rows(worker: &mut Session, ids: &[i32]) -> Result<Vec<f32>> {
    let Output::Rows(v) = worker.tokens(ids)? else {
        return Err("expected prefix rows".into());
    };
    ensure(
        v.len() == ids.len() * GEOMETRY.width,
        "invalid prefix shape",
    )?;
    Ok(v)
}
impl Peer {
    fn capacity_preflight(&self, pin: &str, expected: &str) -> Result<()> {
        let mut p = self.node.dial(pin)?;
        p.binding = expected.into();
        p.send(Msg::CapacityHello)?;
        match p.recv() {
            Ok(Msg::Ok) => Ok(()),
            Ok(Msg::CapacityMismatch) => {
                Err("32B manifests or test mode differ. Update both helpers.".into())
            }
            Ok(_) => Err("unexpected capacity preflight response".into()),
            Err(e) => Err(format!("32B preflight failed. Check both helper revisions: {e}").into()),
        }
    }
    // Both processes must start the same fixed test locally. An incoming connection
    // cannot choose a model, allocate a worker, or supply a prompt.
    fn capacity_link(&self, pin: &str, head: bool, binding: String) -> Result<Pipe> {
        let timeout = Duration::from_secs(300);
        if !head {
            let (tx, rx) = mpsc::sync_channel(1);
            *self.node.pending.lock().unwrap() = Some(Pending {
                capacity: true,
                from: pin.into(),
                binding,
                tx,
            });
            return Ok(rx.recv_timeout(timeout)?);
        }
        let start = Instant::now();
        loop {
            let mut p = self.node.dial(pin)?;
            p.binding = binding.clone();
            p.send(Msg::CapacityLink)?;
            match p.recv()? {
                Msg::Ok => return Ok(p),
                Msg::CapacityWaiting if start.elapsed() < timeout => {
                    thread::sleep(Duration::from_secs(1))
                }
                Msg::CapacityWaiting => {
                    return Err("capacity prefix did not finish loading in time".into());
                }
                Msg::CapacityMismatch => return Err("capacity plan mismatch".into()),
                _ => return Err("unexpected capacity link response".into()),
            }
        }
    }
    pub fn capacity_probe(&self, pin: &str, head: bool) -> Result<Value> {
        let _slot = self.node.reserve()?;
        let remote = self.node.contact(pin)?;
        let local = self.addr.ip().is_loopback();
        ensure(
            self.id() != pin
                && local == remote.addr.ip().is_loopback()
                && self.node.models.is_empty(),
            "isolated capacity peers required",
        )?;
        self.capacity_preflight(pin, &binding(local))?;
        eprintln!("32B manifests match. Checking the pinned model.");
        let _guard = verified_capacity_model()?;
        self.run_capacity(pin, head, local, None)
    }

    /// Test the laptop CPU first, then replace the middle span with CUDA.
    /// Neither the desktop nor the laptop accepts arbitrary remote plans.
    pub fn hybrid_probe(
        &self,
        pin: &str,
        head: bool,
        mut record: impl FnMut(&Value) -> Result<()>,
    ) -> Result<()> {
        let _slot = self.node.reserve()?;
        let local = self.addr.ip().is_loopback();
        ensure(
            self.id() != pin
                && local == self.node.contact(pin)?.addr.ip().is_loopback()
                && self.node.models.is_empty()
                && self.node.pool == if head { Pool::Vulkan } else { Pool::Cpu },
            "isolated hybrid peers required",
        )?;
        self.capacity_preflight(pin, &binding(local))?;
        eprintln!("32B manifests match. Checking the pinned model.");
        let _guard = verified_capacity_model()?;
        let control = self.run_capacity(pin, head, local, Some(CONTROL))?;
        record(&control)?;
        if !local {
            for first in CUDA_STARTS {
                let report = self.run_capacity(
                    pin,
                    head,
                    local,
                    Some(Middle {
                        first,
                        device: Device::Cuda,
                    }),
                )?;
                record(&report)?;
                if report["accepted"] == true {
                    return Ok(());
                }
            }
        }
        ensure(
            control["accepted"] == true,
            "no qualified three-stage route",
        )
    }

    fn run_capacity(
        &self,
        pin: &str,
        head: bool,
        local: bool,
        middle: Option<Middle>,
    ) -> Result<Value> {
        let first = middle.map_or(0, |m| m.first);
        let cut = if local || first > 0 { 27 } else { 22 };
        let (left, left_cap, right_cap) = match middle {
            Some(m) => (m.device, 3072u64, 11776u64),
            None if local => (Device::Cpu, 10240, 11776),
            None => (Device::Cuda, 7328, 13200),
        };
        if first == 0 {
            ensure(
                self.node.pool
                    == if head {
                        Pool::Vulkan
                    } else if local {
                        Pool::Cpu
                    } else {
                        Pool::Cuda
                    },
                "wrong capacity role",
            )?;
        }
        let (device, begin, end, budget, other_cap) = if head {
            (Device::Vulkan, cut, 64, right_cap, left_cap << 20)
        } else {
            (left, first, cut, left_cap, right_cap << 20)
        };
        let binding = if first == 0 {
            binding(local)
        } else {
            hash(format!("hybrid-v1/{}/{first}/{cut}/{left:?}", binding(local)).as_bytes())
        };
        eprintln!("Loading {device:?} layers {begin}..{end}");
        let gold: Value = serde_json::from_str(REFERENCE)?;
        let calibration: Value = serde_json::from_str(GATES)?;
        ensure(
            ["prompt", "targets", "held", "cuts"]
                .iter()
                .all(|&k| gold[k] == calibration[k]),
            "capacity trajectory changed",
        )?;
        let prompt = ids(&gold, "prompt", 39)?;
        let targets = ids(&gold, "targets", 32)?;
        let suffix = ids(&gold, "held", 9)?;
        let cuts = gold["cuts"].as_array().ok_or("reference cuts")?;
        let index = cuts
            .iter()
            .position(|c| c == cut)
            .ok_or("missing boundary")?;
        let reference = if head {
            let data = std::fs::read("private/capacity/reference.bin")?;
            ensure(
                hash(&data) == gold["reference_sha256"]
                    && data.len()
                        == 4 * (41 * GEOMETRY.vocab as usize + 79 * GEOMETRY.width * cuts.len()),
                "capacity reference digest or length",
            )?;
            bytemuck::pod_collect_to_vec::<u8, f32>(&data)
        } else {
            vec![]
        };
        let mut worker = Session::worker_for(device)?;
        // Derive both claims from the local pinned GGUF before loading either span here.
        let weights = worker.inspect(MODEL, begin, end)?;
        let partner_weights = if head {
            worker.inspect(MODEL, first, cut)?
        } else {
            worker.inspect(MODEL, cut, 64)?
        };
        worker.timeout = Duration::from_secs(240);
        worker.set_budget(budget << 20)?;
        let start = Instant::now();
        let estimate = worker.load(MODEL, begin, end)?;
        let load_us = start.elapsed().as_micros() as u64;
        let allocations = worker.allocations()?;
        ensure(
            (weights..=weights + (1 << 20)).contains(&allocations[0]) && allocations[2] > 0,
            "invalid local weights",
        )?;
        let mut prefix = None;
        let mut prefix_report = Value::Null;
        let mut prefix_evidence = Evidence::capacity();
        let prefix_index = if first > 0 {
            cuts.iter()
                .position(|x| x == first)
                .ok_or("missing prefix reference")?
        } else {
            0
        };
        if head && first > 0 {
            let mut cpu = Session::worker()?;
            cpu.timeout = Duration::from_secs(240);
            cpu.set_budget(8192 << 20)?;
            let expected = cpu.inspect(MODEL, 0, first)?;
            let start = Instant::now();
            let estimate = cpu.load(MODEL, 0, first)?;
            let load_us = start.elapsed().as_micros();
            let actual = cpu.allocations()?;
            ensure(
                (expected..=expected + (1 << 20)).contains(&actual[0]) && actual[2] > 0,
                "prefix allocation",
            )?;
            prefix_report = json!({"allocations":actual,"estimate":estimate,"load_us":load_us});
            prefix = Some(cpu);
        }
        if let Some(encoder) = if !head && first == 0 {
            Some(&mut worker)
        } else {
            prefix.as_mut()
        } {
            ensure(
                encoder.chat("Write a paragraph about the ocean and its wildlife.")? == prompt,
                "capacity prompt mismatch",
            )?;
        }
        eprintln!("Assigned layers loaded. Waiting for the other worker.");
        let mut p = self.capacity_link(pin, head, binding)?;
        p.send(Msg::CapacityInfo {
            allocations,
            load_us,
        })?;
        let Msg::CapacityInfo {
            allocations: other,
            load_us: other_load,
        } = p.recv()?
        else {
            return Err("missing capacity info".into());
        };
        ensure(
            other[1] == (if head { cut - first } else { 64 - cut }) * GEOMETRY.kv_bytes_per_layer
                && (partner_weights..=partner_weights + (1 << 20)).contains(&other[0])
                && other[2] > 0
                && other.iter().map(|&x| x as u128).sum::<u128>() <= other_cap as u128,
            "invalid peer allocation",
        )?;
        let mut evidence = Evidence::capacity();
        let mut offset = 0;
        let mut pos = 0;
        let mut inputs = prompt.clone();
        let mut labels = targets.clone();
        labels.extend(suffix);
        for (i, &label) in labels.iter().enumerate() {
            self.node.contact(pin)?;
            if head {
                if let Some(cpu) = prefix.as_mut() {
                    let v = prefix_rows(cpu, &inputs)?;
                    let at = offset + GEOMETRY.vocab as usize + prefix_index * v.len();
                    prefix_evidence.residual(&reference[at..at + v.len()], &v, MODEL)?;
                    p.send_rows(pos, &v, MODEL)?;
                }
                let rows = p.receive_rows(pos, inputs.len(), MODEL)?;
                let values = worker.scores(ScoreInput::Rows(&rows))?;
                let logits = &reference[offset..offset + values.len()];
                offset += values.len();
                let at = offset + index * rows.len();
                evidence.residual(&reference[at..at + rows.len()], &rows, MODEL)?;
                evidence.projection(logits, &values, Some((label, i >= targets.len())), MODEL)?;
                offset += cuts.len() * rows.len();
                p.send(Msg::Ok)?;
            } else {
                let rows = middle_rows(&mut worker, &mut p, first, pos, &inputs)?;
                p.send_rows(pos, &rows, MODEL)?;
                p.expect_ok()?;
            }
            pos += inputs.len();
            inputs = vec![label];
        }
        let accepted = if head {
            ensure(offset == reference.len(), "incomplete reference")?;
            let pass = evidence.finish_capacity(&calibration["limits"])?
                && prefix_evidence.boundary_passes(&calibration["limits"])?;
            p.send(Msg::CapacityGate(pass))?;
            pass
        } else {
            let Msg::CapacityGate(pass) = p.recv()? else {
                return Err("missing gate".into());
            };
            pass
        };
        let mut result = json!({"cut":cut,"estimate":estimate,"allocations":allocations,"load_us":load_us,"other_allocations":other,"other_load_us":other_load,"accepted":accepted,"positions":pos});
        if head {
            result["metrics"] = json!(evidence);
        }
        if first > 0 {
            result["first"] = json!(first);
            result["middle"] = json!(format!("{left:?}"));
            if head {
                result["prefix"] = prefix_report;
                result["prefix_metrics"] = prefix_evidence.boundary_report();
            }
        }
        // Repeats are restricted to the in-process desktop control (both peers
        // share one environment). Each measurement starts with empty KV state.
        let repeats =
            if local && first == 0 && std::env::var_os("CONCORD_CAPACITY_REPEAT").is_some() {
                5
            } else {
                1
            };
        let mut trials = vec![];
        if accepted {
            for _ in 0..repeats {
                worker.reset()?;
                if let Some(cpu) = prefix.as_mut() {
                    cpu.reset()?;
                }
                p.send(Msg::Ok)?;
                p.expect_ok()?;
                let start = Instant::now();
                let mut ids = vec![];
                let mut first_us = 0;
                pos = 0;
                inputs = prompt.clone();
                for i in 0..32 {
                    self.node.contact(pin)?;
                    let piece = if head {
                        if let Some(cpu) = prefix.as_mut() {
                            p.send_rows(pos, &prefix_rows(cpu, &inputs)?, MODEL)?;
                        }
                        let v = p.receive_rows(pos, inputs.len(), MODEL)?;
                        let Output::Token(id) = worker.rows(&v)? else {
                            return Err("projection".into());
                        };
                        let (_, eos) = worker.piece(id)?;
                        p.send(Msg::Done {
                            position: pos + inputs.len(),
                            result: Some(Piece {
                                id,
                                text: vec![],
                                eos,
                            }),
                        })?;
                        (id, eos)
                    } else {
                        let rows = middle_rows(&mut worker, &mut p, first, pos, &inputs)?;
                        p.send_rows(pos, &rows, MODEL)?;
                        let Msg::Done {
                            position,
                            result: Some(piece),
                        } = p.recv()?
                        else {
                            return Err("missing token".into());
                        };
                        ensure(
                            position == pos + inputs.len()
                                && (0..GEOMETRY.vocab as i32).contains(&piece.id)
                                && piece.text.is_empty(),
                            "wrong token",
                        )?;
                        (piece.id, piece.eos)
                    };
                    if i == 0 {
                        first_us = start.elapsed().as_micros();
                    }
                    ids.push(piece.0);
                    if piece.1 {
                        break;
                    }
                    pos += inputs.len();
                    inputs = vec![piece.0];
                }
                let sample =
                    json!({"ids":ids,"first_us":first_us,"elapsed_us":start.elapsed().as_micros()});
                if repeats > 1 {
                    ensure(ids == targets, "repeated control output changed")?;
                }
                trials.push(sample);
            }
            result["generation"] = trials[0].clone();
            if repeats > 1 {
                result["warm_trials"] = json!(trials);
            }
        }
        p.send(Msg::Ok)?;
        p.expect_ok()?;
        worker.shutdown()?;
        if let Some(cpu) = prefix {
            cpu.shutdown()?;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_boundaries_must_pass() -> Result<()> {
        let gates: Value = serde_json::from_str(GATES)?;
        let limits = &gates["limits"];
        let mut evidence = Evidence::capacity();
        let reference = vec![1.0f32; GEOMETRY.width];
        evidence.residual(&reference, &reference, MODEL)?;
        assert!(evidence.boundary_passes(limits)?);
        let mut bad = reference.clone();
        bad[1] = 3.;
        evidence.residual(&reference, &bad, MODEL)?;
        assert!(!evidence.boundary_passes(limits)?);
        let mut relative = Evidence::capacity();
        relative.residual(&reference, &vec![1.05f32; GEOMETRY.width], MODEL)?;
        assert!(!relative.boundary_passes(limits)?);
        Ok(())
    }

    #[test]
    fn manifest_line_endings_only() {
        let lf = [REFERENCE, GATES, PIN].map(|s| s.replace("\r\n", "\n"));
        let windows = lf.each_ref().map(|s| s.replace('\n', "\r\n"));
        for mask in 0..8 {
            let files = std::array::from_fn(|i| {
                if mask & (1 << i) == 0 {
                    lf[i].as_str()
                } else {
                    windows[i].as_str()
                }
            });
            assert_eq!(binding(false), manifest_binding(22, files));
        }
        assert_ne!(binding(false), binding(true));
        for i in 0..3 {
            let mut files = [REFERENCE, GATES, PIN];
            files[i] = "{}";
            assert_ne!(binding(false), manifest_binding(22, files));
        }
    }

    #[test]
    fn paired_preflight_and_delayed_link() -> Result<()> {
        let head = Peer::start_on(Pool::Vulkan, vec![], false)?;
        let prefix = Peer::start(vec![], false)?;
        head.enroll(prefix.contact(), prefix.id())?;
        prefix.enroll(head.contact(), head.id())?;
        let error = head
            .capacity_preflight(prefix.id(), &binding(false))
            .unwrap_err();
        assert!(error.to_string().contains("manifests"));
        head.capacity_preflight(prefix.id(), &binding(true))?;
        prefix.capacity_preflight(head.id(), &binding(true))?;
        let mut early = head.node.dial(prefix.id())?;
        early.binding = binding(true);
        early.send(Msg::CapacityLink)?;
        assert!(matches!(early.recv()?, Msg::CapacityWaiting));
        thread::scope(|scope| -> Result<()> {
            let t = scope.spawn(|| prefix.capacity_link(head.id(), false, binding(true)));
            let mut a = head.capacity_link(prefix.id(), true, binding(true))?;
            let mut b = t.join().unwrap()?;
            a.send(Msg::Ok)?;
            b.expect_ok()
        })
    }
}
