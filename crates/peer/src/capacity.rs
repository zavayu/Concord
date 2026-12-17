//! Fixed M4 trial with independently launched endpoints. Never grants general execution.
use super::*;
use concord_runtime::ScoreInput;
use qualification::Evidence;
use serde_json::{Value, json};

const REFERENCE: &str = include_str!("../../../fixtures/m4-capacity-reference.json");
const GATES: &str = include_str!("../../../fixtures/m4-capacity-gates.json");
const MODEL: Model = Model::Qwen32;
const GEOMETRY: concord_runtime::Geometry = MODEL.geometry();

pub fn verified_capacity_model() -> Result<std::fs::File> {
    let pin: serde_json::Value =
        serde_json::from_str(include_str!("../../../fixtures/m4-capacity.json"))?;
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

impl Peer {
    // Both processes must start the same fixed test locally. An incoming connection
    // cannot choose a model, allocate a worker, or supply a prompt.
    fn capacity_link(&self, pin: &str, head: bool, binding: String) -> Result<Pipe> {
        let timeout = Duration::from_secs(300);
        if !head {
            let (tx, rx) = mpsc::sync_channel(1);
            *self.node.pending.lock().unwrap() = Some(Pending {
                from: pin.into(),
                binding,
                tx,
            });
            return Ok(rx.recv_timeout(timeout)?);
        }
        let start = Instant::now();
        loop {
            let attempt = (|| -> Result<Pipe> {
                let mut p = self.node.dial(pin)?;
                p.binding = binding.clone();
                p.send(Msg::Link)?;
                p.expect_ok()?;
                Ok(p)
            })();
            match attempt {
                Err(_) if start.elapsed() < timeout => thread::sleep(Duration::from_secs(1)),
                result => return result,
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
        let cut = if local { 27 } else { 22 };
        let (device, begin, end, budget) = match (head, local, self.node.pool) {
            (true, _, Pool::Vulkan) => (Device::Vulkan, cut, 64, if local { 11776 } else { 13200 }),
            (false, true, Pool::Cpu) => (Device::Cpu, 0, cut, 10240),
            (false, false, Pool::Cuda) => (Device::Cuda, 0, cut, 7328),
            _ => return Err("wrong capacity role".into()),
        };
        let _guard = verified_capacity_model()?;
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
            worker.inspect(MODEL, 0, cut)?
        } else {
            worker.inspect(MODEL, cut, 64)?
        };
        let other_cap = match (head, local) {
            (true, true) => 10240u64,
            (false, true) => 11776,
            (true, false) => 7328,
            (false, false) => 13200,
        } << 20;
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
        if !head {
            ensure(
                worker.chat("Write a paragraph about the ocean and its wildlife.")? == prompt,
                "capacity prompt mismatch",
            )?;
        }
        let binding = hash(
            format!(
                "capacity-v1/{cut}/{REFERENCE}/{GATES}/{}",
                include_str!("../../../fixtures/m4-capacity.json")
            )
            .as_bytes(),
        );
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
            other[1] == (if head { cut } else { 64 - cut }) * GEOMETRY.kv_bytes_per_layer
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
                let Output::Rows(rows) = worker.tokens(&inputs)? else {
                    return Err("expected residual".into());
                };
                p.send_rows(pos, &rows, MODEL)?;
                p.expect_ok()?;
            }
            pos += inputs.len();
            inputs = vec![label];
        }
        let accepted = if head {
            ensure(offset == reference.len(), "incomplete reference")?;
            let pass = evidence.finish_capacity(&calibration["limits"])?;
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
        if accepted {
            worker.reset()?;
            p.send(Msg::Ok)?;
            p.expect_ok()?;
            let start = Instant::now();
            let mut ids = vec![];
            let mut first = 0;
            pos = 0;
            inputs = prompt;
            for i in 0..32 {
                self.node.contact(pin)?;
                let piece = if head {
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
                    let Output::Rows(rows) = worker.tokens(&inputs)? else {
                        return Err("residual".into());
                    };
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
                    first = start.elapsed().as_micros();
                }
                ids.push(piece.0);
                if piece.1 {
                    break;
                }
                pos += inputs.len();
                inputs = vec![piece.0];
            }
            result["generation"] =
                json!({"ids":ids,"first_us":first,"elapsed_us":start.elapsed().as_micros()});
        }
        p.send(Msg::Ok)?;
        p.expect_ok()?;
        worker.shutdown()?;
        Ok(result)
    }
}
