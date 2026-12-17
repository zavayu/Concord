//! Local, opt-in M4 capacity probe. This grants no peer execution rights.
use concord_peer::{Peer, Pool, Result};
use concord_runtime::{Device, Model, Output, Session};
use serde_json::json;
use sha2::{Digest, Sha256};

const MODEL: Model = Model::Qwen32;
const MIB: u64 = 1 << 20;
const LAYERS: u64 = MODEL.geometry().layers;
const KV: u64 = MODEL.geometry().kv_bytes_per_layer;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [mode, cap, start] = args.as_slice()
        && mode == "vulkan-prefix"
    {
        return screen(cap.parse::<u32>()? as u64 * MIB, start.parse()?);
    }
    if let [mode, cap] = args.as_slice()
        && mode == "vulkan-prefix"
    {
        return screen(cap.parse::<u32>()? as u64 * MIB, 40);
    }
    let (run, cpu, gpu) = match args.as_slice() {
        [mode, a, b] if mode == "inspect" || mode == "desktop" => (
            mode == "desktop",
            a.parse::<u32>()? as u64 * MIB,
            b.parse::<u32>()? as u64 * MIB,
        ),
        _ => return Err("usage: capacity inspect|desktop PREFIX_MiB HEAD_MiB".into()),
    };
    if run && (cpu, gpu) != (10240 * MIB, 11776 * MIB) {
        return Err("desktop control requires the testbed budgets 10240 11776".into());
    }
    if !run {
        inspect(cpu, gpu)?;
        return Ok(());
    }
    control()
}
fn inspect(cpu: u64, gpu: u64) -> Result<()> {
    let _guard = concord_peer::verified_capacity_model()?;
    let mut left = Session::worker()?;
    let total = left.inspect(MODEL, 0, LAYERS)?;
    let mut weights = vec![];
    for i in 0..LAYERS {
        weights.push(left.inspect(MODEL, i, i + 1)?);
    }
    if weights.iter().sum::<u64>() != total {
        return Err("non-additive ownership".into());
    }
    let mut prefix = 0;
    let mut cuts = vec![];
    for cut in 1..LAYERS {
        prefix += weights[cut as usize - 1];
        let a = prefix + cut * KV + 512 * MIB;
        let b = total - prefix + (LAYERS - cut) * KV + 512 * MIB;
        if a <= cpu && b <= gpu {
            cuts.push((cut, a, b));
        }
    }
    println!(
        "{}",
        json!({"weights":weights,"total":total,"kv":LAYERS*KV,"budgets":[cpu,gpu],"candidates":cuts})
    );
    left.shutdown()?;
    Ok(())
}
fn control() -> Result<()> {
    let desktop = Peer::start_on(Pool::Vulkan, vec![], false)?;
    let prefix = Peer::start_on(Pool::Cpu, vec![], false)?;
    desktop.enroll(prefix.contact(), prefix.id())?;
    prefix.enroll(desktop.contact(), desktop.id())?;
    let (a, b) = std::thread::scope(|scope| -> Result<_> {
        let task = scope.spawn(|| prefix.capacity_probe(desktop.id(), false));
        let a = desktop.capacity_probe(prefix.id(), true)?;
        let b = task.join().map_err(|_| "prefix worker panicked")??;
        Ok((a, b))
    })?;
    println!("{}", json!({"head":a,"prefix":b}));
    if a["accepted"] != true
        || b["accepted"] != true
        || a["generation"]["ids"] != b["generation"]["ids"]
    {
        return Err("32B control rejected".into());
    }
    Ok(())
}

// A failing boundary excludes this prefix independent of the subsequent CUDA head.
// A passing boundary never grants permission for generation.
fn screen(cap: u64, start: u64) -> Result<()> {
    let _guard = concord_peer::verified_capacity_model()?;
    let gold: serde_json::Value =
        serde_json::from_str(include_str!("../../../fixtures/m4-capacity-reference.json"))?;
    let gates: serde_json::Value =
        serde_json::from_str(include_str!("../../../fixtures/m4-capacity-gates.json"))?;
    let data = std::fs::read("private/capacity/reference.bin")?;
    if format!("{:x}", Sha256::digest(&data)) != gold["reference_sha256"] {
        return Err("reference digest".into());
    }
    let reference: Vec<f32> = bytemuck::pod_collect_to_vec(&data);
    let cuts: Vec<u64> = serde_json::from_value(gold["cuts"].clone())?;
    let prompt: Vec<i32> = serde_json::from_value(gold["prompt"].clone())?;
    let width = MODEL.geometry().width;
    let n = prompt.len() * width;
    let limits = &gates["limits"];
    for (i, &cut) in cuts.iter().enumerate().filter(|(_, c)| **c >= start) {
        let mut w = Session::worker_for(Device::Vulkan)?;
        let estimate = w.inspect(MODEL, 0, cut)? + cut * KV + 512 * MIB;
        let head = w.inspect(MODEL, cut, LAYERS)? + (LAYERS - cut) * KV + 512 * MIB;
        if estimate > cap || head > 8192 * MIB {
            println!(
                "{}",
                json!({"cut":cut,"budget":cap,"estimate":estimate,"head":head,"skipped":true})
            );
            w.shutdown()?;
            continue;
        }
        w.set_budget(cap)?;
        if w.load(MODEL, 0, cut)? != estimate {
            return Err("estimate mismatch".into());
        }
        let Output::Rows(rows) = w.tokens(&prompt)? else {
            return Err("expected boundary".into());
        };
        if rows.len() != n {
            return Err("wrong shape".into());
        }
        let at = MODEL.geometry().vocab as usize + i * n;
        let mut absolute = 0_f64;
        let mut relative = 0_f64;
        let mut worst_row = 0;
        for (row, (a, b)) in reference[at..at + n]
            .chunks_exact(width)
            .zip(rows.chunks_exact(width))
            .enumerate()
        {
            let mut d2 = 0.;
            let mut norm = 0.;
            for (&x, &y) in a.iter().zip(b) {
                let d = (x as f64 - y as f64).abs();
                if d > absolute {
                    absolute = d;
                    worst_row = row;
                }
                norm += (x as f64).powi(2);
                d2 += d * d;
            }
            if norm <= 0. || !d2.is_finite() {
                return Err("invalid residual".into());
            }
            relative = relative.max((d2 / norm).sqrt());
        }
        let pass = absolute <= limits["boundary"].as_f64().unwrap()
            && relative <= limits["relative"].as_f64().unwrap();
        println!(
            "{}",
            json!({"cut":cut,"budget":cap,"estimate":estimate,"head":head,"allocations":w.allocations()?,"positions":prompt.len(),"boundary":absolute,"relative":relative,"worst_row":worst_row,"prefill_passed":pass})
        );
        w.shutdown()?;
    }
    Ok(())
}
