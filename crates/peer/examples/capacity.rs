//! Local, opt-in M4 capacity probe. This grants no peer execution rights.
use concord_peer::{Peer, Pool, Result};
use concord_runtime::{Model, Session};
use serde_json::json;

const MODEL: Model = Model::Qwen32;
const MIB: u64 = 1 << 20;
const LAYERS: u64 = MODEL.geometry().layers;
const KV: u64 = MODEL.geometry().kv_bytes_per_layer;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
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
