//! M4 fixed-token single-host experiment. Keep all prompt and output data in memory.
use concord_runtime::{Device, Model, Output, Session};
use serde_json::{Value, json};
use std::{
    io,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn us(t: Instant) -> u64 {
    t.elapsed().as_micros() as u64
}

fn trial(
    order: &str,
    prompt: &[i32],
    tokens: &[i32],
    cut: u64,
    max_differences: usize,
) -> io::Result<Value> {
    let mut chain = Vec::new();
    let mut starts = vec![];
    let mut loads = vec![];
    for (index, device) in order.chars().enumerate() {
        let t = Instant::now();
        let mut s = Session::worker_for(match device {
            'v' => Device::Vulkan,
            'g' => Device::Cuda,
            _ => Device::Cpu,
        })?;
        starts.push(us(t));
        let t = Instant::now();
        s.load(
            Model::Qwen,
            if index == 0 { 0 } else { cut },
            if index + 1 == order.len() { 24 } else { cut },
        )?;
        loads.push(us(t));
        chain.push(s);
    }
    let mut passes = Vec::new();
    let mut reference = None;
    for i in 0..5 {
        if i != 0 {
            for s in &mut chain {
                s.reset()?;
            }
        }
        let mut ids = Vec::new();
        let mut steps = Vec::new();
        for step in 0..tokens.len() {
            let input = if step == 0 {
                prompt
            } else {
                &tokens[step - 1..step]
            };
            let t = Instant::now();
            let out = chain[0].tokens(input)?;
            let left = us(t);
            let id = match out {
                Output::Token(id) => id,
                Output::Rows(v) => {
                    let Output::Token(id) = chain[1].rows(&v)? else {
                        panic!("missing head")
                    };
                    id
                }
            };
            steps.push([left, us(t)]);
            ids.push(id);
        }
        if let Some(prev) = &reference {
            assert_eq!(prev, &ids);
        }
        let different = ids.iter().zip(tokens).filter(|(a, b)| a != b).count();
        assert!(different <= max_differences);
        reference = Some(ids);
        passes.push(json!({"steps_us":steps,"different":different}));
    }
    for s in chain {
        s.shutdown()?;
    }
    Ok(
        json!({"order":order,"cut":if order.len()==2 {Some(cut)} else {None},"start_us":starts,"load_us":loads,"passes":passes}),
    )
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !args.is_empty() && args != ["--cuda"] {
        return Err(io::Error::other("usage: desktop [--cuda]"));
    }
    let gold: Value = serde_json::from_str(if cfg!(windows) {
        include_str!("../../../fixtures/windows.json")
    } else {
        include_str!("../../../fixtures/linux.json")
    })?;
    let prompt: Vec<i32> = serde_json::from_value(gold["ocean"]["prompt_ids"].clone())?;
    let tokens: Vec<i32> = serde_json::from_value(gold["ocean"]["generated_ids"].clone())?;
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .subsec_nanos() as u64;
    let mut runs = vec![];
    for _ in 0..3 {
        let mut cases = if args.is_empty() {
            ["c", "v", "cv", "vc", "vv"]
        } else {
            ["c", "g", "cg", "gc", "gg"]
        };
        for i in (1..cases.len()).rev() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            cases.swap(i, (seed >> 32) as usize % (i + 1));
        }
        for order in cases {
            let cut = if !args.is_empty() && order.len() == 2 {
                let profile: Value =
                    serde_json::from_str(include_str!("../../../fixtures/m4-cuda-rejected.json"))?;
                let rejected = profile["orders"]["qwen"][order]
                    .as_array()
                    .ok_or_else(|| io::Error::other("missing CUDA qualification profile"))?;
                (1u64..24)
                    .filter(|cut| !rejected.iter().any(|v| *v == *cut))
                    .min_by_key(|cut| cut.abs_diff(12))
                    .ok_or_else(|| io::Error::other("no qualified CUDA cut"))?
            } else {
                12
            };
            eprintln!("testing {order} cut {cut}");
            runs.push(trial(
                order,
                &prompt,
                &tokens,
                cut,
                if args.is_empty() { 4 } else { 3 },
            )?);
        }
    }
    println!("{}", json!({"runs":runs}));
    Ok(())
}
