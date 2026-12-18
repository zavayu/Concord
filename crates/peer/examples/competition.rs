//! Matched desktop CPU and Vulkan competition. No peer identities in output.
use concord_peer::*;
use serde_json::json;
use std::time::{Duration, Instant};
const PROMPT: &str = "Write a paragraph about the ocean and its wildlife.";

fn main() -> Result<()> {
    let cpu = Peer::start(vec![Artifact::Qwen], true)?;
    let gpu = Peer::start_on(Pool::Vulkan, vec![Artifact::Qwen], true)?;
    for (a, b) in [(&cpu, &gpu), (&gpu, &cpu)] {
        a.enroll(b.contact(), b.id())?;
        a.reconcile(&["models".into()])?;
        a.retain_for(Duration::from_secs(120));
    }
    let mut seed = 91758u64;
    let mut references = std::collections::HashMap::new();
    for warm in [false, true] {
        let sched = Scheduler::default();
        let reset = || -> Result<()> {
            cpu.evict_idle();
            gpu.evict_idle();
            if warm {
                for owner in [&cpu, &gpu] {
                    cpu.generate(
                        Artifact::Qwen,
                        vec![owner.span(0, 24)],
                        PROMPT,
                        1,
                        |_, _| Ok(()),
                    )?;
                }
            }
            Ok(())
        };
        reset()?;
        for round in 0..if warm { 10 } else { 3 } {
            let mut arms = vec!["cpu", "gpu", "auto"];
            if !warm {
                arms.extend(["cv", "vc"]);
            }
            for i in (1..arms.len()).rev() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                arms.swap(i, (seed >> 32) as usize % (i + 1));
            }
            for arm in arms {
                if !warm {
                    reset()?;
                }
                let mut ids = Vec::new();
                let emit = |id, _: &[u8]| {
                    ids.push(id);
                    Ok(())
                };
                let mut selected = arm;
                let mut costs = json!(null);
                let mut cut = None;
                let start = Instant::now();
                let r = if arm == "auto" {
                    let out = sched.generate(
                        &cpu,
                        AutoRequest {
                            artifact: Artifact::Qwen,
                            prompt: PROMPT,
                            limit: 32,
                            session: warm.then_some(1),
                        },
                        &QueueOptions::until(Instant::now() + Duration::from_secs(60)),
                        emit,
                    )?;
                    let best = out.decision.winner.unwrap();
                    assert!(
                        out.decision.candidates > 2
                            && !out.decision.truncated
                            && out.fallbacks == 0
                    );
                    let first = &best.stages[0];
                    selected = match best.mode {
                        Mode::Local => "cpu",
                        Mode::Remote => "gpu",
                        Mode::Partitioned => {
                            cut = Some(first.end);
                            if first.peer == cpu.id() { "cv" } else { "vc" }
                        }
                    };
                    costs = json!({"plan":out.planning_us,"phases":out.phases,"remote_adjustment_us":best.remote_adjustment_us,"prediction":best.total_us,"error":out.prediction_error_us,"candidates":out.decision.candidates,"calibrated":best.calibrated_stages,"network":best.network_us});
                    out.actual
                } else {
                    let stages = match arm {
                        "cpu" => vec![cpu.span(0, 24)],
                        "gpu" => vec![gpu.span(0, 24)],
                        "cv" => vec![cpu.span(0, 12), gpu.span(12, 24)],
                        _ => vec![gpu.span(0, 12), cpu.span(12, 24)],
                    };
                    if stages.len() == 2 {
                        cut = Some(12);
                    }
                    cpu.generate(Artifact::Qwen, stages, PROMPT, 32, emit)?
                };
                let wall = start.elapsed().as_micros();
                let reference = references
                    .entry((selected, cut))
                    .or_insert_with(|| ids.clone());
                assert_eq!(&ids, reference);
                assert_eq!((r.prompt_tokens, r.generated), (39, 32));
                assert!(r.stages.iter().all(|s| s.reused == warm));
                println!(
                    "{}",
                    json!({"warm":warm,"round":round,"arm":arm,"selected":selected,"cut":cut,"wall":wall,"costs":costs,"report":r})
                );
            }
        }
    }
    Ok(())
}
