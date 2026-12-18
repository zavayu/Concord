//! Matched loopback controls. No prompt, endpoints, pins or generated tokens in reports.
use concord_peer::*;
use serde_json::json;
use std::time::{Duration, Instant};

const PROMPT: &str = "Write a paragraph about the ocean and its wildlife.";
fn pair(a: &Peer, b: &Peer) -> Result<()> {
    a.enroll(b.contact(), b.id())?;
    b.enroll(a.contact(), a.id())
}
fn budget(peer: &Peer, cap: u64) -> Result<()> {
    let mut limits = Limits::default();
    limits.host.cap = cap << 20;
    peer.configure_limits(limits)
}
fn main() -> Result<()> {
    let session = std::env::args().skip(1).any(|a| a == "--session");
    let a = Peer::start(vec![Artifact::Qwen], true)?;
    let b = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &b)?;
    let peers = [&a, &b];
    for p in peers {
        p.reconcile(&["models".into()])?;
        p.retain_for(Duration::from_secs(120));
    }
    let mut reference = Vec::new();
    let mut rng = 123456789u64;
    for (case, caps, expected, manual) in [
        ("local", [1024, 64], Mode::Local, vec![a.span(0, 24)]),
        ("remote", [64, 1024], Mode::Remote, vec![b.span(0, 24)]),
        (
            "split",
            [420, 420],
            Mode::Partitioned,
            vec![a.span(0, 12), b.span(12, 24)],
        ),
    ] {
        budget(&a, caps[0])?;
        budget(&b, caps[1])?;
        for p in peers {
            p.evict_idle()
        }
        for warm in [false, true] {
            if session && !warm {
                continue;
            }
            let mut order = [false, true];
            let trials = if warm { 10 } else { 3 };
            let sched = Scheduler::default();
            for round in 0..trials {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                if rng >> 63 == 1 {
                    order.reverse()
                }
                for automatic in order {
                    if session && !automatic {
                        continue;
                    }
                    if !session {
                        for p in peers {
                            p.evict_idle()
                        }
                    }
                    let run = || -> Result<(Report, Vec<i32>, serde_json::Value)> {
                        let mut ids = Vec::new();
                        let emit = |id, _piece: &[u8]| {
                            ids.push(id);
                            Ok(())
                        };
                        if automatic {
                            let out = sched.generate(
                                &a,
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
                            assert_eq!(best.mode, expected);
                            let costs = json!({"planning_us":out.planning_us,"phases":out.phases,"remote_adjustment_us":best.remote_adjustment_us,"predicted_us":best.total_us,"error_us":out.prediction_error_us,
                            "startup_us":best.startup_us,"prefill_us":best.prefill_us,"decode_us":best.decode_us,"network_us":best.network_us,
                            "calibrated":best.calibrated_stages,"visited":out.decision.visited,"candidates":out.decision.candidates,
                            "truncated":out.decision.truncated,"fallbacks":out.fallbacks,"origin_first":best.stages[0].peer==a.id()});
                            Ok((out.actual, ids, costs))
                        } else {
                            let report =
                                a.generate(Artifact::Qwen, manual.clone(), PROMPT, 32, emit)?;
                            Ok((report, ids, serde_json::Value::Null))
                        }
                    };
                    if warm && (!session || round == 0) {
                        run()?;
                    }
                    let start = Instant::now();
                    let (r, ids, costs) = run()?;
                    let wall = start.elapsed().as_micros();
                    if reference.is_empty() {
                        reference = ids.clone()
                    }
                    assert_eq!(ids, reference);
                    assert_eq!((r.prompt_tokens, r.generated), (39, 32));
                    assert!(r.stages.iter().all(|s| s.reused == warm));
                    println!(
                        "{}",
                        json!({"case":case,"warm":warm,"automatic":automatic,"round":round,
                        "wall_us":wall,"costs":costs,"report":r})
                    );
                }
            }
        }
    }
    Ok(())
}
