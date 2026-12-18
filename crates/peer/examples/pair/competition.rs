//! Fixed trials only. A phase message transfers the turn, never a command or path.
use super::*;
use concord_peer::{AutoRequest, QueueOptions, Scheduler};
use serde_json::Value;
const PROMPT: &str = "Write a paragraph about the ocean and its wildlife.";

fn turn(peer: &Peer, id: &str, send: bool, phase: u8) -> Result<()> {
    if send {
        return peer.send_trial(
            id,
            Trial {
                cuts: [phase, 0],
                outputs: [[0; 32]; 2],
                elapsed_us: [0; 2],
            },
        );
    }
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(480) {
        if let Some(trial) = peer.take_trial(id) {
            if trial.cuts != [phase, 0] {
                return Err("incorrect trial phase".into());
            }
            return Ok(());
        }
        thread::sleep(Duration::from_millis(100));
    }
    Err("partner did not complete phase".into())
}

pub(super) fn run(
    peer: &Peer,
    id: &str,
    desktop: bool,
    smoke: bool,
    pools: [Pool; 2],
    profile: Value,
    recheck: bool,
) -> Result<()> {
    let role = if desktop { "desktop" } else { "laptop" };
    let kind = if smoke { "loopback" } else { "physical" };
    let suffix = if recheck { "-recheck" } else { "" };
    std::fs::create_dir_all("private/cross")?;
    let mut file = std::fs::File::create(format!("private/cross/m6-{role}-{kind}{suffix}.jsonl"))?;
    let mut log = |v: Value| -> Result<()> {
        writeln!(file, "{v}")?;
        file.flush()?;
        Ok(())
    };
    log(json!({"role":role,"recheck":recheck,"loopback":smoke,"profile":profile,"pools":pools}))?;
    let hosts = if desktop {
        [peer.id(), id]
    } else {
        [id, peer.id()]
    };
    let span = |i: usize, begin, end| Span {
        peer: hosts[i].into(),
        pool: pools[i],
        begin,
        end,
    };
    let cuts = if smoke { [12, 12] } else { [14, 12] };
    turn(peer, id, !desktop, 0)?;
    if desktop && !recheck {
        println!("Checking both selected M4 cuts.");
        for (i, cut) in cuts.into_iter().enumerate() {
            for case in [Case::Ocean, Case::Long] {
                if case == Case::Long && cut != 12 {
                    continue;
                }
                let q = peer.qualify(id, pools[1], i == 0, case, cut)?;
                log(json!({"qualification":q}))?;
                if !q.accepted {
                    return Err("mixed placement rejected by frozen numerical gate".into());
                }
            }
        }
    }
    let mut seed = 91758u64;
    let mut references = std::collections::HashMap::new();
    for warm in [false, true] {
        let phase = if warm { 3 } else { 1 };
        if warm {
            peer.retain_for(Duration::from_secs(180));
        }
        if !desktop {
            turn(peer, id, false, phase)?;
        }
        let scheduler = Scheduler::default();
        let trials = if smoke {
            1
        } else if warm {
            10
        } else {
            3
        };
        let arms = if warm {
            // Prime both complete workers with the current owner, resetting KV each time.
            for i in 0..2 {
                peer.generate(Artifact::Qwen, vec![span(i, 0, 24)], PROMPT, 1, |_, _| {
                    Ok(())
                })?;
            }
            vec!["desktop", "laptop", "auto"]
        } else if recheck {
            vec!["desktop", "laptop", "auto"]
        } else {
            vec!["desktop", "laptop", "dl", "ld", "auto"]
        };
        for round in 0..trials {
            let mut order = arms.clone();
            for i in (1..order.len()).rev() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                order.swap(i, (seed >> 32) as usize % (i + 1));
            }
            for arm in order {
                let mut ids = vec![];
                let emit = |token, _: &[u8]| {
                    ids.push(token);
                    Ok(())
                };
                let mut costs = Value::Null;
                let mut selected = arm;
                let start = Instant::now();
                let r = if arm == "auto" {
                    let out = scheduler.generate(
                        peer,
                        AutoRequest {
                            artifact: Artifact::Qwen,
                            prompt: PROMPT,
                            limit: 32,
                            session: warm.then_some(1),
                        },
                        &QueueOptions::until(Instant::now() + Duration::from_secs(90)),
                        emit,
                    )?;
                    let decision = out.decision;
                    let best = decision.winner.unwrap();
                    if recheck && best.stages.len() != 1 {
                        return Err("recheck requires single-device placement".into());
                    }
                    let first = &best.stages[0];
                    selected = match (first.peer == hosts[0], best.stages.len() == 1) {
                        (true, true) => "desktop",
                        (false, true) => "laptop",
                        (true, false) => "dl",
                        (false, false) => "ld",
                    };
                    // Preserve the alternative estimate without exporting peer identities.
                    let runner_up = decision.runner_up.as_ref().map(|other| json!({
                        "mode":other.mode, "desktop_first":other.stages[0].peer==hosts[0],
                        "prediction":other.total_us, "network":other.network_us,
                        "calibrated":other.calibrated_stages, "uncertainty":other.uncertainty_us,
                        "remote_adjustment_us":other.remote_adjustment_us
                    }));
                    costs = json!({
                        "plan":out.planning_us, "phases":out.phases,
                        "remote_adjustment_us":best.remote_adjustment_us,
                        "prediction":best.total_us, "error":out.prediction_error_us,
                        "network":best.network_us, "uncertainty":best.uncertainty_us,
                        "candidates":decision.candidates, "calibrated":best.calibrated_stages,
                        "fallbacks":out.fallbacks, "truncated":decision.truncated,
                        "runner_up":runner_up
                    });
                    if decision.truncated || decision.candidates < 2 || out.fallbacks != 0 {
                        return Err("incomplete competition".into());
                    }
                    out.actual
                } else {
                    let spans = match arm {
                        "desktop" => vec![span(0, 0, 24)],
                        "laptop" => vec![span(1, 0, 24)],
                        "dl" => vec![span(0, 0, cuts[0]), span(1, cuts[0], 24)],
                        _ => vec![span(1, 0, cuts[1]), span(0, cuts[1], 24)],
                    };
                    peer.generate(Artifact::Qwen, spans, PROMPT, 32, emit)?
                };
                let wall = start.elapsed().as_micros();
                let cut = (r.stages.len() == 2).then_some(r.stages[0].end);
                if (r.prompt_tokens, r.generated) != (39, 32)
                    || r.stages.iter().any(|s| s.reused != warm)
                    || references
                        .entry((selected, cut))
                        .or_insert_with(|| ids.clone())
                        != &ids
                {
                    return Err("trial output or residency changed".into());
                }
                log(
                    json!({"warm":warm,"round":round,"arm":arm,"selected":selected,"cut":cut,"wall":wall,"costs":costs,"report":r}),
                )?;
                println!(
                    "{role} warm={warm} round={} {arm} -> {selected} {} ms",
                    round + 1,
                    wall / 1000
                );
            }
        }
        if desktop {
            turn(peer, id, true, phase)?;
            turn(peer, id, false, phase + 1)?;
        } else {
            if !warm {
                peer.retain_for(Duration::from_secs(180));
            }
            turn(peer, id, true, phase + 1)?;
        }
    }
    println!("Both origins completed. See private/cross/m6-{role}-{kind}{suffix}.jsonl");
    Ok(())
}
