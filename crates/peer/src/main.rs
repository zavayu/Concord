//! Loopback acceptance matrix. Stream synthetic fixture text only on explicit request.
use concord_peer::{Artifact, Peer, Result};
use serde_json::{Value, json};
use std::io::Write;
fn main() -> Result<()> {
    let show = std::env::args().any(|x| x == "--show");
    let a = Peer::start(vec![Artifact::Qwen, Artifact::Tied], true)?;
    let b = Peer::start(vec![Artifact::Qwen, Artifact::Tied], true)?;
    let c = Peer::start(vec![Artifact::Qwen], true)?;
    let origin = Peer::start(vec![], false)?;
    // Test-only enrollment via trusted, in-process exchange of fresh certificates.
    let peers = [&a, &b, &c, &origin];
    for x in peers {
        for y in peers {
            x.enroll(y.contact(), y.id())?;
        }
    }
    let fixtures: Value = serde_json::from_str(include_str!("../../../fixtures/m0.json"))?;
    let gold: Value = serde_json::from_str(if cfg!(windows) {
        include_str!("../../../fixtures/windows.json")
    } else {
        include_str!("../../../fixtures/linux.json")
    })?;
    let mut report = json!({"loopback":true,"platform":std::env::consts::OS,"a_to_b":a.profile(b.id())?,"b_to_a":b.profile(a.id())?});
    for (name, client, spans, case) in [
        ("local", &a, vec![a.span(0, 24)], 0),
        ("remote", &a, vec![b.span(0, 24)], 0),
        ("reverse", &b, vec![a.span(0, 24)], 0),
        ("split", &a, vec![a.span(0, 12), b.span(12, 24)], 0),
        ("reverse_split", &b, vec![b.span(0, 12), a.span(12, 24)], 0),
        ("origin", &origin, vec![a.span(0, 12), b.span(12, 24)], 0),
        (
            "three",
            &origin,
            vec![a.span(0, 1), b.span(1, 23), c.span(23, 24)],
            0,
        ),
        ("tied", &origin, vec![a.span(0, 12), b.span(12, 24)], 2),
        ("long", &origin, vec![a.span(0, 12), b.span(12, 24)], 1),
    ] {
        let spec = &fixtures["cases"][case];
        let reference = &gold[spec["name"].as_str().unwrap()];
        let prompt = spec["prefix"]
            .as_str()
            .unwrap()
            .repeat(spec["repeat"].as_u64().unwrap() as usize)
            + spec["prompt"].as_str().unwrap();
        let model = if case == 2 {
            Artifact::Tied
        } else {
            Artifact::Qwen
        };
        let mut ids = vec![];
        let mut text = Vec::new();
        eprintln!("running {name}");
        let result = client.generate(
            model,
            spans,
            &prompt,
            spec["steps"].as_u64().unwrap() as usize,
            |id, bytes| {
                ids.push(id);
                text.extend_from_slice(bytes);
                if show {
                    std::io::stderr().write_all(bytes)?;
                    std::io::stderr().flush()?;
                }
                Ok(())
            },
        )?;
        if show {
            eprintln!();
        }
        assert_eq!(reference["generated_ids"], json!(ids));
        assert_eq!(reference["output"], std::str::from_utf8(&text)?);
        assert!(result.init_control_bytes < 32768);
        report[name] = json!(result);
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
