//! Free generation on loopback. The M4 teacher-forcing sweep is a prerequisite.
use concord_peer::{Artifact, Peer, Pool, Result};
use serde_json::{Value, json};
fn main() -> Result<()> {
    let report: Value = serde_json::from_reader(std::fs::File::open(
        std::env::args()
            .nth(1)
            .ok_or("provide the ocean sweep JSON")?,
    )?)?;
    assert_eq!(report["case"], "ocean");
    let checks = report["runs"].as_array().ok_or("incomplete sweep")?;
    let v = Peer::start_on(Pool::Vulkan, vec![Artifact::Qwen], true)?;
    let v2 = Peer::start_on(Pool::Vulkan, vec![Artifact::Qwen], true)?;
    let c = Peer::start(vec![Artifact::Qwen], true)?;
    let origin = Peer::start(vec![], false)?;
    let peers = [&v, &v2, &c, &origin];
    for a in peers {
        for b in peers {
            a.enroll(b.contact(), b.id())?;
        }
    }
    let cases: Value = serde_json::from_str(include_str!("../../../fixtures/m0.json"))?;
    let prompt = cases["cases"][0]["prompt"].as_str().unwrap();
    let mut reference = Vec::new();
    let mut results = json!({});
    for (name, client, spans) in [
        ("v", &v, vec![v.span(0, 24)]),
        ("remote", &origin, vec![v.span(0, 24)]),
        ("vv", &origin, vec![v.span(0, 12), v2.span(12, 24)]),
        ("cv", &origin, vec![c.span(0, 12), v.span(12, 24)]),
        ("vc", &origin, vec![v.span(0, 12), c.span(12, 24)]),
    ] {
        if spans.len() == 2 {
            assert!(
                checks
                    .iter()
                    .any(|x| x["order"] == name && x["cut"] == 12 && x["accepted"] == true),
                "unqualified split"
            );
        }
        let mut ids = vec![];
        let mut text = Vec::new();
        let run = client.generate(Artifact::Qwen, spans, prompt, 32, |id, bytes| {
            ids.push(id);
            text.extend_from_slice(bytes);
            Ok(())
        })?;
        assert_eq!(run.generated, 32);
        assert!(!text.is_empty());
        if name == "v" {
            reference = ids.clone();
        }
        if matches!(name, "remote" | "vv") {
            assert_eq!(ids, reference);
        }
        results[name] = json!({"report":run,"same_as_vulkan":ids==reference});
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
