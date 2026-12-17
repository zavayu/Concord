//! Free generation on loopback. The M4 teacher-forcing sweep is a prerequisite.
use concord_peer::{Artifact, Peer, Pool, Result};
use serde_json::{Value, json};
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.is_empty() || args.len() > 2 || (args.len() == 2 && args[1] != "--cuda") {
        return Err("usage: vulkan SWEEP_JSON [--cuda]".into());
    }
    let cuda = args.len() == 2;
    let pool = if cuda { Pool::Cuda } else { Pool::Vulkan };
    let report: Value = serde_json::from_reader(std::fs::File::open(&args[0])?)?;
    assert_eq!(report["case"], "ocean");
    if cuda {
        assert_eq!(report["accelerator"], "CUDA");
    }
    let checks = report["runs"].as_array().ok_or("incomplete sweep")?;
    let v = Peer::start_on(pool, vec![Artifact::Qwen], true)?;
    let v2 = Peer::start_on(pool, vec![Artifact::Qwen], true)?;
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
    for (name, client, mut spans) in [
        ("v", &v, vec![v.span(0, 24)]),
        ("remote", &origin, vec![v.span(0, 24)]),
        ("vv", &origin, vec![v.span(0, 12), v2.span(12, 24)]),
        ("cv", &origin, vec![c.span(0, 12), v.span(12, 24)]),
        ("vc", &origin, vec![v.span(0, 12), c.span(12, 24)]),
    ] {
        if spans.len() == 2 {
            let order = if cuda {
                name.replace('v', "g")
            } else {
                name.into()
            };
            let cut = checks
                .iter()
                .filter(|x| x["order"] == order && x["accepted"] == true)
                .filter_map(|x| x["cut"].as_u64())
                .filter(|cut| {
                    if !cuda {
                        return true;
                    }
                    let rejected: Value = serde_json::from_str(include_str!(
                        "../../../fixtures/m4-cuda-rejected.json"
                    ))
                    .unwrap();
                    !rejected["orders"]["qwen"][&order]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|v| *v == *cut)
                })
                .min_by_key(|cut| cut.abs_diff(12))
                .ok_or("no qualified cut for this device order")?;
            spans[0].end = cut.try_into()?;
            spans[1].begin = cut.try_into()?;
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
        let key = if cuda {
            name.replace('v', "g")
        } else {
            name.into()
        };
        let mut result = json!({"report":run});
        result[if cuda {
            "same_as_cuda"
        } else {
            "same_as_vulkan"
        }] = json!(ids == reference);
        results[key] = result;
    }
    println!("{}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
