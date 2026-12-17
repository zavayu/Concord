//! Run with the verified M0 fixtures and the separate target/m1 CMake build.
use serde_json::Value;
use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run(args: &[&str]) -> Output {
    let exe = root().join(format!(
        "target/m1/concord-ranges{}",
        env::consts::EXE_SUFFIX
    ));
    Command::new(exe)
        .args(args)
        .current_dir(root())
        .output()
        .expect("build native/ranges first")
}

fn success(label: &str, args: &[&str]) -> Value {
    let o = run(args);
    assert!(
        o.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let v = serde_json::from_slice(&o.stdout).unwrap();
    let dir = root().join("captures/m1");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join(format!("{label}.json")), o.stdout).unwrap();
    v
}

fn rejected(args: &[&str], message: &str) {
    let o = run(args);
    let err = String::from_utf8_lossy(&o.stderr);
    assert_eq!(o.status.code(), Some(1), "{err}");
    assert!(
        o.stdout.is_empty() && err.contains(message),
        "{args:?}: {err}"
    );
}

#[test]
#[ignore = "requires verified GGUFs and M1"]
fn every_cut_and_long_prefill() {
    for (case, cuts, positions) in [("ocean", 23, 70), ("shared", 23, 69), ("long", 1, 1248)] {
        let result = success(case, &["verify", case]);
        let rows = result["runs"].as_array().unwrap();
        assert_eq!(rows.len(), cuts);
        for (i, r) in rows.iter().enumerate() {
            let cut = if case == "long" { 12 } else { i + 1 };
            assert_eq!(r["cut"], cut);
            let suffix = r["heldout_tokens"].as_u64().unwrap();
            assert!(suffix > 0 && r["heldout_ppl"].as_f64().unwrap().is_finite());
            assert_eq!(r["positions"], positions + suffix);
            assert_eq!(r["left"]["end"], cut);
            assert_eq!(r["right"]["begin"], cut);
            assert_eq!(r["left"]["kv"].as_object().unwrap().len(), 2 * cut);
            assert_eq!(r["right"]["kv"].as_object().unwrap().len(), 2 * (24 - cut));
            assert_eq!(
                r["right"]["weights"].get("token_embd.weight").is_some(),
                case == "shared"
            );
            assert_eq!(
                r["right"]["weights"].get("output.weight").is_some(),
                case != "shared"
            );
            assert!(r["left"]["weights"].get("output_norm.weight").is_none());
        }
    }
}

#[test]
#[ignore = "requires verified GGUFs and M1"]
fn isolated_residency() {
    let config: Value = serde_json::from_str(include_str!("../../../fixtures/m1.json")).unwrap();
    let cap = config["isolated_cap_mib"].as_u64().unwrap();
    for model in ["qwen", "tied"] {
        let path = format!("models/{model}.gguf");
        rejected(
            &["probe", &path, "0", "24", &cap.to_string()],
            "estimated CPU bytes exceed cap",
        );
        let whole = success(
            &format!("{model}-full"),
            &["probe", &path, "0", "24", "1024"],
        );
        assert!(whole["peak_rss_bytes"].as_u64().unwrap() > cap << 20);
        for (first, end) in [("0", "12"), ("12", "24"), ("1", "23")] {
            let stage = success(
                &format!("{model}-{first}-{end}"),
                &["probe", &path, first, end, &cap.to_string()],
            );
            assert!(stage["peak_rss_bytes"].as_u64().unwrap() <= cap << 20);
            assert_eq!(stage["mapped_model_bytes"], 0);
            assert!(
                stage["estimated_weights"].as_u64().unwrap()
                    < whole["estimated_weights"].as_u64().unwrap()
            );
        }
    }
}

#[test]
#[ignore = "requires verified GGUFs and M1"]
fn three_spans_and_recovery() {
    let result = success("exercise", &["exercise"]);
    assert_eq!(result["heldout_tokens"], 20);
    assert_eq!(result["free_run"].as_array().unwrap().len(), 8);
    assert_eq!(result["middle"]["input"], false);
    assert_eq!(result["middle"]["head"], false);
}

#[test]
#[ignore = "requires verified GGUFs and M1"]
fn rejects_invalid_models_and_plans() {
    for (begin, end) in [("0", "0"), ("23", "22"), ("1", "25")] {
        rejected(
            &["probe", "models/qwen.gguf", begin, end, "512"],
            "invalid interval",
        );
    }
    for cut in ["0", "24"] {
        rejected(&["verify", "ocean", cut], "invalid cut");
    }
    // Keep only the directory and a small prefix of the data. Never edit the fixture.
    let mut prefix = vec![0; 8 << 20];
    fs::File::open(root().join("models/qwen.gguf"))
        .unwrap()
        .read_exact(&mut prefix)
        .unwrap();
    let path = env::temp_dir().join(format!("concord-invalid-{}.gguf", std::process::id()));
    let probe = ["probe", path.to_str().unwrap(), "0", "1", "512"];
    let mut tmp = fs::File::create_new(&path).unwrap();
    std::io::Write::write_all(&mut tmp, &prefix).unwrap();
    drop(tmp);
    rejected(&probe, "truncated tensor");
    let key = b"general.architecture";
    let start = prefix.windows(key.len()).position(|w| w == key).unwrap() + key.len() + 12;
    assert_eq!(&prefix[start..start + 5], b"qwen2");
    prefix[start..start + 5].copy_from_slice(b"other");
    fs::write(&path, prefix).unwrap();
    rejected(&probe, "unsupported architecture");
    fs::remove_file(path).unwrap();
}
