//! Fixture acquisition and CPU regression harness. Run from the repository root.
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const PLATFORM: &str = env::consts::OS;

#[derive(Deserialize)]
struct Manifest {
    models: BTreeMap<String, Model>,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Model {
    url: String,
    sha256: String,
    bytes: u64,
    tied: bool,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    model: String,
    prefix: String,
    repeat: usize,
    prompt: String,
    steps: usize,
}

fn verify(path: &Path, model: &Model) -> Result<()> {
    let mut file = fs::File::open(path)?;
    let mut hash = Sha256::new();
    let count = io::copy(&mut file, &mut hash)?;
    if count != model.bytes || format!("{:x}", hash.finalize()) != model.sha256 {
        return Err(format!("{} failed size or SHA-256 check", path.display()).into());
    }
    Ok(())
}

fn acquire(path: &Path, model: &Model) -> Result<()> {
    if !path.exists() {
        fs::create_dir_all("models")?;
        let temp = path.with_extension("gguf.part");
        let status = Command::new("curl")
            .args([
                "-q",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "-o",
            ])
            .arg(&temp)
            .arg(&model.url)
            .status()?;
        if !status.success() {
            return Err("model download failed".into());
        }
        verify(&temp, model)?;
        fs::rename(temp, path)?;
    }
    verify(path, model)
}

fn execute(binary: &Path, case: &Case, force: Option<&Value>) -> Result<Value> {
    let mut cmd = Command::new(binary);
    cmd.arg(format!("models/{}.gguf", case.model))
        .arg(case.steps.to_string());
    if force.is_some() {
        cmd.arg("--force");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut input = child.stdin.take().unwrap();
    writeln!(input, "{}{}", case.prefix.repeat(case.repeat), case.prompt)?;
    if let Some(ids) = force {
        writeln!(input, "{ids}")?;
    }
    drop(input);
    let out = child.wait_with_output()?;
    if !out.status.success() {
        return Err(format!(
            "{} failed: {}",
            case.name,
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let value: Value = serde_json::from_slice(&out.stdout)?;
    if value["generated_ids"]
        .as_array()
        .is_none_or(|x| x.len() != case.steps)
        || value["samples"].as_array().is_none_or(|x| x.len() != 3)
        || value["peak_rss_bytes"].as_u64().unwrap_or(0) == 0
    {
        return Err(format!("incomplete observation for {}", case.name).into());
    }
    Ok(value)
}

// Compare structure, IDs and text exactly. Only floating point observations have tolerance.
fn compare(a: &Value, b: &Value, at: &str) -> Result<()> {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) if x.keys().eq(y.keys()) => {
            for (k, v) in x {
                if k != "peak_rss_bytes" {
                    compare(v, &y[k], &format!("{at}.{k}"))?;
                }
            }
        }
        (Value::Array(x), Value::Array(y)) if x.len() == y.len() => {
            for (i, (v, w)) in x.iter().zip(y).enumerate() {
                compare(v, w, &format!("{at}[{i}]"))?;
            }
        }
        (Value::Number(x), Value::Number(y))
            if x.is_f64()
                && y.is_f64()
                && (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= 1e-5 => {}
        _ if a == b => {}
        _ => return Err(format!("regression at {at}").into()),
    }
    Ok(())
}

fn read(path: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

fn main() -> Result<()> {
    let manifest: Manifest = serde_json::from_slice(&fs::read("fixtures/m0.json")?)?;
    let args: Vec<_> = env::args().skip(1).collect();
    let mode = args.first().map(String::as_str).unwrap_or("check");
    if !matches!(mode, "fetch" | "capture" | "check" | "replay") || args.len() > 2 {
        return Err(
            "usage: concord-fixtures [fetch|capture|check|replay] [native-executable]".into(),
        );
    }
    for (name, m) in &manifest.models {
        let path = PathBuf::from(format!("models/{name}.gguf"));
        if mode == "fetch" {
            acquire(&path, m)?;
        } else {
            verify(&path, m)?;
        }
        println!("{name}: SHA-256 verified");
    }
    if mode == "fetch" {
        return Ok(());
    }
    let binary = args.get(1).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(format!(
            "target/native/concord-reference{}",
            env::consts::EXE_SUFFIX
        ))
    });
    let mut report = BTreeMap::new();
    for case in &manifest.cases {
        let expected = if mode == "replay" {
            read("fixtures/windows.json")?
        } else {
            Value::Null
        };
        let teacher = (mode == "replay").then(|| &expected[&case.name]["generated_ids"]);
        let row = execute(&binary, case, teacher)?;
        if row["tied"] != manifest.models[&case.model].tied {
            return Err("wrong embedding topology".into());
        }
        let n = row["prompt_ids"]
            .as_array()
            .ok_or("missing prompt IDs")?
            .len();
        if (case.name == "long" && n <= 1024) || (case.name == "ocean" && n != 39) {
            return Err("unexpected prompt length".into());
        }
        if mode == "replay" {
            let base = &expected[&case.name];
            for key in ["prompt_ids", "generated_ids", "output"] {
                compare(&base[key], &row[key], key)?;
            }
            let mut max_delta = 0.0_f64;
            for i in 0..case.steps {
                let a = base["chosen_logits"][i]
                    .as_f64()
                    .ok_or("missing reference logit")?;
                let b = row["chosen_logits"][i]
                    .as_f64()
                    .ok_or("missing observed logit")?;
                max_delta = max_delta.max((a - b).abs());
            }
            println!(
                "{}: teacher-forced max absolute logit difference {max_delta:.6}",
                case.name
            );
        } else {
            compare(&row, &execute(&binary, case, None)?, &case.name)?;
        }
        println!(
            "{}: {n} prompt, {} generated, peak {} bytes",
            case.name, case.steps, row["peak_rss_bytes"]
        );
        report.insert(case.name.clone(), row);
    }
    let report = serde_json::to_value(report)?;
    fs::create_dir_all("captures")?;
    fs::write(
        format!("captures/{PLATFORM}-{mode}.json"),
        serde_json::to_string_pretty(&report)? + "\n",
    )?;
    if mode == "check" {
        compare(
            &read(&format!("fixtures/{PLATFORM}.json"))?,
            &report,
            "golden",
        )?;
        println!("Golden comparison passed.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn numeric_boundary() {
        assert!(compare(&json!(0.0), &json!(0.00001), "").is_ok());
        assert!(compare(&json!(0.0), &json!(0.00002), "").is_err());
    }
    #[test]
    fn only_memory_may_vary() {
        let a = json!({"ids":[12],"peak_rss_bytes":10});
        assert!(compare(&a, &json!({"ids":[12],"peak_rss_bytes":11}), "").is_ok());
        assert!(compare(&a, &json!({"ids":[13],"peak_rss_bytes":10}), "").is_err());
        assert!(compare(&a, &json!({"ids":[],"peak_rss_bytes":10}), "").is_err());
        assert!(compare(&a, &json!({"ids":[12]}), "").is_err());
    }
    #[test]
    fn wrong_digest_rejected() {
        let p = Path::new("Cargo.toml");
        let m = Model {
            url: String::new(),
            sha256: "0".repeat(64),
            bytes: p.metadata().unwrap().len(),
            tied: false,
        };
        assert!(verify(p, &m).is_err());
    }
}
