//! Run explicitly after building the reference and verifying both GGUFs.
use std::{
    env,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

fn rejected(args: &[&str], input: &str, reason: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let exe = root.join(format!(
        "target/native/concord-reference{}",
        env::consts::EXE_SUFFIX
    ));
    let mut child = Command::new(exe)
        .args(args)
        .current_dir(root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains(reason));
}

#[test]
#[ignore = "requires native build and verified fixtures"]
fn rejects_context_overflow() {
    rejected(
        &["models/qwen.gguf", "32"],
        &" a".repeat(3000),
        "exceed context",
    );
}

#[test]
#[ignore = "requires native build and verified fixtures"]
fn rejects_invalid_teacher_sequence() {
    let args = ["models/tied.gguf", "2", "--force"];
    rejected(&args, "test\n[1,-1]", "invalid teacher token");
    rejected(&args, "test\n[1]", "wrong teacher sequence length");
}
