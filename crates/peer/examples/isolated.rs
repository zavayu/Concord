//! Each executor has its own Rust process, TLS key, policy, lock and C++ worker.
//! Only the test harness's private pipes bootstrap trust. They never carry inference.
use concord_peer::{Artifact, Contact, Peer, Result, Span};
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Read, Write},
    process::{Child, Command, Stdio},
};

fn executor() -> Result<()> {
    let peer = Peer::start(vec![Artifact::Qwen], true)?;
    println!("{}", serde_json::to_string(&peer.contact().export())?);
    std::io::stdout().flush()?;
    let mut input = std::io::stdin().lock();
    let mut line = String::new();
    input.read_line(&mut line)?;
    let peers: Vec<(String, (std::net::SocketAddr, Vec<u8>))> = serde_json::from_str(&line)?;
    for (pin, contact) in peers {
        peer.enroll(Contact::import(contact)?, &pin)?;
    }
    println!("ready");
    std::io::stdout().flush()?;
    input.read_to_end(&mut Vec::new())?;
    Ok(())
}

struct Executor(Child);
impl Drop for Executor {
    fn drop(&mut self) {
        self.0.stdin.take();
        let _ = self.0.wait();
    }
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--child") {
        return executor();
    }
    let origin = Peer::start(Vec::new(), false)?;
    let mut children = vec![];
    let mut directory = vec![(origin.id().to_owned(), origin.contact().export())];
    for _ in 0..3 {
        let mut child = Executor(
            Command::new(std::env::current_exe()?)
                .arg("--child")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let mut reader = BufReader::new(child.0.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line)?;
        let public = Contact::import(serde_json::from_str(&line)?)?;
        let pin = public.fingerprint();
        directory.push((pin.clone(), public.export()));
        origin.enroll(public, &pin)?;
        children.push((child, reader));
    }
    for (child, reader) in &mut children {
        writeln!(
            child.0.stdin.as_mut().unwrap(),
            "{}",
            serde_json::to_string(&directory)?
        )?;
        let mut line = String::new();
        reader.read_line(&mut line)?;
        assert_eq!(line.trim(), "ready");
    }
    let gold: Value = serde_json::from_str(if cfg!(windows) {
        include_str!("../../../fixtures/windows.json")
    } else {
        include_str!("../../../fixtures/linux.json")
    })?;
    let fixture: Value = serde_json::from_str(include_str!("../../../fixtures/m0.json"))?;
    let prompt = fixture["cases"][0]["prompt"].as_str().unwrap();
    for cuts in [&[0, 12, 24][..], &[0, 1, 23, 24][..]] {
        let plan = cuts
            .windows(2)
            .enumerate()
            .map(|(i, c)| Span {
                pool: concord_peer::Pool::Cpu,
                peer: directory[i + 1].0.clone(),
                begin: c[0],
                end: c[1],
            })
            .collect();
        let mut ids = Vec::new();
        let mut text = Vec::new();
        let report = origin.generate(Artifact::Qwen, plan, prompt, 32, |id, piece| {
            ids.push(id);
            text.extend_from_slice(piece);
            Ok(())
        })?;
        assert_eq!(gold["ocean"]["generated_ids"], serde_json::json!(ids));
        assert_eq!(gold["ocean"]["output"], std::str::from_utf8(&text)?);
        println!("{}", serde_json::to_string(&report)?);
    }
    for (mut child, _) in children {
        child.0.stdin.take();
        assert!(child.0.wait()?.success());
    }
    Ok(())
}
