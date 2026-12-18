//! Interactive two-machine M4 acceptance test. Never accept commands over the bootstrap socket.
use concord_peer::{Artifact, Case, Contact, Peer, Pool, Result, Span, Trial, private_endpoint};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    thread,
    time::{Duration, Instant},
};

fn exchange(
    mut socket: TcpStream,
    own: Contact,
    desktop: bool,
    magic: &[u8; 4],
) -> Result<Contact> {
    let remote = socket.peer_addr()?;
    if !private_endpoint(remote) {
        return Err("private network required".into());
    }
    socket.set_read_timeout(Some(Duration::from_secs(10)))?;
    socket.set_write_timeout(Some(Duration::from_secs(10)))?;
    let (addr, der) = own.export();
    socket.write_all(magic)?;
    socket.write_all(&addr.port().to_be_bytes())?;
    socket.write_all(&(der.len() as u16).to_be_bytes())?;
    socket.write_all(&der)?;
    let mut h = [0; 8];
    socket.read_exact(&mut h)?;
    let n = u16::from_be_bytes([h[6], h[7]]) as usize;
    if &h[..4] != magic || !(1..=8192).contains(&n) {
        return Err("invalid contact header or different trial modes".into());
    }
    let mut bytes = vec![0; n];
    socket.read_exact(&mut bytes)?;
    drop(socket);
    let other = Contact::import((
        SocketAddr::new(remote.ip(), u16::from_be_bytes([h[4], h[5]])),
        bytes,
    ))?;
    let mut pins = [own.fingerprint(), other.fingerprint()];
    if !desktop {
        pins.reverse()
    }
    let code = format!("{:x}", Sha256::digest(pins.concat()));
    println!(
        "Pairing code  {}",
        code.as_bytes()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|part| std::str::from_utf8(part).unwrap())
            .collect::<Vec<_>>()
            .join(" ")
    );
    println!("Compare ALL groups on both screens. Only if identical, type PAIR on both computers.");
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    if line.trim() != "PAIR" {
        return Err("pairing cancelled".into());
    }
    Ok(other)
}
fn wait(peer: &Peer, id: &str, seconds: u64) -> Result<Trial> {
    let start = Instant::now();
    while start.elapsed().as_secs() < seconds {
        if let Some(t) = peer.trial(id) {
            return Ok(t);
        }
        thread::sleep(Duration::from_millis(200));
    }
    Err("timed out waiting for partner results".into())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let hybrid = args.len() == 3 && args[2] == "hybrid";
    let capacity = hybrid || (args.len() == 3 && args[2] == "capacity");
    let registry = args.len() == 3 && matches!(args[2].as_str(), "registry" | "lan");
    let recheck = args.len() == 3 && args[2] == "recheck";
    let competition = recheck || (args.len() == 3 && args[2] == "competition");
    let magic = if recheck {
        b"CM6B"
    } else if competition {
        b"CM6A"
    } else if registry {
        if args[2] == "lan" { b"CM5L" } else { b"CM5R" }
    } else if hybrid {
        b"CM4H"
    } else {
        b"CM4A"
    };
    if args.len() != 2 && !capacity && !registry && !competition {
        return Err("expected role and private desktop endpoint".into());
    }
    let desktop = match args[0].as_str() {
        "desktop" => true,
        "laptop" => false,
        _ => return Err("unknown role".into()),
    };
    let endpoint: SocketAddr = args[1].parse()?;
    if !private_endpoint(endpoint) {
        return Err("private address required".into());
    }
    let smoke = endpoint.ip().is_loopback();
    let pools = if registry {
        [Pool::Cpu; 2]
    } else if hybrid || (capacity && smoke) {
        [Pool::Vulkan, Pool::Cpu]
    } else if smoke {
        [Pool::Vulkan; 2]
    } else {
        [Pool::Vulkan, Pool::Cuda]
    };
    let mut socket = None;
    let bind = if desktop {
        endpoint
    } else {
        let s = TcpStream::connect_timeout(&endpoint, Duration::from_secs(15))?;
        let local = SocketAddr::new(
            s.local_addr()?.ip(),
            if smoke { 0 } else { endpoint.port() },
        );
        socket = Some(s);
        local
    };
    let mut partner = None;
    let peer = Peer::bind_with_setup(
        pools[usize::from(!desktop)],
        if competition {
            vec![Artifact::Qwen]
        } else if capacity || (registry && !desktop) {
            vec![]
        } else {
            vec![Artifact::Qwen, Artifact::Tied]
        },
        true,
        bind,
        |listener, own| {
            let connection = match socket {
                Some(s) => s,
                None => {
                    println!("Desktop endpoint  {}", listener.local_addr()?);
                    listener.set_nonblocking(true)?;
                    let start = Instant::now();
                    let wait_seconds = if registry {
                        120
                    } else if capacity {
                        7200
                    } else {
                        1800
                    };
                    let s = loop {
                        match listener.accept() {
                            Ok((s, _)) => break s,
                            Err(e)
                                if e.kind() == std::io::ErrorKind::WouldBlock
                                    && start.elapsed().as_secs() < wait_seconds =>
                            {
                                thread::sleep(Duration::from_millis(200))
                            }
                            Err(e) => return Err(e.into()),
                        }
                    };
                    listener.set_nonblocking(false)?;
                    s.set_nonblocking(false)?;
                    s
                }
            };
            partner = Some(exchange(connection, own, desktop, magic)?);
            Ok(())
        },
    )?;
    let contact = partner.ok_or("missing partner")?;
    let id = contact.fingerprint();
    if registry {
        return registry_check(peer, contact, desktop, args[2] == "lan");
    }
    peer.enroll(contact, &id)?;
    if competition {
        peer.reconcile(&["models".into()])?;
    }
    let start = Instant::now();
    let profile = loop {
        match peer.profile(&id) {
            Ok(p) => break p,
            Err(_) if start.elapsed().as_secs() < 120 => thread::sleep(Duration::from_secs(1)),
            Err(e) => return Err(e),
        }
    };
    if competition {
        return paired::run(&peer, &id, desktop, smoke, pools, json!(profile), recheck);
    }
    if capacity {
        println!("Paired. Checking 32B test compatibility.");
        let dir = std::path::Path::new("private/capacity");
        std::fs::create_dir_all(dir)?;
        if hybrid {
            let path = dir.join(format!(
                "{}-hybrid-{}.jsonl",
                args[0],
                if smoke { "loopback" } else { "physical" }
            ));
            let mut log = std::fs::File::create(path)?;
            writeln!(
                log,
                "{}",
                json!({"profile":profile,"loopback":smoke,"mode":"hybrid-v1"})
            )?;
            let mut cuda = false;
            peer.hybrid_probe(&id, desktop, |row| {
                println!("{row}");
                writeln!(log, "{row}")?;
                log.flush()?;
                cuda |= row["accepted"] == true && row["middle"] == "Cuda";
                Ok(())
            })?;
            if cuda {
                println!("Qualified a CPU/CUDA/Vulkan route.")
            } else {
                println!("Only the CPU middle stage qualified. No CUDA placement approved.")
            }
            return Ok(());
        }
        let path = dir.join(format!(
            "{}-{}.json",
            args[0],
            if smoke { "loopback" } else { "physical" }
        ));
        let result = match peer.capacity_probe(&id, desktop) {
            Ok(result) => result,
            Err(err) => {
                std::fs::write(
                    &path,
                    serde_json::to_vec_pretty(&json!({"loopback":smoke,"error":err.to_string()}))?,
                )?;
                return Err(err);
            }
        };
        let out = json!({"profile":profile,"loopback":smoke,"result":result});
        println!("{out}");
        std::fs::write(path, serde_json::to_vec_pretty(&out)?)?;
        if result["accepted"] != true {
            return Err("32B numerical gate failed".into());
        }
        return Ok(());
    }
    std::fs::create_dir_all("private/cross")?;
    let mut file = std::fs::File::create(format!(
        "private/cross/{}-{}.jsonl",
        args[0],
        if smoke { "loopback" } else { "physical" }
    ))?;
    let mut record = |v: serde_json::Value| -> Result<()> {
        println!("{v}");
        writeln!(file, "{v}")?;
        file.flush()?;
        Ok(())
    };
    record(json!({"profile":profile,"loopback":smoke,"pools":pools}))?;
    let mut trial = Trial {
        cuts: [0; 2],
        outputs: [[0; 32]; 2],
        elapsed_us: [0; 2],
    };
    let mut expected = None;
    if desktop {
        let mut eligible = [[false; 24]; 2];
        for cut in [12].into_iter().chain((1..24).filter(|c| *c != 12)) {
            for case in [Case::Ocean, Case::Shared, Case::Long] {
                if case == Case::Long && cut != 12 {
                    continue;
                }
                for (i, row) in eligible.iter_mut().enumerate() {
                    eprintln!("Testing {case:?} cut {cut} desktop first {}", i == 0);
                    let q = peer.qualify(&id, pools[1], i == 0, case, cut)?;
                    match case {
                        Case::Ocean => row[cut as usize] = q.accepted,
                        Case::Long => row[cut as usize] &= q.accepted,
                        Case::Shared => (),
                    }
                    record(json!({"qualification":q,"desktop_first":i==0}))?;
                }
            }
            if smoke {
                break;
            }
        }
        for (cut, row) in trial.cuts.iter_mut().zip(eligible) {
            *cut = (1u8..24)
                .filter(|&c| row[c as usize])
                .min_by_key(|c| c.abs_diff(12))
                .unwrap_or(0);
        }
    } else {
        println!("Paired. Waiting for the desktop sweep to finish.");
        let t = wait(&peer, &id, 3600)?;
        trial.cuts = t.cuts;
        expected = Some(t);
    }
    let hosts = if desktop {
        [peer.id(), &id]
    } else {
        [&id, peer.id()]
    };
    for (i, &cut) in trial.cuts.iter().enumerate() {
        if cut == 0 {
            continue;
        }
        let span = |j: usize, begin, end| Span {
            peer: hosts[j].into(),
            pool: pools[j],
            begin,
            end,
        };
        let mut digest = Sha256::new();
        let report = peer.generate(
            Artifact::Qwen,
            vec![span(i, 0, cut), span(1 - i, cut, 24)],
            "Write a paragraph about the ocean and its wildlife.",
            32,
            |token, piece| {
                digest.update(token.to_le_bytes());
                digest.update((piece.len() as u64).to_le_bytes());
                digest.update(piece);
                Ok(())
            },
        )?;
        if report.generated == 0 {
            return Err("empty output".into());
        }
        trial.outputs[i] = digest.finalize().into();
        trial.elapsed_us[i] = report.elapsed_us.try_into()?;
        record(json!({"generation":report,"desktop_first":i==0,"cut":cut}))?;
    }
    peer.send_trial(&id, trial.clone())?;
    let other = match expected {
        Some(t) => t,
        None => wait(&peer, &id, 180)?,
    };
    let matched = trial.outputs == other.outputs && trial.cuts == other.cuts;
    record(json!({"local":trial,"remote":other,"matched":matched}))?;
    if trial.cuts.contains(&0) || !matched {
        return Err("missing accepted order or output mismatch".into());
    }
    println!("Both orders matched across coordinators.");
    Ok(())
}

// The laptop deliberately has no models. The owner verifies its configured
// directory, hides the tied fixture and serves one fixed CPU request.
fn registry_check(peer: Peer, contact: Contact, desktop: bool, lan: bool) -> Result<()> {
    use concord_peer::{Candidate, QueueOptions, Sharing};
    let endpoint = contact.export().0;
    let id = contact.fingerprint();
    let discovery = if lan { Some(peer.discover()?) } else { None };
    if desktop {
        peer.set_rules(vec![(Artifact::Tied, Sharing::LocalOnly)])?;
        peer.reconcile(&["models".into()])?;
        let models = peer
            .inventory(peer.id(), None)?
            .ok_or("missing local inventory")?;
        if models.models.len() != 2 {
            return Err("Expected both pinned small GGUFs on the desktop".into());
        }
    }
    peer.enroll(contact, &id)?;
    if desktop {
        println!("Ready. Press Enter after the laptop finishes to close the test.");
        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || {
            let _ = std::io::stdin().read_line(&mut String::new());
            let _ = tx.send(());
        });
        let _ = rx.recv_timeout(Duration::from_secs(120));
        peer.revoke(&id)?;
        return Ok(());
    }
    if let Some(discovery) = discovery {
        let end = Instant::now() + Duration::from_secs(20);
        loop {
            match discovery.next_candidate(end.saturating_duration_since(Instant::now()))? {
                Some(Candidate::Found(_, addresses)) if addresses.contains(&endpoint) => break,
                None => return Err("Desktop advertisement not observed on this interface".into()),
                _ => continue,
            }
        }
        println!("LAN candidate matched the paired endpoint.");
    }
    let end = Instant::now() + Duration::from_secs(45);
    let inv = loop {
        match peer.inventory(&id, None) {
            Ok(Some(v)) => break v,
            Err(_) if Instant::now() < end => thread::sleep(Duration::from_millis(300)),
            _ => return Err("No authenticated inventory".into()),
        }
    };
    if inv.models.len() != 1
        || inv.models[0].artifact != Artifact::Qwen
        || peer.inventory(&id, Some(&inv.revision))?.is_some()
    {
        return Err("unexpected inventory".into());
    }
    let span = Span {
        peer: id.clone(),
        begin: 0,
        end: 24,
        pool: Pool::Cpu,
    };
    let report = peer.generate_queued(
        Artifact::Qwen,
        vec![span],
        "Hello",
        1,
        &QueueOptions::until(Instant::now() + Duration::from_secs(15)),
        |_, _| Ok(()),
    )?;
    if report.generated != 1 {
        return Err("unexpected token count".into());
    }
    peer.revoke(&id)?;
    println!("Passed filtered inventory, unchanged revision and queued remote CPU execution.");
    Ok(())
}

#[path = "pair/competition.rs"]
mod paired;
