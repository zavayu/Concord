//! Explicit private-network qualification harness; commands arrive only on local stdin.
use concord_peer::{Artifact, Case, Contact, Peer, Pool, Result, Span};
use serde::Deserialize;
use serde_json::json;
use std::{
    io::{BufRead, Write},
    net::SocketAddr,
};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Enroll {
        pin: String,
        contact: (SocketAddr, Vec<u8>),
    },
    Revoke {
        pin: String,
    },
    Profile {
        pin: String,
    },
    Qualify {
        pin: String,
        other: Pool,
        first: bool,
        case: Case,
        cut: u8,
    },
    Generate {
        stages: Vec<Span>,
        #[serde(default = "default_artifact")]
        artifact: Artifact,
    },
    Scan,
    Inventory {
        pin: String,
    },
    Shutdown,
}
fn default_artifact() -> Artifact {
    Artifact::Qwen
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: physical PRIVATE_IP:PORT cpu|cuda|vulkan|origin".into());
    }
    let pool = match args[1].as_str() {
        "cpu" | "origin" => Pool::Cpu,
        "cuda" => Pool::Cuda,
        "vulkan" => Pool::Vulkan,
        _ => return Err("unknown execution pool".into()),
    };
    let models = if args[1] == "origin" {
        vec![]
    } else {
        vec![Artifact::Qwen, Artifact::Tied]
    };
    let peer = Peer::bind_on(pool, models, args[1] != "origin", args[0].parse()?)?;
    println!(
        "{}",
        json!({"event":"contact", "pin":peer.id(), "contact":peer.contact().export(), "pool":pool})
    );
    std::io::stdout().flush()?;
    for line in std::io::stdin().lock().lines() {
        let result = (|| -> Result<serde_json::Value> {
            let command: Command = serde_json::from_str(&line?)?;
            Ok(match command {
                Command::Enroll { pin, contact } => {
                    peer.enroll(Contact::import(contact)?, &pin)?;
                    json!({"event":"enrolled"})
                }
                Command::Revoke { pin } => {
                    peer.revoke(&pin)?;
                    json!({"event":"revoked"})
                }
                Command::Profile { pin } => {
                    json!({"event":"profile", "profile":peer.profile(&pin)?})
                }
                Command::Qualify {
                    pin,
                    other,
                    first,
                    case,
                    cut,
                } => {
                    json!({"event":"qualification","report":peer.qualify(&pin,other,first,case,cut)?})
                }
                Command::Generate { stages, artifact } => {
                    let mut ids = vec![];
                    let mut bytes = 0;
                    let report = peer.generate(
                        artifact,
                        stages,
                        "Write a paragraph about the ocean and its wildlife.",
                        32,
                        |id, piece| {
                            ids.push(id);
                            bytes += piece.len();
                            Ok(())
                        },
                    )?;
                    json!({"event":"generated", "ids":ids, "text_bytes":bytes, "report":report})
                }
                Command::Scan => {
                    peer.set_rules(vec![(Artifact::Tied, concord_peer::Sharing::LocalOnly)])?;
                    peer.reconcile(&["models".into()])?;
                    json!({"event":"scanned","count":peer.sync_inventory(peer.id(),None)?.models.len()})
                }
                Command::Inventory { pin } => {
                    let first = peer.sync_inventory(&pin, None)?;
                    let second = peer.sync_inventory(&pin, Some(&first))?;
                    json!({"event":"inventory","unchanged":first==second,"models":first.models.iter().map(|m|m.artifact).collect::<Vec<_>>()})
                }
                Command::Shutdown => return Ok(json!({"event":"shutdown"})),
            })
        })();
        let output = match result {
            Ok(v) => v,
            Err(e) => json!({"event":"error", "message":e.to_string()}),
        };
        println!("{output}");
        std::io::stdout().flush()?;
        if output["event"] == "shutdown" {
            break;
        }
    }
    Ok(())
}
