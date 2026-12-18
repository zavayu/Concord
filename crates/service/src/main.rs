use clap::{Parser, Subcommand};
use concord_peer::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
mod api;
mod chat;

const MODELS: [Artifact; 2] = [Artifact::Qwen, Artifact::Tied];
fn resolve(name: &str) -> Option<Artifact> {
    if name == "qwen2.5-0.5b-instruct-q4_k_m" {
        return Some(Artifact::Qwen);
    }
    MODELS
        .into_iter()
        .find(|a| name == format!("sha256:{}", a.digest()))
}
fn random() -> String {
    use ring::rand::{SecureRandom, SystemRandom};
    let mut bytes = [0; 32];
    SystemRandom::new().fill(&mut bytes).expect("OS randomness");
    bytes.iter().map(|v| format!("{v:02x}")).collect()
}
#[derive(Serialize, Deserialize)]
struct Keys {
    client: String,
    admin: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    roots: Vec<PathBuf>,
    port: u16,
    peer: SocketAddr,
    pool: Pool,
    host_mib: u64,
    device_mib: u64,
    retain_secs: u64,
}
impl Config {
    fn validate(&self) -> Result<()> {
        if self.port == 0
            || self.roots.is_empty()
            || self.roots.iter().any(|r| !r.is_absolute() || !r.is_dir())
            || !(1..=1048576).contains(&self.host_mib)
            || !(1..=1048576).contains(&self.device_mib)
            || self.retain_secs > 86400
            || !private_endpoint(self.peer)
        {
            return Err("invalid settings or model roots".into());
        }
        Ok(())
    }
    fn save(&self, state: &Path) -> Result<()> {
        self.validate()?;
        let mut file = tempfile::NamedTempFile::new_in(state)?;
        file.write_all(&serde_json::to_vec_pretty(self)?)?;
        file.as_file().sync_all()?;
        file.persist(state.join("config.local.json"))?;
        Ok(())
    }
}
#[derive(Parser)]
#[command(version)]
struct Args {
    #[arg(long, env = "CONCORD_HOME", global = true)]
    state: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Init {
        #[arg(long, required = true)]
        models: Vec<PathBuf>,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long)]
        peer: Option<SocketAddr>,
    },
    Serve,
    ClientKey,
    Status,
    Explain {
        id: String,
    },
    Cancel {
        id: String,
    },
    #[command(subcommand)]
    Peers(Peers),
    #[command(subcommand)]
    Models(Models),
    #[command(subcommand)]
    Config(Settings),
    Run {
        model: String,
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long)]
        peers: Option<String>,
        #[arg(long)]
        context: Option<u32>,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.)]
        temperature: f32,
        #[arg(long, default_value_t = 42)]
        seed: u32,
    },
    Benchmark {
        model: String,
    },
}
#[derive(Subcommand)]
enum Settings {
    Show,
    Set { field: String, value: String },
}
#[derive(Subcommand)]
enum Peers {
    List,
    Discover,
    Qualify { id: String },
    Export,
    Pair { fingerprint: String },
    Revoke { id: String },
}
#[derive(Subcommand)]
enum Models {
    List,
    Scan,
    Inspect { model: String },
    Share { model: String, policy: String },
}
fn state_dir() -> Result<PathBuf> {
    for name in ["LOCALAPPDATA", "XDG_STATE_HOME", "HOME"] {
        if let Some(p) = std::env::var_os(name) {
            return Ok(PathBuf::from(p).join(if name == "HOME" {
                ".local/state/concord"
            } else {
                "Concord"
            }));
        }
    }
    Err("specify --state".into())
}
fn input() -> Result<String> {
    let mut s = String::new();
    std::io::stdin().take(65537).read_to_string(&mut s)?;
    if s.len() > 65536 {
        return Err("input too long".into());
    }
    Ok(s)
}
fn main() -> Result<()> {
    let args = Args::parse();
    let state = args.state.map(Ok).unwrap_or_else(state_dir)?;
    if let Command::Init { models, port, peer } = args.command {
        let cfg = Config {
            roots: models
                .iter()
                .map(std::fs::canonicalize)
                .collect::<std::io::Result<_>>()?,
            port,
            peer: peer.unwrap_or((Ipv4Addr::LOCALHOST, 0).into()),
            pool: Pool::Cpu,
            host_mib: 1024,
            device_mib: 1024,
            retain_secs: 120,
        };
        cfg.validate()?;
        write_credentials(
            &state,
            serde_json::to_vec(&Keys {
                client: random(),
                admin: random(),
            })?,
        )?;
        cfg.save(&state)?;
        println!("Initialized. Run concord serve.");
        return Ok(());
    }
    let keys: Keys = serde_json::from_slice(&read_credentials(&state)?)?;
    let cfg: Config = serde_json::from_slice(&std::fs::read(state.join("config.local.json"))?)?;
    let base = format!("http://{}:{}", Ipv4Addr::LOCALHOST, cfg.port);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(630)))
        .http_status_as_error(false)
        .build()
        .into();
    let send =
        |method: &str, path: &str, data: Value, headers: Vec<(&str, String)>| -> Result<Value> {
            let url = format!("{base}/{path}");
            let key = if path.starts_with("admin/") {
                &keys.admin
            } else {
                &keys.client
            };
            let auth = format!("Bearer {key}");
            let mut response = match method {
                "GET" => agent.get(url).header("Authorization", auth).call()?,
                "DELETE" => agent.delete(url).header("Authorization", auth).call()?,
                _ => {
                    let mut req = agent.post(url).header("Authorization", auth);
                    for (k, v) in headers {
                        req = req.header(k, v)
                    }
                    req.send_json(data)?
                }
            };
            let mut body: Value = response.body_mut().read_json()?;
            if !response.status().is_success() {
                return Err(body.to_string().into());
            }
            // Qualification, discovery and inventory commands return bare arrays.
            if let (Some(object), Some(id)) =
                (body.as_object_mut(), response.headers().get("x-request-id"))
            {
                object.insert("request_id".into(), json!(id.to_str()?));
            }
            Ok(body)
        };
    let get = |p: &str| send("GET", p, Value::Null, vec![]);
    let admin = |v| send("POST", "admin/v1/control", v, vec![]);
    let result = match args.command {
        Command::Init { .. } => unreachable!(),
        Command::Serve => {
            cfg.validate()?;
            return tokio::runtime::Runtime::new()?.block_on(api::serve(cfg, keys, state));
        }
        Command::ClientKey => {
            println!("{}", keys.client);
            return Ok(());
        }
        Command::Config(Settings::Show) => serde_json::to_value(cfg)?,
        Command::Config(Settings::Set { field, value }) => {
            let mut obj = serde_json::to_value(cfg)?;
            obj[&field] = serde_json::from_str(&value).unwrap_or(Value::String(value));
            serde_json::from_value::<Config>(obj)?.save(&state)?;
            json!({"restart_required":true})
        }
        Command::Status => get("admin/v1/status")?,
        Command::Explain { id } => get(&format!("admin/v1/requests/{id}"))?,
        Command::Cancel { id } => send(
            "DELETE",
            &format!("admin/v1/requests/{id}"),
            Value::Null,
            vec![],
        )?,
        Command::Peers(op) => admin(match op {
            Peers::List => json!({"op":"list"}),
            Peers::Qualify { id } => json!({"op":"qualify","id":id}),
            Peers::Discover => json!({"op":"discover"}),
            Peers::Export => json!({"op":"export"}),
            Peers::Pair { fingerprint } => {
                json!({"op":"pair","fingerprint":fingerprint,"contact":serde_json::from_str::<Value>(&input()?)?["contact"]})
            }
            Peers::Revoke { id } => json!({"op":"revoke","id":id}),
        })?,
        Command::Models(Models::List) => get("v1/models")?,
        Command::Models(Models::Scan) => admin(json!({"op":"scan"}))?,
        Command::Models(Models::Inspect { model }) => admin(json!({"op":"inspect","model":model}))?,
        Command::Models(Models::Share { model, policy }) => admin(
            json!({"op":"share","model":model,"policy":serde_json::from_str(&policy).unwrap_or(Value::String(policy))}),
        )?,
        Command::Run {
            model,
            mode,
            peers,
            context,
            max_tokens,
            temperature,
            seed,
        } => {
            let mut h = vec![("x-concord-mode", mode)];
            if let Some(p) = peers {
                h.push(("x-concord-peers", p))
            }
            if let Some(n) = context {
                h.push(("x-concord-context", n.to_string()))
            }
            send(
                "POST",
                "v1/chat/completions",
                json!({"model":model,"messages":[{"role":"user","content":input()?}],"max_tokens":max_tokens,"temperature":temperature,"seed":seed}),
                h,
            )?
        }
        Command::Benchmark { model } => {
            let mut samples = vec![];
            for words in [1, 32, 128] {
                let start = Instant::now();
                let v = send(
                    "POST",
                    "v1/chat/completions",
                    json!({"model":model,"messages":[{"role":"user","content":"count ".repeat(words)}],"max_tokens":16}),
                    vec![],
                )?;
                samples.push(json!({"elapsed_ms":start.elapsed().as_millis(),"usage":v["usage"]}))
            }
            json!(samples)
        }
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
