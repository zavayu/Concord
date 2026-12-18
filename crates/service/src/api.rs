use super::*;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path as Param, Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    sync::{Arc, Mutex},
};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;

pub(crate) type Shared = Arc<App>;
pub(crate) struct App {
    pub peer: Peer,
    pub scheduler: Scheduler,
    keys: Keys,
    cfg: Config,
    pub slots: Arc<Semaphore>,
    pub traces: Mutex<Traces>,
    control: Mutex<()>,
}
#[derive(Default)]
pub(crate) struct Traces {
    pub active: HashMap<String, QueueOptions>,
    pub recent: VecDeque<(String, Value)>,
}
pub fn failure(status: u16, code: &str, msg: &str, id: &str) -> Response {
    let kind = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let error = json!({"error":{"type":kind,"code":code,"message":msg,"request_id":id}});
    let mut r = (StatusCode::from_u16(status).unwrap(), Json(error)).into_response();
    if status == 429 {
        r.headers_mut().insert("retry-after", "1".parse().unwrap());
    }
    r
}
async fn auth(State(app): State<Shared>, mut req: Request, next: Next) -> Response {
    let id = format!("chatcmpl-{}", random());
    let headers = req.headers();
    let key = if req.uri().path().starts_with("/admin/") {
        &app.keys.admin
    } else {
        &app.keys.client
    };
    let supplied = headers
        .get("authorization")
        .map_or(&[][..], |v| v.as_bytes());
    let mut r = if headers.contains_key("origin") {
        failure(403, "origin", "Browser access disabled", &id)
    } else if !bool::from(supplied.ct_eq(format!("Bearer {key}").as_bytes())) {
        failure(
            401,
            "authentication",
            "Provide the correct scoped bearer credential",
            &id,
        )
    } else {
        req.extensions_mut().insert(id.clone());
        next.run(req).await
    };
    if r.status() == StatusCode::PAYLOAD_TOO_LARGE {
        r = failure(413, "size", "Reduce request body to 128 KiB", &id);
    }
    r.headers_mut().insert("x-request-id", id.parse().unwrap());
    r.headers_mut()
        .insert("cache-control", "no-store".parse().unwrap());
    r
}
async fn status(State(a): State<Shared>) -> Json<Value> {
    let s = a.peer.pool_status();
    let resources = a.peer.resources(a.peer.id()).ok();
    let t = a.traces.lock().unwrap();
    let recent = t
        .recent
        .iter()
        .map(|(id, v)| (id, &v["state"]))
        .collect::<Vec<_>>();
    Json(json!({
        "id":a.peer.id(),"peers":a.peer.ids(),"resources":resources,
        "queued":s.queued,"exclusive":s.exclusive,
        "live":{"host":s.live.host,"device":s.live.device},
        "pending":{"host":s.pending.host,"device":s.pending.device},
        "active":t.active.keys().collect::<Vec<_>>(),"recent":recent
    }))
}
async fn trace(
    State(a): State<Shared>,
    Param(id): Param<String>,
    method: axum::http::Method,
    axum::Extension(rid): axum::Extension<String>,
) -> Response {
    let t = a.traces.lock().unwrap();
    if let Some(q) = t.active.get(&id) {
        if method == "DELETE" {
            q.cancel();
        }
        return Json(json!({"id":id,"state":if q.cancelled.load(std::sync::atomic::Ordering::Acquire){"cancelling"}else{"active"}})).into_response();
    }
    if let Some((_, v)) = t.recent.iter().find(|(k, _)| k == &id) {
        return Json(v.clone()).into_response();
    }
    failure(
        404,
        "unknown_request",
        "Check request ID or retention window",
        &rid,
    )
}
async fn models(State(a): State<Shared>, axum::Extension(id): axum::Extension<String>) -> Response {
    let Ok(permit) = a.slots.clone().try_acquire_owned() else {
        return failure(429, "busy", "Retry later", &id);
    };
    let rows = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        a.peer
            .ids()
            .iter()
            .filter_map(|id| a.peer.visible_inventory(id).ok())
            .flat_map(|v| v.models)
            .map(|m| m.id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|name| json!({"id":name,"object":"model","created":0,"owned_by":"concord"}))
            .collect::<Vec<_>>()
    })
    .await;
    match rows {
        Ok(rows) => Json(json!({"object":"list","data":rows})).into_response(),
        Err(_) => failure(503, "inventory", "Retry inventory query", &id),
    }
}
fn operate(a: &App, v: Value) -> Result<Value> {
    let p = &a.peer;
    let field = |k: &str| v[k].as_str().ok_or("missing parameter");
    let model = || resolve(field("model")?).ok_or("unknown model");
    match field("op")? {
        "list" => return Ok(json!(p.ids())),
        "export" => return Ok(json!({"contact":p.contact().export(),"fingerprint":p.id()})),
        "pair" => p.enroll(
            Contact::import(serde_json::from_value(v["contact"].clone())?)?,
            field("fingerprint")?,
        )?,
        "qualify" => {
            let id = field("id")?;
            if a.cfg.pool != Pool::Vulkan || p.resources(id)?.pool != Pool::Cuda {
                return Err("requires a Vulkan coordinator and a CUDA peer".into());
            }
            let mut checks = Vec::new();
            for (first, case, cut) in [
                (true, Case::Ocean, 14),
                (false, Case::Ocean, 12),
                (false, Case::Long, 12),
            ] {
                let result = p.qualify(id, Pool::Cuda, first, case, cut)?;
                let accepted = result.accepted;
                checks.push(result);
                if !accepted {
                    break;
                }
            }
            return Ok(json!(checks));
        }
        "revoke" => p.revoke(field("id")?)?,
        "scan" => {
            p.reconcile(&a.cfg.roots)?;
        }
        "inspect" => {
            let m = model()?;
            return Ok(json!(
                p.ids()
                    .iter()
                    .filter_map(|id| {
                        let info = p
                            .visible_inventory(id)
                            .ok()?
                            .models
                            .into_iter()
                            .find(|item| item.artifact == m)?;
                        Some(json!({"peer":id,"model":info,"resources":p.resources(id).ok()}))
                    })
                    .collect::<Vec<_>>()
            ));
        }
        "share" => {
            let m = model()?;
            let mut rules = p.rules();
            rules.retain(|(a, _)| *a != m);
            rules.push((m, serde_json::from_value(v["policy"].clone())?));
            p.set_rules(rules)?;
        }
        "discover" => {
            let d = p.discover()?;
            let until = Instant::now() + Duration::from_secs(3);
            let mut found = vec![];
            while Instant::now() < until {
                if let Some(Candidate::Found(name, addresses)) =
                    d.next_candidate(until.saturating_duration_since(Instant::now()))?
                {
                    found.push(json!({"name":name,"addresses":addresses}));
                }
            }
            return Ok(json!(found));
        }
        _ => return Err("unknown operation".into()),
    }
    Ok(json!({"ok":true}))
}
async fn control(
    State(a): State<Shared>,
    axum::Extension(id): axum::Extension<String>,
    body: Bytes,
) -> Response {
    let Ok(v) = serde_json::from_slice(&body) else {
        return failure(400, "invalid", "Invalid control request", &id);
    };
    match tokio::task::spawn_blocking(move || {
        let _guard = a.control.try_lock().map_err(|_| "busy")?;
        operate(&a, v)
    })
    .await
    {
        Ok(Ok(v)) => Json(v).into_response(),
        _ => failure(
            409,
            "control",
            "Check operation, peer pin, policy or concurrent activity",
            &id,
        ),
    }
}
pub async fn serve(cfg: Config, keys: Keys, state: PathBuf) -> Result<()> {
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, cfg.port)).await?;
    let peer = Peer::bind_persistent(cfg.pool, MODELS.to_vec(), true, cfg.peer, &state)?;
    let mut limits = Limits::default();
    limits.host.cap = cfg.host_mib << 20;
    limits.device.cap = cfg.device_mib << 20;
    peer.configure_limits(limits)?;
    let _watch = peer.watch_models(&cfg.roots, Duration::from_secs(60))?;
    peer.retain_for(Duration::from_secs(cfg.retain_secs));
    let app = Arc::new(App {
        peer,
        scheduler: Scheduler::default(),
        keys,
        cfg,
        slots: Arc::new(Semaphore::new(12)),
        traces: Mutex::default(),
        control: Mutex::default(),
    });
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat::complete))
        .route("/admin/v1/status", get(status))
        .route("/admin/v1/control", post(control))
        .route("/admin/v1/requests/{id}", get(trace).delete(trace))
        .layer(axum::extract::DefaultBodyLimit::max(128 * 1024))
        .layer(middleware::from_fn_with_state(app.clone(), auth))
        .with_state(app);
    eprintln!("Concord ready");
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
