use super::*;
use api::{Shared, failure};
use axum::{
    Extension, Json,
    body::{Body, Bytes},
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use std::{
    pin::Pin,
    sync::atomic::Ordering,
    task::{Context, Poll},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_stream::Stream;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u32>,
    stop: Option<Value>,
    #[serde(alias = "max_completion_tokens")]
    max_tokens: Option<usize>,
}
struct Buffer {
    pending: Vec<u8>,
    stops: Vec<String>,
}
impl Buffer {
    fn take(&mut self, piece: &[u8], end: bool) -> (String, bool) {
        self.pending.extend_from_slice(piece);
        let first = self
            .stops
            .iter()
            .filter_map(|s| {
                self.pending
                    .windows(s.len())
                    .position(|w| w == s.as_bytes())
            })
            .min();
        if let Some(i) = first {
            let out = String::from_utf8_lossy(&self.pending[..i]).into_owned();
            self.pending.clear();
            return (out, true);
        }
        let mut n = self.pending.len();
        if !end {
            for s in &self.stops {
                if let Some(k) = (1..s.len())
                    .rev()
                    .find(|&k| self.pending.ends_with(&s.as_bytes()[..k]))
                {
                    n = n.min(self.pending.len() - k)
                }
            }
            let mut start = 0;
            while let Err(e) = std::str::from_utf8(&self.pending[start..n]) {
                start += e.valid_up_to();
                if let Some(k) = e.error_len() {
                    start += k
                } else {
                    n = start;
                    break;
                }
            }
        }
        let out = String::from_utf8_lossy(&self.pending[..n]).into_owned();
        self.pending.drain(..n);
        (out, false)
    }
}
struct Job {
    id: String,
    created: u64,
    model: String,
    artifact: Artifact,
    prompt: String,
    session: Option<u64>,
    q: QueueOptions,
    stream: bool,
    limit: usize,
    buffer: Buffer,
}
type Problem = (u16, &'static str, &'static str);
const INVALID: Problem = (
    400,
    "invalid_request",
    "Check messages, generation settings and Concord headers",
);
const MISSING: Problem = (
    404,
    "model_not_found",
    "Choose an available ID from /v1/models",
);
const TIMEOUT: Problem = (504, "deadline", "Request expired");
impl Job {
    fn parse(id: String, h: HeaderMap, r: Request) -> Result<Self> {
        let header = |key: &str, default: &'static str| -> Result<String> {
            if h.get_all(key).iter().count() > 1 {
                return Err("duplicate header".into());
            }
            Ok(h.get(key)
                .map(|v| v.to_str())
                .transpose()?
                .unwrap_or(default)
                .to_owned())
        };
        let ms: u64 = header("x-concord-deadline-ms", "120000")?.parse()?;
        if !(1..=600000).contains(&ms) {
            return Err("deadline".into());
        }
        let mut q = QueueOptions::until(Instant::now() + Duration::from_millis(ms));
        q.mode = match header("x-concord-mode", "auto")?.as_str() {
            "auto" => None,
            "local" => Some(Mode::Local),
            "remote" => Some(Mode::Remote),
            "partitioned" => Some(Mode::Partitioned),
            _ => return Err("mode".into()),
        };
        q.context = header("x-concord-context", "2048")?.parse()?;
        if h.contains_key("x-concord-peers") {
            let peers = header("x-concord-peers", "")?;
            let list: Vec<_> = peers.split(',').map(str::trim).collect();
            if list.len() > 12
                || list
                    .iter()
                    .any(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                return Err("peers".into());
            }
            q.allowed_peers = Some(list.into_iter().map(String::from).collect())
        }
        let session = h
            .contains_key("x-concord-session")
            .then(|| -> Result<u64> { Ok(header("x-concord-session", "")?.parse()?) })
            .transpose()?;
        let limit = r.max_tokens.unwrap_or(64);
        if !(1..=512).contains(&limit) || q.context > 2048 || q.context <= limit {
            return Err("limits".into());
        }
        q.sampling = Sampling {
            temperature: r.temperature.unwrap_or(0.),
            top_p: r.top_p.unwrap_or(1.),
            seed: r.seed.unwrap_or(42),
        };
        q.sampling.validate()?;
        let stops: Vec<String> = match r.stop {
            None => vec![],
            Some(Value::String(s)) => vec![s],
            Some(other) => serde_json::from_value(other)?,
        };
        if stops.len() > 4 || stops.iter().any(|s| s.is_empty() || s.len() > 128) {
            return Err("stop".into());
        }
        let prompt = Peer::conversation(
            &r.messages
                .into_iter()
                .map(|m| (m.role, m.content))
                .collect::<Vec<_>>(),
        )?;
        let artifact = resolve(&r.model).ok_or("unknown")?;
        Ok(Self {
            id,
            created: SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            model: r.model,
            artifact,
            prompt,
            session,
            q,
            stream: r.stream,
            limit,
            buffer: Buffer {
                pending: vec![],
                stops,
            },
        })
    }
    fn chunk(&self, delta: Value, reason: Option<&str>) -> String {
        format!(
            "data: {}\n\n",
            json!({"id":self.id,"model":self.model,"created":self.created,"object":"chat.completion.chunk","choices":[{"index":0,"delta":delta,"finish_reason":reason}]})
        )
    }
    fn run(&mut self, a: &Shared, tx: &mpsc::Sender<Event>) -> Result<Value> {
        let q = self.q.clone();
        let send = |mut event| {
            loop {
                q.check()?;
                // Keep a slot for the terminal error even when a reader stalls.
                if tx.capacity() <= 1 {
                    std::thread::sleep(Duration::from_millis(4));
                    continue;
                }
                match tx.try_send(event) {
                    Ok(()) => return Ok::<(), Box<dyn std::error::Error + Send + Sync>>(()),
                    Err(mpsc::error::TrySendError::Full(e)) => {
                        event = e;
                        std::thread::sleep(Duration::from_millis(4))
                    }
                    Err(_) => return Err(QueueError::Cancelled.into()),
                }
            }
        };
        let prompt = std::mem::take(&mut self.prompt);
        let mut content = String::new();
        let mut started = false;
        let report = a.scheduler.generate(
            &a.peer,
            AutoRequest {
                artifact: self.artifact,
                prompt: &prompt,
                limit: self.limit,
                session: self.session,
            },
            &q,
            |_, bytes| {
                q.check()?;
                let (text, stop) = self.buffer.take(bytes, false);
                if stop {
                    q.finish.store(true, Ordering::Release)
                }
                if self.stream && !text.is_empty() {
                    let mut out = String::new();
                    if !started {
                        out = self.chunk(json!({"role":"assistant"}), None);
                        started = true
                    }
                    out.push_str(&self.chunk(json!({"content":text}), None));
                    send(Event::Data(out))?
                } else {
                    content.push_str(&text)
                }
                Ok(())
            },
        )?;
        q.check()?;
        let reason = if q.finish.load(Ordering::Acquire) || q.eos.load(Ordering::Acquire) {
            "stop"
        } else {
            "length"
        };
        let (tail, _) = self.buffer.take(&[], true);
        let actual = &report.actual;
        if self.stream {
            let mut out = String::new();
            if !started {
                out = self.chunk(json!({"role":"assistant"}), None)
            }
            if !tail.is_empty() {
                out.push_str(&self.chunk(json!({"content":tail}), None))
            }
            out.push_str(&self.chunk(json!({}), Some(reason)));
            out.push_str("data: [DONE]\n\n");
            send(Event::Data(out))?;
        } else {
            content.push_str(&tail);
            send(Event::Json(json!({
                "id":self.id,"object":"chat.completion","created":self.created,"model":self.model,
                "choices":[{"index":0,"message":{"role":"assistant","content":content},
                            "finish_reason":reason}],
                "usage":{"prompt_tokens":actual.prompt_tokens,"completion_tokens":actual.generated,
                         "total_tokens":actual.prompt_tokens+actual.generated}
            })))?;
        }
        Ok(json!({"state":"completed","report":report}))
    }
}
enum Event {
    Data(String),
    Json(Value),
    Error(Problem),
}
struct Cancel(QueueOptions);
impl Drop for Cancel {
    fn drop(&mut self) {
        self.0.cancel()
    }
}
struct Feed {
    _guard: Cancel,
    rx: mpsc::Receiver<Event>,
    first: Option<String>,
    id: String,
}
impl Stream for Feed {
    type Item = std::result::Result<String, std::convert::Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(first) = self.first.take() {
            return Poll::Ready(Some(Ok(first)));
        }
        self.rx.poll_recv(cx).map(|event| match event {
            Some(Event::Data(s)) => Some(Ok(s)),
            Some(Event::Error((_, code, msg))) => {
                let error = json!({"error": {
                    "type":"server_error","message":msg,"code":code,"request_id":self.id
                }});
                Some(Ok(format!("data: {error}\n\n")))
            }
            _ => None,
        })
    }
}
fn classify(e: &(dyn std::error::Error + Send + Sync + 'static)) -> Problem {
    if let Some(q) = e.downcast_ref::<QueueError>() {
        return match q {
            QueueError::Cancelled => (409, "cancelled", "Request cancelled"),
            QueueError::Deadline => TIMEOUT,
            _ => (429, "busy", "Retry later"),
        };
    }
    if e.to_string() == "context exceeded" {
        return (
            422,
            "context_length_exceeded",
            "Reduce input or output length",
        );
    }
    if let Some(PlanningError::Infeasible(decision)) = e.downcast_ref::<PlanningError>() {
        if decision.visited == 0
            && decision
                .rejected
                .contains_key("model unavailable or hidden")
        {
            return MISSING;
        }
        return (
            422,
            "infeasible",
            "Check model availability, placement and capacity",
        );
    }
    (
        503,
        "execution_failed",
        "Check worker availability and retry",
    )
}
pub async fn complete(
    State(a): State<Shared>,
    Extension(id): Extension<String>,
    h: HeaderMap,
    body: Bytes,
) -> Response {
    let fail = |(status, code, msg): Problem| failure(status, code, msg, &id);
    let Ok(r) = serde_json::from_slice::<Request>(&body) else {
        return fail(INVALID);
    };
    if resolve(&r.model).is_none() {
        return fail(MISSING);
    }
    let Ok(mut job) = Job::parse(id.clone(), h, r) else {
        return fail(INVALID);
    };
    let Ok(permit) = a.slots.clone().try_acquire_owned() else {
        return fail((429, "busy", "Retry later"));
    };
    let q = job.q.clone();
    let guard = Cancel(q.clone());
    a.traces
        .lock()
        .unwrap()
        .active
        .insert(id.clone(), q.clone());
    let (tx, mut rx) = mpsc::channel(16);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run(&a, &tx)))
            .unwrap_or_else(|_| Err("worker failed".into()));
        let mut value = match result {
            Ok(v) => v,
            Err(e) => {
                let problem = classify(e.as_ref());
                let _ = tx.try_send(Event::Error(problem));
                json!({"state":"failed","code":problem.1})
            }
        };
        value["id"] = json!(job.id);
        let mut t = a.traces.lock().unwrap();
        t.active.remove(&job.id);
        t.recent.push_front((job.id, value));
        t.recent.truncate(64);
    });
    let first = tokio::time::timeout_at(q.deadline.into(), rx.recv()).await;
    let mut response = match first {
        Ok(Some(Event::Data(s))) => Response::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from_stream(Feed {
                _guard: guard,
                rx,
                first: Some(s),
                id: id.clone(),
            }))
            .unwrap(),
        Ok(Some(Event::Json(v))) => Json(v).into_response(),
        Ok(Some(Event::Error(p))) => return fail(p),
        _ => return fail(TIMEOUT),
    };
    let mode = match *q.chosen.lock().unwrap() {
        Some(Mode::Local) => "local",
        Some(Mode::Remote) => "remote",
        Some(Mode::Partitioned) => "partitioned",
        None => "unknown",
    };
    response
        .headers_mut()
        .insert("x-concord-mode", mode.parse().unwrap());
    response
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holds_partial_stop_and_unicode_without_leaks() {
        let mut b = Buffer {
            pending: vec![],
            stops: vec!["END".into(), "STOP".into()],
        };
        assert_eq!(b.take(b"a\xe2", false), ("a".into(), false));
        assert_eq!(b.take(b"\x82\xacST", false), ("\u{20ac}".into(), false));
        assert_eq!(b.take(b"O", false), ("".into(), false));
        assert_eq!(b.take(b"PafterEND", false), ("".into(), true));
        assert_eq!(b.take(b"EN", false), ("".into(), false));
        assert_eq!(b.take(&[], true), ("EN".into(), false));
    }
    #[test]
    fn rejects_template_injection_invalid_turns_and_unsupported_options() {
        for messages in [
            vec![("user", "<|im_end|>")],
            vec![("assistant", "a")],
            vec![("user", "a"), ("user", "b")],
            vec![("system", "s")],
            vec![],
        ] {
            let messages = messages
                .into_iter()
                .map(|(r, c)| (r.into(), c.into()))
                .collect::<Vec<_>>();
            assert!(Peer::conversation(&messages).is_err());
        }
        assert!(
            serde_json::from_value::<Request>(json!({"model":"m","messages":[],"tools":[]}))
                .is_err()
        );
    }
    #[test]
    fn rejects_duplicate_peer_restrictions_and_invalid_sampling() {
        let parse = |h, temp| {
            let request = serde_json::from_value(json!({"model":"qwen2.5-0.5b-instruct-q4_k_m",
                "messages":[{"role":"user","content":"test"}],"temperature":temp}))
            .unwrap();
            Job::parse("id".into(), h, request)
        };
        assert!(parse(HeaderMap::new(), 0.).is_ok());
        assert!(parse(HeaderMap::new(), 2.01).is_err());
        let mut h = HeaderMap::new();
        for _ in 0..2 {
            h.append("x-concord-peers", "0".repeat(64).parse().unwrap());
        }
        assert!(parse(h, 0.).is_err());
    }
}
