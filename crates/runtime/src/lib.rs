//! Single-owner, synchronous span execution. Only cancellation is shared.
use std::{
    io,
    path::PathBuf,
    process::{Child, Command},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
mod direct;
mod process;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows::Mapping;
#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux::Mapping;

const CAP: usize = 10 << 20;
pub const WIDTH: usize = 896;
type Frame = [u64; 12];
const MAGIC: u64 = 0x434f4e430002;
static NEXT: AtomicU64 = AtomicU64::new(1);
fn bad(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn native() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/m1")
}
#[derive(Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);
impl Cancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release)
    }
    fn check(&self) -> io::Result<()> {
        if self.0.load(Ordering::Acquire) {
            Err(io::ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    }
}
enum Backend {
    Worker(process::Process),
    Direct(direct::Direct),
}
impl Backend {
    fn ptr(&mut self) -> *mut u8 {
        match self {
            Self::Worker(p) => p.slot.ptr,
            Self::Direct(d) => d.slot.as_mut_ptr(),
        }
    }
}
pub struct Session {
    backend: Option<Backend>,
    device: Device,
    generation: u64,
    request: u64,
    sequence: u64,
    cancel: Cancel,
    pub timeout: Duration,
    geometry: Geometry,
    budget: u64,
    span: Option<(u64, u64)>,
    position: u64,
}
#[derive(Debug, PartialEq)]
pub enum Output {
    Rows(Vec<f32>),
    Token(i32),
}
#[derive(Clone, Copy)]
pub enum Model {
    Qwen = 1,
    Tied = 2,
    Qwen32 = 3,
}
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub layers: u64,
    pub width: usize,
    pub vocab: u64,
    pub kv_bytes_per_layer: u64,
}
impl Model {
    pub const fn geometry(self) -> Geometry {
        match self {
            Self::Qwen | Self::Tied => Geometry {
                layers: 24,
                width: WIDTH,
                vocab: 151936,
                kv_bytes_per_layer: 1 << 20,
            },
            Self::Qwen32 => Geometry {
                layers: 64,
                width: 5120,
                vocab: 152064,
                kv_bytes_per_layer: 8 << 20,
            },
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Vulkan,
    Cuda,
}
/// Only an idle process worker can cross threads. Direct FFI state stays thread-local.
pub struct ParkedWorker(Session);
// SAFETY: construction below excludes direct native pointers. The only raw
// pointer in a worker points into its process-wide mapping, owned by its slot.
// The last exchange has completed and ownership moves exclusively on resume.
unsafe impl Send for ParkedWorker {}
/// A single CPU process bound to a local vocabulary. No stage weights or KV.
pub struct VocabularyWorker(ParkedWorker);
impl VocabularyWorker {
    pub fn new(path: &std::path::Path) -> io::Result<Self> {
        let mut worker = Session::worker()?;
        worker.local_artifact(path)?;
        Ok(Self(ParkedWorker(worker)))
    }
    pub fn count(&mut self, prompt: &str) -> io::Result<usize> {
        self.0.0.count_chat(prompt)
    }
    #[cfg(feature = "fault-tests")]
    pub fn test_kill(&mut self) -> io::Result<()> {
        self.0.0.test_kill()
    }
}

/// A dedicated process with no model or KV state. Every read queries the backend.
pub struct DeviceProbe {
    worker: ParkedWorker,
}
impl DeviceProbe {
    pub fn new(device: Device) -> io::Result<Self> {
        Ok(Self {
            worker: ParkedWorker(Session::worker_for(device)?),
        })
    }
    pub fn read(&mut self) -> io::Result<[u64; 2]> {
        self.worker.0.device_memory()
    }
    #[cfg(feature = "fault-tests")]
    pub fn test_kill(&mut self) -> io::Result<()> {
        self.worker.0.test_kill()
    }
}
impl ParkedWorker {
    /// Vocabulary lookup only. No forward pass or KV mutation.
    pub fn chat_length(&mut self, prompt: &str) -> io::Result<usize> {
        if !self.0.span.is_some_and(|(begin, _)| begin == 0) {
            return Err(bad("missing embeddings"));
        }
        // Count without materializing IDs in the bounded inference context.
        // A long request must leave the retained model usable.
        self.0.count_chat(prompt)
    }

    pub fn resume(self) -> Session {
        self.0
    }
}
impl Session {
    pub fn park(mut self) -> io::Result<ParkedWorker> {
        if !matches!(self.backend, Some(Backend::Worker(_))) || self.span.is_none() {
            return Err(bad("not a loaded worker"));
        }
        self.reset()?;
        Ok(ParkedWorker(self))
    }
    #[cfg(feature = "fault-tests")]
    pub fn test_kill(&mut self) -> io::Result<()> {
        match &mut self.backend {
            Some(Backend::Worker(p)) => p.test_kill(),
            _ => Err(bad("no worker")),
        }
    }
    pub fn worker() -> io::Result<Self> {
        Self::worker_for(Device::Cpu)
    }
    pub fn worker_for(device: Device) -> io::Result<Self> {
        let dir = if cfg!(feature = "bundle") {
            let exe = std::env::current_exe()?;
            let pool = match device {
                Device::Cpu => "cpu",
                Device::Vulkan => "vulkan",
                Device::Cuda => "cuda",
            };
            exe.parent()
                .ok_or_else(|| bad("missing executable directory"))?
                .join("workers")
                .join(pool)
        } else {
            match device {
                Device::Cpu => native(),
                Device::Vulkan => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/m4"),
                Device::Cuda => {
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/m4-cuda")
                }
            }
        };
        let cmd = Command::new(dir.join(format!("concord-worker{}", std::env::consts::EXE_SUFFIX)));
        let mut session = Self::start(Backend::Worker(process::Process::start(cmd)?))?;
        session.device = device;
        Ok(session)
    }
    pub fn direct_benchmark() -> io::Result<Self> {
        Self::start(Backend::Direct(direct::Direct::new()?))
    }
    fn start(b: Backend) -> io::Result<Self> {
        let mut s = Self {
            backend: Some(b),
            device: Device::Cpu,
            generation: NEXT.fetch_add(1, Ordering::Relaxed),
            request: 1,
            sequence: 0,
            cancel: Cancel::default(),
            timeout: Duration::from_secs(60),
            geometry: Model::Qwen.geometry(),
            budget: 1 << 30,
            span: None,
            position: 0,
        };
        s.command(1, [0; 3], &[], [0; 3])?;
        Ok(s)
    }
    pub fn cancellation(&self) -> Cancel {
        self.cancel.clone()
    }
    pub fn fenced(&self) -> bool {
        self.backend.is_none()
    }
    fn stop(&mut self, graceful: bool) -> io::Result<()> {
        self.cancel.cancel();
        if let Some(Backend::Worker(p)) = &mut self.backend {
            p.finish(graceful)?;
        }
        self.backend = None;
        Ok(())
    }
    pub fn cancel(&mut self) -> io::Result<()> {
        self.stop(false)
    }
    pub fn shutdown(mut self) -> io::Result<()> {
        self.command(8, [0; 3], &[], [0; 3])?;
        self.stop(true)
    }
    fn command(
        &mut self,
        op: u64,
        shape: [u64; 3],
        payload: &[u8],
        args: [u64; 3],
    ) -> io::Result<(u64, Vec<u8>)> {
        let result = self.exchange(op, shape, payload, args);
        if result.is_err() {
            self.stop(false)?;
        }
        result
    }
    fn exchange(
        &mut self,
        op: u64,
        [dtype, rows, cols]: [u64; 3],
        payload: &[u8],
        [first, end, arg]: [u64; 3],
    ) -> io::Result<(u64, Vec<u8>)> {
        let deadline = Instant::now()
            .checked_add(self.timeout)
            .ok_or_else(|| bad("timeout"))?;
        self.cancel.check()?;
        let b = self.backend.as_mut().ok_or_else(|| bad("fenced"))?;
        if payload.len() > CAP {
            return Err(bad("oversize"));
        }
        self.sequence += 1;
        let sent = [
            MAGIC,
            self.generation,
            self.request,
            self.sequence,
            op,
            dtype,
            rows,
            cols,
            payload.len() as u64,
            first,
            end,
            arg,
        ];
        let mut f = sent;
        // Exclusive &mut self owns the slot until the pipe write. Never borrow it
        // across the native call or read it again after a failed exchange.
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), b.ptr(), payload.len()) }
        match b {
            Backend::Worker(p) => p.exchange(&mut f, deadline, &self.cancel)?,
            Backend::Direct(d) => d.exchange(&mut f)?,
        }
        let [_, _, _, _, reply, t, r, c, n, _, _, aux] = f;
        if f[..4] != sent[..4] || reply != op | 0x100 || f[9..11] != sent[9..11] || n > CAP as u64 {
            return Err(bad("stale or corrupt reply"));
        }
        let g = self.geometry;
        let valid = match op {
            1 => aux == CAP as u64,
            2 => {
                aux > 0
                    && aux
                        <= if arg == Model::Qwen32 as u64 {
                            32 << 30
                        } else {
                            1 << 30
                        }
            }
            3 | 12 | 13 => aux > 0 && aux <= self.budget,
            15 | 20 => aux == arg,
            16 => self.span.is_some() && [t, r, c, n, aux] == [4, 1, 3, 24, 0],
            18 => [t, r, c, n, aux] == [4, 1, 2, 16, 0],
            19 => (1..=65536).contains(&aux) && [t, r, c, n] == [0; 4],
            17 => [t, r, c, n, aux] == [0; 5],
            4 | 10 => aux == 0 && t == 1 && (1..=2048).contains(&r) && c == 1 && n == 4 * r,
            11 => aux <= 1 && t == 3 && r == 1 && c == n && n <= 512,
            14 => {
                self.span.is_some_and(|(_, end)| end == g.layers)
                    && [t, r, c, n] == [2, 1, g.vocab, g.vocab * 4]
                    && aux == self.position + rows
                    && aux <= 2048
            }
            5 => {
                let head = self.span.ok_or_else(|| bad("no stage"))?.1 == self.geometry.layers;
                let expected = if head {
                    [1, 1, 1, 4]
                } else {
                    [2, rows, g.width as u64, rows * g.width as u64 * 4]
                };
                [t, r, c, n] == expected && aux == self.position + rows && aux <= 2048
            }
            6..=8 => aux == 0,
            9 => aux == 0 && f[5..9] == sent[5..9],
            _ => false,
        };
        if !valid || (matches!(op,1..=3|6..=8|12|13|15) && [t, r, c, n] != [0; 4]) {
            return Err(bad("reply dimensions"));
        }
        let mut data = vec![0; n as usize];
        // A matching acknowledgement transfers ownership back to this thread.
        unsafe { std::ptr::copy_nonoverlapping(b.ptr(), data.as_mut_ptr(), data.len()) }
        if (t == 2
            && data
                .as_chunks::<4>()
                .0
                .iter()
                .any(|v| !f32::from_le_bytes(*v).is_finite()))
            || (t == 1
                && data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|v| u32::from_le_bytes(*v) as u64 >= g.vocab))
        {
            return Err(bad("invalid values"));
        }
        Ok((aux, data))
    }
    /// Select a locally verified artifact. Never populate this from a peer message.
    pub fn local_artifact(&mut self, path: &std::path::Path) -> io::Result<()> {
        let name = path
            .to_str()
            .ok_or_else(|| bad("non UTF-8 artifact path"))?;
        if !path.is_absolute() || name.len() > 32768 || name.contains('\0') || self.span.is_some() {
            return Err(bad("invalid local artifact"));
        }
        self.command(17, [3, 1, name.len() as u64], name.as_bytes(), [0; 3])?;
        Ok(())
    }
    /// Free and installed bytes reported by the same backend that runs the worker.
    pub fn device_memory(&mut self) -> io::Result<[u64; 2]> {
        let kind = match self.device {
            Device::Cpu => return Err(bad("CPU has no discrete memory")),
            Device::Vulkan => 1,
            Device::Cuda => 2,
        };
        let (_, data) = self.command(18, [0; 3], &[], [0, 0, kind])?;
        let values: [u64; 2] = bytemuck::pod_read_unaligned(&data);
        if values[1] == 0 || values[0] > values[1] {
            return Err(bad("invalid backend memory observation"));
        }
        Ok(values)
    }
    pub fn inspect(&mut self, model: Model, first: u64, end: u64) -> io::Result<u64> {
        Ok(self.command(2, [0; 3], &[], [first, end, model as u64])?.0)
    }
    /// Per-load cap for the audited backend allocations. Defaults to one GiB after unload.
    pub fn set_budget(&mut self, bytes: u64) -> io::Result<()> {
        self.command(15, [0; 3], &[], [0, 0, bytes])?;
        self.budget = bytes;
        Ok(())
    }
    pub fn load(&mut self, model: Model, first: u64, end: u64) -> io::Result<u64> {
        let op = match self.device {
            Device::Cpu => 3,
            Device::Vulkan => 12,
            Device::Cuda => 13,
        };
        let bytes = self.command(op, [0; 3], &[], [first, end, model as u64])?.0;
        self.geometry = model.geometry();
        self.span = Some((first, end));
        self.position = 0;
        Ok(bytes)
    }
    /// Backend weights, KV and compute bytes reported by llama.cpp, excluding host overhead.
    pub fn allocations(&mut self) -> io::Result<[u64; 3]> {
        let (_, data) = self.command(16, [0; 3], &[], [0; 3])?;
        let values: [u64; 3] = bytemuck::pod_read_unaligned(&data);
        let (begin, end) = self.span.unwrap();
        if values[0] == 0
            || values[1] != (end - begin) * self.geometry.kv_bytes_per_layer
            || values.iter().map(|&v| v as u128).sum::<u128>() > self.budget as u128
        {
            self.stop(false)?;
            return Err(bad("invalid backend allocations"));
        }
        Ok(values)
    }
    pub fn reset(&mut self) -> io::Result<()> {
        self.request += 1;
        self.command(6, [0; 3], &[], [0; 3])?;
        self.position = 0;
        Ok(())
    }
    pub fn unload(&mut self) -> io::Result<()> {
        self.command(7, [0; 3], &[], [0; 3])?;
        self.budget = 1 << 30;
        self.span = None;
        self.request += 1;
        Ok(())
    }
    pub fn tokenize(&mut self, text: &str) -> io::Result<Vec<i32>> {
        let (_, v) = self.command(4, [3, 1, text.len() as u64], text.as_bytes(), [0; 3])?;
        Ok(bytemuck::pod_collect_to_vec(&v))
    }
    pub fn sample_with(&mut self, temperature: f32, top_p: f32, seed: u32) -> io::Result<()> {
        self.command(
            20,
            [0; 3],
            &[],
            [
                temperature.to_bits() as u64,
                top_p.to_bits() as u64,
                seed as u64,
            ],
        )?;
        Ok(())
    }
    fn chat_text(prompt: &str) -> io::Result<String> {
        if prompt.contains("<|") || prompt.len() > 60000 {
            return Err(bad("invalid prompt"));
        }
        let default = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.";
        let mut text = String::new();
        let mut turn = |role: &str, content: &str| -> io::Result<()> {
            if content.contains("<|") || content.contains('\0') {
                return Err(bad("invalid message"));
            }
            text.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            Ok(())
        };
        if let Some(data) = prompt.strip_prefix('\0') {
            let messages: Vec<(String, String)> =
                serde_json::from_str(data).map_err(|_| bad("invalid conversation"))?;
            let offset = usize::from(messages.first().is_some_and(|m| m.0 == "system"));
            if messages.len() > 256 || (messages.len() - offset).is_multiple_of(2) {
                return Err(bad("expected final user turn"));
            }
            turn("system", if offset == 1 { &messages[0].1 } else { default })?;
            for (i, (role, content)) in messages[offset..].iter().enumerate() {
                if role != if i % 2 == 0 { "user" } else { "assistant" } {
                    return Err(bad("turn order"));
                }
                turn(role, content)?;
            }
        } else {
            turn("system", default)?;
            turn("user", prompt)?;
        }
        text.push_str("<|im_start|>assistant\n");
        if text.len() > 65536 {
            return Err(bad("conversation too large"));
        }
        Ok(text)
    }
    /// Encode validated, typed turns for the peer prompt field. Plain user text
    /// is never spliced into template markers.
    pub fn conversation(messages: &[(String, String)]) -> io::Result<String> {
        let prompt = format!("\0{}", serde_json::to_string(messages)?);
        Self::chat_text(&prompt)?;
        Ok(prompt)
    }
    pub fn count_chat(&mut self, prompt: &str) -> io::Result<usize> {
        let text = Self::chat_text(prompt)?;
        Ok(self
            .command(19, [3, 1, text.len() as u64], text.as_bytes(), [0; 3])?
            .0 as usize)
    }
    pub fn chat(&mut self, prompt: &str) -> io::Result<Vec<i32>> {
        let text = Self::chat_text(prompt)?;
        let (_, v) = self.command(10, [3, 1, text.len() as u64], text.as_bytes(), [0; 3])?;
        Ok(bytemuck::pod_collect_to_vec(&v))
    }
    pub fn piece(&mut self, id: i32) -> io::Result<(Vec<u8>, bool)> {
        let (eos, v) = self.command(11, [1, 1, 1], &id.to_le_bytes(), [0; 3])?;
        Ok((v, eos == 1))
    }
    pub fn tokens(&mut self, ids: &[i32]) -> io::Result<Output> {
        self.forward(1, ids.len(), 1, bytemuck::cast_slice(ids))
    }
    pub fn rows(&mut self, v: &[f32]) -> io::Result<Output> {
        self.forward(
            2,
            v.len() / self.geometry.width,
            self.geometry.width,
            bytemuck::cast_slice(v),
        )
    }
    /// Qualification only. Scores stay on the projection host.
    pub fn scores(&mut self, input: ScoreInput<'_>) -> io::Result<Vec<f32>> {
        let (shape, payload): (_, &[u8]) = match input {
            ScoreInput::Tokens(v) => ([1, v.len() as u64, 1], bytemuck::cast_slice(v)),
            ScoreInput::Rows(v) => (
                [
                    2,
                    (v.len() / self.geometry.width) as u64,
                    self.geometry.width as u64,
                ],
                bytemuck::cast_slice(v),
            ),
        };
        let (pos, data) = self.command(14, shape, payload, [0; 3])?;
        self.position = pos;
        Ok(bytemuck::pod_collect_to_vec(&data))
    }
    fn forward(&mut self, t: u64, r: usize, c: usize, v: &[u8]) -> io::Result<Output> {
        let (pos, data) = self.command(5, [t, r as u64, c as u64], v, [0; 3])?;
        self.position = pos;
        if self.span.unwrap().1 == self.geometry.layers {
            Ok(Output::Token(bytemuck::pod_read_unaligned(&data)))
        } else {
            Ok(Output::Rows(bytemuck::pod_collect_to_vec(&data)))
        }
    }
    pub fn transfer(&mut self, v: &[f32]) -> io::Result<Vec<f32>> {
        let (_, data) = self.command(
            9,
            [2, (v.len() / WIDTH) as u64, WIDTH as u64],
            bytemuck::cast_slice(v),
            [0; 3],
        )?;
        Ok(bytemuck::pod_collect_to_vec(&data))
    }
}

pub enum ScoreInput<'a> {
    Tokens(&'a [i32]),
    Rows(&'a [f32]),
}

#[cfg(test)]
mod tests;
