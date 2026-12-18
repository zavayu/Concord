use super::*;
pub const VERSION: u16 = 5;
const MAX: usize = 96 * 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    pub version: u16,
    pub seq: u64,
    pub binding: String,
    pub msg: Msg,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Msg {
    TokenCount {
        artifact: Artifact,
        text: String,
    },
    LinkProfile {
        target: String,
    },
    LinkResult(Profile),
    Inspect(Artifact),
    Inspection(Option<Box<(Inventory, Resources)>>),
    Resources,
    ResourceReport(Resources),
    SyncInventory(Option<String>),
    Delta {
        base: String,
        revision: String,
        removed: Vec<String>,
        updated: Vec<ModelInfo>,
    },
    InventoryRequest {
        known: Option<String>,
    },
    InventoryResult(Option<Inventory>),
    Trial(Trial),
    CapacityHello,
    CapacityMismatch,
    CapacityLink,
    CapacityWaiting,
    CapacityInfo {
        allocations: [u64; 3],
        load_us: u64,
    },
    CapacityGate(bool),
    Qualify(qualification::Check),
    Evidence(qualification::Evidence),
    Hello {
        plan: Plan,
    },
    Busy,
    Held(u64),
    Commit(u64),
    Renew(u64),
    Load,
    Ready {
        bytes: u64,
    },
    Link,
    Wire,
    Ok,
    Prompt(String),
    Count(usize),
    Step {
        prefill: bool,
        pos: usize,
        rows: usize,
        token: Option<i32>,
    },
    Tensor {
        pos: usize,
        rows: usize,
        width: usize,
        bytes: usize,
        format: String,
    },
    Done {
        position: usize,
        result: Option<Piece>,
    },
    Finish,
    Released(Stats),
    Ping,
    Probe,
}
#[derive(Serialize, Deserialize)]
pub struct Piece {
    pub id: i32,
    pub text: Vec<u8>,
    pub eos: bool,
}

pub struct Pipe {
    pub peer: String,
    pub io: Box<dyn tls::Duplex>,
    pub binding: String,
    sent: u64,
    received: u64,
    pub headers: usize,
    pub interrupt: Option<Arc<AtomicBool>>,
}
impl Pipe {
    pub fn new(peer: String, io: Box<dyn tls::Duplex>) -> Self {
        Self {
            peer,
            io,
            binding: String::new(),
            sent: 0,
            received: 0,
            headers: 0,
            interrupt: None,
        }
    }
    pub fn send(&mut self, msg: Msg) -> Result<()> {
        self.sent += 1;
        let b = serde_json::to_vec(&Envelope {
            version: VERSION,
            seq: self.sent,
            binding: self.binding.clone(),
            msg,
        })?;
        ensure(b.len() <= MAX, "large header")?;
        let mut out = (b.len() as u32).to_be_bytes().to_vec();
        out.extend(b);
        self.headers += out.len();
        self.io.write_all(&out)?;
        self.io.flush()?;
        Ok(())
    }
    pub fn recv(&mut self) -> Result<Msg> {
        let mut len = [0; 4];
        self.io.read_exact(&mut len)?;
        let n = u32::from_be_bytes(len) as usize;
        ensure((1..=MAX).contains(&n), "invalid header length")?;
        self.headers += 4 + n;
        let mut b = vec![0; n];
        self.io.read_exact(&mut b)?;
        let e: Envelope = serde_json::from_slice(&b)?;
        ensure(
            e.version == VERSION && e.seq == self.received + 1,
            "version or sequence",
        )?;
        if self.received == 0 && self.binding.is_empty() {
            self.binding = e.binding;
        } else {
            ensure(e.binding == self.binding, "wrong plan")?;
        }
        self.received += 1;
        Ok(e.msg)
    }
    pub fn expect_ok(&mut self) -> Result<()> {
        ensure(matches!(self.recv()?, Msg::Ok), "expected acknowledgement")
    }
    pub fn put_rows(&mut self, pos: usize, v: &[f32]) -> Result<()> {
        self.send_rows(pos, v, Model::Qwen)
    }
    pub fn send_rows(&mut self, pos: usize, v: &[f32], model: Model) -> Result<()> {
        let width = model.geometry().width;
        ensure(
            v.len().is_multiple_of(width)
                && (1..=512).contains(&(v.len() / width))
                && v.iter().all(|x| x.is_finite()),
            "invalid outgoing rows",
        )?;
        let raw = bytemuck::cast_slice(v);
        self.send(Msg::Tensor {
            pos,
            rows: v.len() / width,
            width,
            bytes: raw.len(),
            format: "f32le".into(),
        })?;
        self.io.write_all(raw)?;
        self.io.flush()?;
        Ok(())
    }
    pub fn get_rows(&mut self, position: usize, count: usize) -> Result<Vec<f32>> {
        self.receive_rows(position, count, Model::Qwen)
    }
    pub fn receive_rows(
        &mut self,
        position: usize,
        count: usize,
        model: Model,
    ) -> Result<Vec<f32>> {
        let Msg::Tensor {
            pos,
            rows,
            width,
            bytes,
            format,
        } = self.recv()?
        else {
            return Err("expected tensor".into());
        };
        ensure(
            pos == position
                && rows == count
                && (1..=512).contains(&rows)
                && width == model.geometry().width
                && bytes == rows * width * 4
                && format == "f32le",
            "tensor shape or position",
        )?;
        let mut v = vec![0f32; rows * width];
        self.io.read_exact(bytemuck::cast_slice_mut(&mut v))?;
        ensure(v.iter().all(|x| x.is_finite()), "nonfinite activation")?;
        Ok(v)
    }
}
