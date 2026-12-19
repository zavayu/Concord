//! Bounded GGUF v3 directory inspection. Never map tensors to inventory a file.
use super::*;
use std::{
    fs::File,
    io::{BufReader, Seek},
    path::Path,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub architecture: String,
    pub file_type: u32,
    pub context: u32,
    pub vocabulary: u64,
    pub template_sha256: Option<String>,
    pub layer_bytes: Vec<u64>,
    pub embedding_bytes: u64,
    pub output_bytes: u64,
    pub tied: bool,
    pub tensor_bytes: u64,
}
struct Header<R>(R);
impl<R: Read> Header<R> {
    fn u32(&mut self) -> Result<u32> {
        let mut b = [0; 4];
        self.0.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Result<u64> {
        let mut b = [0; 8];
        self.0.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self, max: u64) -> Result<String> {
        let len = self.u64()?;
        ensure(len <= max, "oversized GGUF string")?;
        let mut bytes = vec![0; len as usize];
        self.0.read_exact(&mut bytes)?;
        Ok(String::from_utf8(bytes)?)
    }
    fn skip(&mut self, kind: u32, n: u64) -> Result<()> {
        ensure(n <= 2_000_000, "GGUF array limit")?;
        let size = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                for _ in 0..n {
                    let len = self.u64()?;
                    ensure(len <= 16 << 20, "GGUF string limit")?;
                    self.discard(len)?;
                }
                return Ok(());
            }
            _ => return Err("unknown GGUF value type".into()),
        };
        self.discard(n * size)
    }
    fn discard(&mut self, mut len: u64) -> Result<()> {
        let mut buf = [0u8; 512];
        while len > 0 {
            let count = len.min(buf.len() as u64);
            self.0.read_exact(&mut buf[..count as usize])?;
            len -= count;
        }
        Ok(())
    }
}
pub fn inspect_gguf(path: &Path) -> Result<Metadata> {
    read_header(&mut File::open(path)?)
}
pub(super) fn read_header(file: &mut File) -> Result<Metadata> {
    file.rewind()?;
    let size = file.metadata()?.len();
    const MAX: u64 = 64 << 20;
    let mut h = Header(BufReader::new(file).take(MAX));
    ensure(h.u32()? == 0x46554747 && h.u32()? == 3, "expected GGUF v3")?;
    let tensors = h.u64()?;
    let fields = h.u64()?;
    ensure(
        (1..=8192).contains(&tensors) && fields <= 4096,
        "GGUF directory limit",
    )?;
    let mut keys = HashSet::new();
    let mut result = Metadata {
        architecture: String::new(),
        file_type: 0,
        context: 0,
        vocabulary: 0,
        template_sha256: None,
        layer_bytes: vec![],
        embedding_bytes: 0,
        output_bytes: 0,
        tied: true,
        tensor_bytes: 0,
    };
    let mut align = 32u64;
    for _ in 0..fields {
        let key = h.string(256)?;
        ensure(keys.insert(key.clone()), "duplicate metadata")?;
        let kind = h.u32()?;
        match (key.as_str(), kind) {
            ("general.architecture", 8) => result.architecture = h.string(64)?,
            ("general.file_type", 4) => result.file_type = h.u32()?,
            ("general.alignment", 4) => align = h.u32()?.into(),
            ("qwen2.context_length", 4) => result.context = h.u32()?,
            ("qwen2.block_count", 4) => {
                let blocks = h.u32()?;
                ensure((1..=256).contains(&blocks), "layer count")?;
                result.layer_bytes = vec![0; blocks as usize];
            }
            ("tokenizer.chat_template", 8) => {
                result.template_sha256 = Some(hash(h.string(1 << 20)?.as_bytes()))
            }
            (k, _) if k.starts_with("split.") => return Err("multipart GGUF unsupported".into()),
            (_, 9) => {
                let item = h.u32()?;
                let count = h.u64()?;
                if key == "tokenizer.ggml.tokens" {
                    ensure(item == 8, "vocabulary type")?;
                    result.vocabulary = count;
                }
                h.skip(item, count)?;
            }
            _ => h.skip(kind, 1)?,
        }
    }
    ensure(
        result.architecture == "qwen2"
            && result.context > 0
            && result.vocabulary > 0
            && !result.layer_bytes.is_empty()
            && align.is_power_of_two()
            && align <= 4096,
        "unsupported GGUF metadata",
    )?;
    let mut ranges = Vec::new();
    let mut names = HashSet::new();
    for _ in 0..tensors {
        let name = h.string(256)?;
        let dims = h.u32()?;
        ensure(
            names.insert(name.clone()) && (1..=4).contains(&dims),
            "invalid tensor",
        )?;
        let row = h.u64()?;
        let mut elements = row;
        for _ in 1..dims {
            elements = elements.checked_mul(h.u64()?).ok_or("dimension overflow")?
        }
        let (block, bytes) = match h.u32()? {
            0 => (1, 4),
            1 => (1, 2),
            2 => (32, 18),
            3 => (32, 20),
            6 => (32, 22),
            7 => (32, 24),
            8 => (32, 34),
            12 => (256, 144),
            13 => (256, 176),
            14 => (256, 210),
            _ => return Err("unreviewed tensor type".into()),
        };
        ensure(
            elements > 0 && row.is_multiple_of(block),
            "invalid quantized row",
        )?;
        let bytes = (elements / block).checked_mul(bytes).ok_or("tensor size")?;
        let offset = h.u64()?;
        ensure(offset.is_multiple_of(align), "unaligned tensor")?;
        ranges.push((offset, offset.checked_add(bytes).ok_or("offset overflow")?));
        result.tensor_bytes = result
            .tensor_bytes
            .checked_add(bytes)
            .ok_or("tensor overflow")?;
        match name.as_str() {
            "output.weight" => {
                result.tied = false;
                result.output_bytes += bytes;
            }
            "output_norm.weight" => result.output_bytes += bytes,
            "token_embd.weight" => result.embedding_bytes = bytes,
            _ => {
                let (idx, _) = name
                    .strip_prefix("blk.")
                    .and_then(|s| s.split_once('.'))
                    .ok_or("tensor name")?;
                *result
                    .layer_bytes
                    .get_mut(idx.parse::<usize>()?)
                    .ok_or("layer index")? += bytes;
            }
        }
    }
    let start = (MAX - h.0.limit()).next_multiple_of(align);
    ranges.sort_unstable();
    ensure(
        result.embedding_bytes > 0
            && result.output_bytes > 0
            && !result.layer_bytes.contains(&0)
            && ranges.windows(2).all(|r| r[0].1 <= r[1].0)
            && ranges.last().unwrap().1 <= size.checked_sub(start).ok_or("truncated directory")?,
        "invalid tensor ranges",
    )?;
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_header_limits() -> Result<()> {
        let mut f = tempfile::tempfile()?;
        f.write_all(b"GGUF\x03\x00\x00\x00")?;
        f.write_all(&u64::MAX.to_le_bytes())?;
        f.write_all(&0u64.to_le_bytes())?;
        assert!(read_header(&mut f).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "requires local pinned GGUFs"]
    fn directories_match_native_index() -> Result<()> {
        let index: serde_json::Value =
            serde_json::from_str(include_str!("../../../fixtures/m5-memory.json"))?;
        for name in ["qwen", "tied"] {
            let path =
                Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../models/{name}.gguf"));
            let meta = inspect_gguf(&path)?;
            assert_eq!(meta.tensor_bytes, index[name]["whole"].as_u64().unwrap());
            assert_eq!(meta.tied, name == "tied");
            assert_eq!(meta.vocabulary, 151936);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the separate 32B capacity artifact"]
    fn capacity_directory_32b() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen32.gguf");
        let meta = inspect_gguf(&path)?;
        assert_eq!(meta.layer_bytes.len(), 64);
        Ok(())
    }
}
