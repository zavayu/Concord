//! Rebuild the small-model byte index from verified artifacts without loading weights.
use concord_runtime::{Model, Session};
use sha2::{Digest, Sha256};

fn main() -> concord_peer::Result<()> {
    let trusted: serde_json::Value =
        serde_json::from_str(include_str!("../../../fixtures/m0.json"))?;
    let mut index = serde_json::json!({});
    let mut worker = Session::worker()?;
    for (name, model) in [("qwen", Model::Qwen), ("tied", Model::Tied)] {
        let mut file = std::fs::File::open(format!("models/{name}.gguf"))?;
        let mut h = Sha256::new();
        std::io::copy(&mut file, &mut h)?;
        let digest = format!("{:x}", h.finalize());
        assert_eq!(trusted["models"][name]["sha256"], digest);
        let weights = (0..24)
            .map(|i| worker.inspect(model, i, i + 1))
            .collect::<std::io::Result<Vec<_>>>()?;
        index[name] = serde_json::json!({"sha256":digest,"individual":weights,"whole":worker.inspect(model,0,24)?});
    }
    worker.shutdown()?;
    println!("{}", serde_json::to_string_pretty(&index)?);
    Ok(())
}
