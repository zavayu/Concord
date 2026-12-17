//! Windows D3D11 hardware upload plus blocking readback through the same ABI.
use concord_runtime::{Session, WIDTH};
use serde_json::json;
use std::{io, time::Instant};

fn main() -> io::Result<()> {
    let mut sessions = [Session::direct_benchmark()?, Session::worker()?];
    let mut results = json!({});
    for rows in [1, 39, 512] {
        let mut v: Vec<f32> = (0..rows * WIDTH).map(|i| (i % 97) as f32 / 97.0).collect();
        let mut times = Vec::new();
        for i in 0..110 {
            let mut pair = [0_u64; 2];
            v[i] = i as f32;
            for j in [i % 2, 1 - i % 2] {
                let t = Instant::now();
                let out = sessions[j].transfer(&v)?;
                pair[j] = t.elapsed().as_nanos() as u64;
                assert_eq!(v, out);
            }
            if i >= 10 {
                times.push(pair)
            }
        }
        results[(v.len() * 4).to_string()] = json!(times);
    }
    for s in sessions {
        s.shutdown()?
    }
    println!(
        "{}",
        json!({"platform":std::env::consts::OS,"transfers":results})
    );
    Ok(())
}
