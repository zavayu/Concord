//! Release benchmark. Emit timing samples only, after checking every output.
use concord_runtime::{Model, Output, Session};
use serde_json::{Value, json};
use std::{
    io,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

struct Pair {
    first: Session,
    last: Session,
}
fn elapsed(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}
impl Pair {
    fn new(ipc: bool) -> io::Result<(Self, Value)> {
        let create = if ipc {
            Session::worker
        } else {
            Session::direct_benchmark
        };
        let t = Instant::now();
        let mut first = create()?;
        let first_ns = elapsed(t);
        let t = Instant::now();
        let mut last = create()?;
        let last_ns = elapsed(t);
        let t = Instant::now();
        first.load(Model::Qwen, 0, 12)?;
        last.load(Model::Qwen, 12, 24)?;
        let load_ns = elapsed(t);
        Ok((
            Self { first, last },
            json!({"start":[first_ns,last_ns],"load":load_ns}),
        ))
    }
    fn run(
        &mut self,
        prompt: &[i32],
        targets: &[i32],
        warm: bool,
    ) -> io::Result<(Value, Vec<Vec<f32>>)> {
        if warm {
            self.first.reset()?;
            self.last.reset()?;
        }
        let mut times = Vec::new();
        let mut evidence = Vec::new();
        let mut input = prompt;
        for (i, &target) in targets.iter().enumerate() {
            let t = Instant::now();
            let Output::Rows(rows) = self.first.tokens(input)? else {
                panic!("missing boundary")
            };
            let left = elapsed(t);
            let Output::Token(id) = self.last.rows(&rows)? else {
                panic!("missing token")
            };
            times.push([left, elapsed(t)]);
            assert_eq!(id, target);
            evidence.push(rows);
            input = &targets[i..=i];
        }
        Ok((json!(times), evidence))
    }
    fn close(self) -> io::Result<()> {
        self.first.shutdown()?;
        self.last.shutdown()
    }
}

fn main() -> io::Result<()> {
    let fixture: Value = serde_json::from_str(if cfg!(windows) {
        include_str!("../../../fixtures/windows.json")
    } else {
        include_str!("../../../fixtures/linux.json")
    })?;
    let ocean = &fixture["ocean"];
    let prompt: Vec<i32> = serde_json::from_value(ocean["prompt_ids"].clone())?;
    let targets: Vec<i32> = serde_json::from_value(ocean["generated_ids"].clone())?;
    let mut rounds = vec![];
    let mut seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .subsec_nanos() as u64;
    let mut order = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 63) as usize
    };
    for _ in 0..3 {
        let mut pairs = [None, None];
        let mut stats = [Value::Null, Value::Null];
        let start = order();
        for i in [start, 1 - start] {
            let (p, s) = Pair::new(i == 1)?;
            pairs[i] = Some(p);
            stats[i] = s;
        }
        let mut trials = vec![];
        for trial in 0..=4 {
            let mut samples = [Value::Null, Value::Null];
            let mut rows = [vec![], vec![]];
            let first = order();
            for i in [first, 1 - first] {
                (samples[i], rows[i]) =
                    pairs[i]
                        .as_mut()
                        .unwrap()
                        .run(&prompt, &targets, trial != 0)?;
            }
            assert!(rows[0] == rows[1], "boundary mismatch");
            trials.push(json!({"first":first,"ns":samples}));
        }
        for p in pairs.into_iter().flatten() {
            p.close()?;
        }
        rounds.push(json!({"created_first":start,"startup":stats,"trials":trials}));
    }
    println!(
        "{}",
        json!({"platform":std::env::consts::OS,"case":"ocean","cut":12,"rounds":rounds})
    );
    Ok(())
}
