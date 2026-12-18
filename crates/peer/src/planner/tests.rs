use super::*;

fn req() -> Request<'static> {
    Request {
        origin: "a",
        artifact: Artifact::Qwen,
        rows: 39,
        limit: 32,
    }
}
fn fixture(ids: &str) -> Snapshot {
    let mut view = Snapshot::default();
    for c in ids.chars() {
        view.machines.push(Machine {
            id: c.to_string(),
            pool: Pool::Cpu,
            host: 1 << 30,
            device: 0,
            warm: None,
            wait: 0,
            cpu_busy: 0.0,
            rates: Rates::prior(Pool::Cpu),
            samples: HashMap::new(),
        });
        for d in ids.chars().chain(['a']) {
            if c != d {
                view.links.insert(
                    (d.to_string(), c.to_string()),
                    Link {
                        rtt: 50,
                        transfer: 40,
                    },
                );
            }
        }
    }
    view
}
fn best(v: &Snapshot) -> Choice {
    v.rank(req(), 12_000, |_| Ok(())).winner.unwrap()
}

#[test]
fn exhaustive_three_peer_oracle() {
    // Independent permutation/cut enumeration, including every strict cut pair.
    let v = fixture("abc");
    let mut actual = std::collections::BTreeSet::new();
    let mut oracle = actual.clone();
    for i in ['a', 'b', 'c'] {
        oracle.insert(vec![(i, 24)]);
        for j in ['a', 'b', 'c'].into_iter().filter(|x| *x != i) {
            for cut in 1..24 {
                oracle.insert(vec![(i, cut), (j, 24)]);
                for k in ['a', 'b', 'c'].into_iter().filter(|x| *x != i && *x != j) {
                    for end in cut + 1..24 {
                        oracle.insert(vec![(i, cut), (j, end), (k, 24)]);
                    }
                }
            }
        }
    }
    let found = std::cell::RefCell::new(&mut actual);
    let result = v.rank(req(), 12_000, |s| {
        assert!(
            found.borrow_mut().insert(
                s.iter()
                    .map(|s| (s.peer.chars().next().unwrap(), s.end))
                    .collect()
            )
        );
        Ok(())
    });
    assert!(!result.truncated);
    assert_eq!(result.candidates, oracle.len());
    assert_eq!(actual, oracle);
    assert!(result.runner_up.unwrap().total_us >= result.winner.unwrap().total_us);
}
#[test]
fn cuts_budget_and_unknown_links() {
    let mut v = fixture("ba");
    let all = v.rank(req(), 1000, |_| Ok(()));
    assert_eq!(all.candidates, 48);
    assert_eq!(best(&v).mode, Mode::Partitioned);
    for m in &mut v.machines {
        m.host = 420 << 20;
    }
    let choice = best(&v);
    assert_eq!(choice.mode, Mode::Partitioned);
    assert_eq!(choice.activation_bytes, 70 * 896 * 4);
    v.links.remove(&("b".into(), "a".into()));
    assert_eq!(best(&v).stages[0].peer, "a");
    v.links.clear();
    assert!(v.rank(req(), 1000, |_| Ok(())).winner.is_none());
    let limited = fixture("abcd").rank(req(), 100, |_| Ok(()));
    assert!(limited.truncated);
    assert_eq!(limited.visited, 100);
}
#[test]
fn very_slow_is_eligible_and_never_compulsory() {
    let mut v = fixture("ab");
    v.machines[1].rates.decode = 2_000_000;
    assert_eq!(best(&v).mode, Mode::Local);
    v.machines.remove(0);
    let winner = best(&v);
    assert_eq!(winner.mode, Mode::Remote);
    assert!(winner.decode_us > 31_000_000);
}
#[test]
fn physical_link_replay_and_contention() {
    let mut v = fixture("ab");
    let physical: serde_json::Value = serde_json::from_str(
        include_str!("../../../../benchmarks/m4-physical/desktop.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let profile: Profile = serde_json::from_value(physical["profile"].clone()).unwrap();
    let loopback: serde_json::Value =
        serde_json::from_str(include_str!("../../../../benchmarks/m3/windows.json")).unwrap();
    for link in v.links.values_mut() {
        *link = serde_json::from_value::<Profile>(loopback["a_to_b"].clone())
            .unwrap()
            .into();
    }
    assert_eq!(best(&v).mode, Mode::Partitioned);
    for link in v.links.values_mut() {
        *link = profile.into();
    }
    assert_eq!(best(&v).mode, Mode::Local);
    v.machines[0].cpu_busy = 98.;
    assert_eq!(best(&v).mode, Mode::Remote);
    v.machines[1].wait = 6_000_000;
    assert_eq!(best(&v).mode, Mode::Local);
    v.machines[0].host = 1;
    assert_eq!(best(&v).mode, Mode::Remote);
    v.machines.pop();
    assert!(v.rank(req(), 100, |_| Ok(())).winner.is_none());
}
#[test]
fn warm_session_and_output_length_change_the_optimum() {
    let mut v = fixture("ab");
    v.machines[0].warm = Some((0, 24));
    v.machines[1].pool = Pool::Vulkan;
    v.machines[1].device = 1 << 30;
    v.machines[1].rates = Rates::prior(Pool::Vulkan);
    let short = v
        .rank(Request { limit: 1, ..req() }, 500, |_| Ok(()))
        .winner
        .unwrap();
    assert_eq!(short.mode, Mode::Local);
    assert_eq!(short.decode_us, 0);
    let sustained = v
        .rank(
            Request {
                limit: 256,
                ..req()
            },
            500,
            |_| Ok(()),
        )
        .winner
        .unwrap();
    assert_eq!(sustained.mode, Mode::Remote);
    v.machines[1].warm = Some((0, 24));
    assert_eq!(best(&v).mode, Mode::Remote);
    v.machines[1].warm = None;
    v.machines[1].device = 0;
    assert_eq!(best(&v).mode, Mode::Local);
}
#[test]
fn stable_ties_and_qualified_only() {
    let mut v = fixture("cb");
    let rank = |v: &Snapshot| v.rank(req(), 500, |s| ensure(s.len() == 1, "not qualified"));
    let first = rank(&v);
    assert_eq!(first.rejected["not qualified"], 46);
    assert_eq!(first.winner.unwrap().stages[0].peer, "b");
    v.machines.reverse();
    assert_eq!(rank(&v).winner.unwrap().stages[0].peer, "b");
}

#[test]
fn cold_gpu_competition_replays_both_coordinators() {
    let capture: serde_json::Value = serde_json::from_str(
        include_str!("../../../../benchmarks/m6/desktop-physical.jsonl")
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    let profile: Profile = serde_json::from_value(capture["profile"].clone()).unwrap();
    let mut v = fixture("ab");
    for (machine, pool) in v.machines.iter_mut().zip([Pool::Vulkan, Pool::Cuda]) {
        machine.pool = pool;
        machine.rates = Rates::prior(pool);
        machine.device = 1 << 30;
    }
    // Only the desktop link probe is archived. Mirror it for the reverse sensitivity test.
    for link in v.links.values_mut() {
        *link = profile.into();
    }
    for origin in ["a", "b"] {
        let d = v.rank(Request { origin, ..req() }, 500, |s| {
            if s.len() == 2 {
                ensure(
                    s[0].end == if s[0].peer == "a" { 14 } else { 12 },
                    "unqualified",
                )
            } else {
                Ok(())
            }
        });
        let choice = d.winner.unwrap();
        assert_eq!(choice.stages.len(), 1);
        assert_eq!(choice.stages[0].peer, "a");
    }
    // A much slower path must still let the initiating laptop win.
    for link in v.links.values_mut() {
        link.rtt = 50_000;
    }
    assert_eq!(
        v.rank(
            Request {
                origin: "b",
                ..req()
            },
            500,
            |_| Ok(())
        )
        .winner
        .unwrap()
        .mode,
        Mode::Local
    );
}

#[test]
fn cold_gpu_first_use_also_applies_to_unmeasured_cuts() {
    let mut v = fixture("ab");
    let gpu = &mut v.machines[1];
    gpu.pool = Pool::Vulkan;
    gpu.device = 1 << 30;
    gpu.rates = Rates::prior(gpu.pool);
    // First automatic request at 129dee3.
    gpu.samples.insert(
        (0, 24),
        Sample {
            load: 861810,
            prefill: 576970,
            decode_step: 131244 / 31,
            remote_floor_us: 0,
            deviation: 0,
        },
    );
    assert_eq!(best(&v).mode, Mode::Remote);
    v.machines[1].device = 420 << 20;
    v.machines[0].host = 420 << 20;
    assert_eq!(best(&v).mode, Mode::Partitioned);
}
