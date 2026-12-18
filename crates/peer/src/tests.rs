mod automatic;
use super::*;

#[test]
fn cuda_qualification_is_enforced_before_loading() -> Result<()> {
    let (a, b) = peers()?;
    let profile: serde_json::Value =
        serde_json::from_str(include_str!("../../../fixtures/m4-cuda-rejected.json"))?;
    for artifact in [Artifact::Qwen, Artifact::Tied] {
        for order in ["cg", "gc", "gg"] {
            for cut in 1..24 {
                let mut left = a.span(0, cut);
                let mut right = b.span(cut, 24);
                left.pool = if order.starts_with('g') {
                    Pool::Cuda
                } else {
                    Pool::Cpu
                };
                right.pool = if order.ends_with('g') {
                    Pool::Cuda
                } else {
                    Pool::Cpu
                };
                let blocked = profile["orders"][artifact.name()][order]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|v| *v == cut);
                assert_eq!(
                    a.plan(artifact, vec![left, right], 1).validate().is_ok(),
                    !blocked
                );
            }
        }
    }
    let mut left = a.span(0, 12);
    left.pool = Pool::Vulkan;
    let mut right = b.span(12, 24);
    right.pool = Pool::Cuda;
    assert!(
        a.plan(Artifact::Qwen, vec![left, right], 1)
            .validate()
            .is_err()
    );
    Ok(())
}

#[test]
fn explicit_private_routes_and_pins() -> Result<()> {
    for address in [
        "0.0.0.0:0",
        "8.8.8.8:1234",
        "[::]:0",
        "[2001:4860:4860::8888]:53",
    ] {
        assert!(Peer::bind_on(Pool::Cpu, vec![], false, address.parse()?).is_err());
    }
    let a = Peer::start(vec![], false)?;
    let b = Peer::bind_on(Pool::Cuda, vec![], false, "127.0.0.1:0".parse()?)?;
    let (_, certificate) = b.contact().export();
    for address in ["192.168.1.2:1234", "100.64.1.2:1234", "[fd00::2]:1234"] {
        let contact = Contact::import((address.parse()?, certificate.clone()))?;
        assert!(a.enroll(contact.clone(), a.id()).is_err());
        a.enroll(contact, b.id())?;
    }
    for address in ["8.8.8.8:1234", "192.168.1.2:0", "100.128.1.2:1234"] {
        assert!(Contact::import((address.parse()?, certificate.clone())).is_err());
    }
    pair(&a, &b)?;
    a.profile(b.id())?;
    b.revoke(a.id())?;
    assert!(a.profile(b.id()).is_err());
    Ok(())
}

#[test]
fn reject_failed_device_plans_before_loading() -> Result<()> {
    let (a, b) = peers()?;
    let mut left = a.span(0, 12);
    left.pool = Pool::Vulkan;
    let spans = vec![left, b.span(12, 24)];
    a.plan(Artifact::Qwen, spans.clone(), 1).validate()?;
    assert!(a.plan(Artifact::Tied, spans, 1).validate().is_err());
    let mut wrong = b.span(0, 24);
    wrong.pool = Pool::Vulkan;
    assert!(hold(&a, &b, &a.plan(Artifact::Qwen, vec![wrong], 1)).is_err());
    Ok(())
}

fn pair(a: &Peer, b: &Peer) -> Result<()> {
    a.enroll(b.contact(), b.id())?;
    b.enroll(a.contact(), a.id())
}
fn peers() -> Result<(Peer, Peer)> {
    let a = Peer::start(vec![], false)?;
    let b = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &b)?;
    Ok((a, b))
}
fn hold(a: &Peer, b: &Peer, plan: &Plan) -> Result<Pipe> {
    let mut p = a.node.dial(b.id())?;
    p.binding = plan.binding();
    p.send(Msg::Hello { plan: plan.clone() })?;
    let Msg::Held(generation) = p.recv()? else {
        return Err("rejected".into());
    };
    p.send(Msg::Commit(generation))?;
    p.expect_ok()?;
    Ok(p)
}
fn idle(b: &Peer) {
    let deadline = Instant::now() + Duration::from_secs(4);
    while b.node.busy.load(Ordering::Acquire) {
        assert!(Instant::now() < deadline, "stale reservation");
        thread::sleep(Duration::from_millis(5));
    }
}
#[test]
fn enrollment_revocation_and_neighbors() -> Result<()> {
    let (a, b) = peers()?;
    let c = Peer::start(vec![Artifact::Qwen], true)?;
    assert!(a.enroll(c.contact(), b.id()).is_err());
    c.enroll(b.contact(), b.id())?;
    assert!(c.profile(b.id()).is_err());
    pair(&a, &c)?;
    let p = a.plan(Artifact::Qwen, vec![b.span(0, 12), c.span(12, 24)], 1);
    assert!(hold(&a, &b, &p).is_err());
    pair(&b, &c)?;
    let mut ctl = hold(&a, &b, &p)?;
    b.revoke(c.id())?;
    ctl.send(Msg::Load)?;
    assert!(ctl.recv().is_err());
    idle(&b);
    a.profile(b.id())?;
    b.revoke(a.id())?;
    assert!(a.profile(b.id()).is_err());
    Ok(())
}
#[test]
fn exclusive_policy_and_replay() -> Result<()> {
    let (a, b) = peers()?;
    let c = Peer::start(vec![Artifact::Qwen], false)?;
    pair(&c, &b)?;
    let hidden = b.plan(Artifact::Qwen, vec![c.span(0, 24)], 1);
    assert!(hold(&b, &c, &hidden).is_err());
    let p = a.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
    let first = hold(&a, &b, &p)?;
    let next = c.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
    assert!(hold(&c, &b, &next).is_err());
    drop(first);
    idle(&b);
    assert!(hold(&a, &b, &p).is_err());
    drop(hold(&c, &b, &next)?);
    idle(&b);
    Ok(())
}
#[test]
fn rejects_changed_model_and_plan() -> Result<()> {
    let (a, b) = peers()?;
    for k in 0..6 {
        let mut p = a.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
        match k {
            0 => p.artifact = Artifact::Tied,
            1 => p.digest = Artifact::Tied.digest(),
            2 => p.abi.push('!'),
            3 => p.origin = b.id().into(),
            4 => p.stages[0].end = 23,
            _ => {
                p.artifact = Artifact::Tied;
                p.digest = Artifact::Tied.digest();
            }
        }
        assert!(hold(&a, &b, &p).is_err());
    }
    Ok(())
}
fn raw(bytes: Vec<u8>) -> Pipe {
    Pipe::new("test".into(), Box::new(std::io::Cursor::new(bytes)))
}
fn frame(seq: u64, version: u16, msg: Msg) -> Vec<u8> {
    let bytes = serde_json::to_vec(&Envelope {
        seq,
        version,
        binding: "binding".into(),
        msg,
    })
    .unwrap();
    let mut v = (bytes.len() as u32).to_be_bytes().to_vec();
    v.extend(bytes);
    v
}
#[test]
fn partial_and_replayed_frames() {
    let one = frame(1, VERSION, Msg::Ping);
    for n in 0..one.len() {
        assert!(raw(one[..n].to_vec()).recv().is_err())
    }
    let mut stream = raw([one.clone(), one].concat());
    assert!(stream.recv().is_ok());
    assert!(stream.recv().is_err());
    assert!(raw(frame(1, VERSION + 1, Msg::Ping)).recv().is_err());
    assert!(raw(u32::MAX.to_be_bytes().to_vec()).recv().is_err());
    for (pos, width, n) in [(0, WIDTH, 4), (1, WIDTH, 0), (0, usize::MAX, 0)] {
        let mut v = frame(
            1,
            VERSION,
            Msg::Tensor {
                pos,
                rows: 1,
                width,
                bytes: WIDTH * 4,
                format: "f32le".into(),
            },
        );
        v.extend(vec![0; n]);
        assert!(raw(v).get_rows(0, 1).is_err());
    }
}
#[test]
#[ignore = "M3 worker and verified fixture"]
fn stale_step_does_not_rewrite_kv() -> Result<()> {
    let (a, b) = peers()?;
    let plan = a.plan(Artifact::Qwen, vec![b.span(0, 24)], 4);
    let mut p = hold(&a, &b, &plan)?;
    p.send(Msg::Load)?;
    assert!(matches!(p.recv()?, Msg::Ready { .. }));
    p.send(Msg::Wire)?;
    p.expect_ok()?;
    p.send(Msg::Prompt("Hello".into()))?;
    let Msg::Count(n) = p.recv()? else { panic!() };
    let first = || Msg::Step {
        prefill: true,
        pos: 0,
        rows: n,
        token: None,
    };
    p.send(first())?;
    assert!(matches!(p.recv()?, Msg::Done { .. }));
    p.send(first())?;
    assert!(p.recv().is_err());
    idle(&b);
    Ok(())
}
#[test]
#[ignore = "M3 worker and verified fixture"]
fn worker_loss_and_later_request() -> Result<()> {
    worker_loss_on(Pool::Cpu)
}

#[cfg(feature = "cuda-tests")]
#[test]
#[ignore = "requires the qualified CUDA worker and verified fixture"]
fn gpu_worker_loss_and_later_request() -> Result<()> {
    worker_loss_on(Pool::Cuda)
}

fn worker_loss_on(pool: Pool) -> Result<()> {
    let a = Peer::start(vec![], false)?;
    let b = Peer::start_on(pool, vec![Artifact::Qwen], true)?;
    let c = Peer::start_on(pool, vec![Artifact::Qwen], true)?;
    pair(&a, &b)?;
    pair(&a, &c)?;
    pair(&b, &c)?;
    let run = |f: &mut dyn FnMut(i32, &[u8]) -> Result<()>| {
        a.generate(
            Artifact::Qwen,
            vec![b.span(0, 12), c.span(12, 24)],
            "Write a paragraph about the ocean and its wildlife.",
            8,
            f,
        )
    };
    let mut prefix = vec![];
    let failed = run(&mut |id, _| {
        prefix.push(id);
        if prefix.len() == 3 {
            c.node.kill.store(true, Ordering::Release);
        }
        Ok(())
    });
    assert!(failed.is_err());
    assert_eq!(prefix.len(), 3);
    idle(&b);
    idle(&c);
    let mut recovered = vec![];
    run(&mut |id, _| {
        recovered.push(id);
        Ok(())
    })?;
    assert_eq!(recovered.len(), 8);
    assert_eq!(&recovered[..3], prefix.as_slice());
    assert!(run(&mut |_, _| Err("client cancelled".into())).is_err());
    idle(&b);
    idle(&c);
    Ok(())
}

#[test]
#[ignore = "requires the diagnostic CPU worker and verified Qwen"]
fn qualify_exact_cpu_link() -> Result<()> {
    let a = Peer::start(vec![Artifact::Qwen], true)?;
    let b = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &b)?;
    for first in [true, false] {
        let run = a.qualify(b.id(), Pool::Cpu, first, Case::Ocean, 12)?;
        assert!(run.accepted);
    }
    assert!(
        a.qualify(b.id(), Pool::Cuda, true, Case::Ocean, 12)
            .is_err()
    );
    assert!(a.qualify(b.id(), Pool::Cpu, true, Case::Ocean, 24).is_err());
    Ok(())
}

#[test]
fn capacity_rows_are_bound_to_model() {
    let width = Model::Qwen32.geometry().width;
    let mut data = frame(
        1,
        VERSION,
        Msg::Tensor {
            pos: 0,
            rows: 1,
            width,
            bytes: 4 * width,
            format: "f32le".into(),
        },
    );
    data.extend(vec![0; 4 * width]);
    assert!(raw(data.clone()).get_rows(0, 1).is_err());
    assert_eq!(
        raw(data.clone())
            .receive_rows(0, 1, Model::Qwen32)
            .unwrap()
            .len(),
        width
    );
    let n = data.len();
    data[n - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(raw(data).receive_rows(0, 1, Model::Qwen32).is_err());
}
mod admission;
mod registry;

#[test]
#[ignore = "requires rebuilt worker and pinned model"]
fn automatic_remote_only_session() -> Result<()> {
    let (a, b) = peers()?;
    b.reconcile(&[std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")])?;
    b.retain_for(Duration::from_secs(60));
    let scheduler = Scheduler::default();
    let opts = QueueOptions::until(Instant::now() + Duration::from_secs(40));
    let request = |limit| AutoRequest {
        artifact: Artifact::Qwen,
        prompt: "Hello",
        limit,
        session: Some(7),
    };
    let mut tokens = Vec::new();
    for i in 0..3 {
        let r = scheduler.generate(&a, request(if i == 2 { 3 } else { 1 }), &opts, |id, _| {
            tokens.push(id);
            Ok(())
        })?;
        assert_eq!(r.tokenizer, b.id());
        assert_eq!(r.session_observations, i);
        assert_eq!(r.predicted_tokens, 1);
        assert_eq!(r.actual.stages[0].reused, i != 0);
        assert_eq!(r.decision.winner.unwrap().mode, Mode::Remote);
    }
    assert_eq!(tokens.len(), 5);
    assert_eq!(tokens[..3], [tokens[0]; 3]);
    let mut calls = 0;
    assert!(
        scheduler
            .generate(&a, request(3), &opts, |_, _| {
                calls += 1;
                Err("stop".into())
            })
            .is_err()
    );
    assert_eq!(calls, 1);
    b.revoke(a.id())?;
    assert!(
        scheduler
            .generate(&a, request(1), &opts, |_, _| panic!())
            .is_err()
    );
    Ok(())
}
