use super::*;

fn setup() -> Result<(Peer, Peer)> {
    let a = Peer::start(vec![Artifact::Qwen], true)?;
    let b = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &b)?;
    for p in [&a, &b] {
        p.reconcile(&[std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")])?;
        p.retain_for(Duration::from_secs(60));
    }
    Ok((a, b))
}
fn request() -> AutoRequest<'static> {
    AutoRequest {
        artifact: Artifact::Qwen,
        prompt: "Hello",
        limit: 3,
        session: Some(1),
    }
}
fn options() -> QueueOptions {
    QueueOptions::until(Instant::now() + Duration::from_secs(30))
}

#[test]
#[ignore = "requires the CPU workers and pinned model"]
fn adapt_to_resource_changes_and_disconnect() -> Result<()> {
    let (a, b) = setup()?;
    let s = Scheduler::default();
    let run = || s.generate(&a, request(), &options(), |_, _| Ok(()));
    let mut low = Limits::default();
    low.host.cap = 64 << 20;
    a.configure_limits(low)?;
    let r = run()?;
    assert_eq!(r.decision.winner.unwrap().mode, Mode::Remote);
    assert_eq!(r.tokenizer, b.id());
    a.configure_limits(Limits::default())?;
    assert!(run()?.actual.stages[0].reused);
    let held = b.node.reserve()?;
    let r = run()?;
    assert_eq!(r.decision.winner.unwrap().mode, Mode::Local);
    drop(held);
    b.configure_limits(Limits {
        battery: true,
        ..Default::default()
    })?;
    let r = run()?;
    assert_eq!(r.decision.rejected["battery policy"], 1);
    drop(b);
    let r = run()?;
    assert_eq!(r.decision.rejected["inventory or telemetry unavailable"], 1);
    assert_eq!(r.decision.winner.unwrap().mode, Mode::Local);
    a.configure_limits(low)?;
    let err = run().unwrap_err();
    assert!(matches!(
        err.downcast_ref::<PlanningError>(),
        Some(PlanningError::Unavailable(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires the CPU workers and pinned model"]
fn worker_loss_before_and_after_emission() -> Result<()> {
    let (a, b) = setup()?;
    let s = Scheduler::default();
    let mut reference = vec![];
    a.generate(
        Artifact::Qwen,
        vec![b.span(0, 24)],
        request().prompt,
        3,
        |id, _| {
            reference.push(id);
            Ok(())
        },
    )?;
    idle(&b);
    b.node.kill.store(true, Ordering::Release);
    let mut ids = vec![];
    let r = s.generate(&a, request(), &options(), |id, _| {
        ids.push(id);
        Ok(())
    })?;
    let t = &r.phases;
    // A local tokenizer can finish entirely within link probing.
    assert!(t.inspection_us > 0 && t.ranking_us > 0);
    assert!(t.inspection_us + t.links_us + t.ranking_us + t.tokenizer_us <= r.planning_us);
    assert_eq!(r.fallbacks, 1);
    assert_eq!(r.previous_failure, Some(Mode::Remote));
    assert_ne!(r.decision.winner.unwrap().mode, Mode::Remote);
    assert_eq!(ids, reference);
    idle(&a);
    idle(&b);
    let mut low = Limits::default();
    low.host.cap = 64 << 20;
    a.configure_limits(low)?;
    ids.clear();
    let result = s.generate(&a, request(), &options(), |id, _| {
        ids.push(id);
        b.node.kill.store(true, Ordering::Release);
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(ids, reference[..1]);
    idle(&b);
    assert_eq!(a.pool_status().queued, 0);
    assert_eq!(
        s.generate(&a, request(), &options(), |_, _| Ok(()))?
            .actual
            .generated,
        3
    );
    Ok(())
}

#[test]
#[ignore = "requires verified Qwen and CPU worker"]
fn contention_waits_and_honors_deadline() -> Result<()> {
    let (a, b) = setup()?;
    let s = Scheduler::default();
    let mut low = Limits::default();
    low.host.cap = 64 << 20;
    a.configure_limits(low)?;
    let count = b.node.counting.lock().unwrap();
    let deadline = QueueOptions::until(Instant::now() + Duration::from_millis(350));
    let e = s
        .generate(&a, request(), &deadline, |_, _| panic!())
        .unwrap_err();
    assert_eq!(e.downcast_ref::<QueueError>(), Some(&QueueError::Deadline));
    assert!(!b.pool_status().exclusive);
    drop(count);
    let held = b.node.reserve()?;
    thread::scope(|scope| -> Result<()> {
        let job = scope.spawn(|| s.generate(&a, request(), &options(), |_, _| Ok(())));
        let until = Instant::now() + Duration::from_secs(8);
        while a.pool_status().queued == 0 {
            assert!(Instant::now() < until && !job.is_finished());
            thread::sleep(Duration::from_millis(10));
        }
        drop(held);
        let r = job.join().unwrap()?;
        assert_eq!(r.fallbacks, 0);
        assert!(r.decision.winner.unwrap().queue_us > 0);
        assert_eq!(a.pool_status().queued, 0);
        Ok(())
    })
}

#[test]
#[ignore = "requires the CPU worker and pinned model"]
fn idle_range_from_another_owner_can_be_replaced() -> Result<()> {
    let (a, b) = setup()?;
    let scheduler = Scheduler::default();
    let mut opts = options();
    opts.mode = Some(Mode::Local);
    scheduler.generate(&b, request(), &opts, |_, _| Ok(()))?;
    let live = b.pool_status().live.host;
    assert!(live > 512 << 20);
    let view = a.resources(b.id())?;
    assert!(view.idle_range.is_none());
    assert!(view.host_available >= live);
    let mut remote = options();
    remote.mode = Some(Mode::Remote);
    let report = scheduler.generate(&a, request(), &remote, |_, _| Ok(()))?;
    assert!(!report.actual.stages[0].reused);
    assert!(a.resources(b.id())?.idle_range.is_some());
    b.retain_for(Duration::ZERO);
    assert_eq!(b.pool_status().live.host, 0);
    Ok(())
}
