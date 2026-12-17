use super::*;
use std::sync::Barrier;
fn prepare(a: &Peer, b: &Peer, plan: &Plan) -> Result<(Pipe, u64)> {
    let mut p = a.node.dial(b.id())?;
    p.binding = plan.binding();
    p.send(Msg::Hello { plan: plan.clone() })?;
    let Msg::Held(g) = p.recv()? else {
        return Err("busy".into());
    };
    Ok((p, g))
}
#[test]
fn exactly_one_coordinator_wins() -> Result<()> {
    let (a, b) = peers()?;
    let c = Peer::start(vec![], false)?;
    pair(&c, &b)?;
    let barrier = Barrier::new(2);
    let race = |peer: &Peer| {
        let p = peer.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
        barrier.wait();
        let result = hold(peer, &b, &p);
        barrier.wait();
        result.is_ok()
    };
    thread::scope(|s| {
        let first = s.spawn(|| race(&a));
        let second = s.spawn(|| race(&c));
        assert_ne!(first.join().unwrap(), second.join().unwrap());
    });
    idle(&b);
    assert_eq!(b.pool_status().pending, Demand::default());
    Ok(())
}
#[test]
fn partial_commit_and_power_change() -> Result<()> {
    let (a, b) = peers()?;
    let c = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &c)?;
    pair(&b, &c)?;
    let p = a.plan(Artifact::Qwen, vec![b.span(0, 12), c.span(12, 24)], 1);
    let (mut left, g) = prepare(&a, &b, &p)?;
    let (mut right, h) = prepare(&a, &c, &p)?;
    assert_eq!(b.pool_status().pending, p.stages[0].demand(p.artifact)?);
    left.send(Msg::Commit(g))?;
    left.expect_ok()?;
    assert_eq!(b.pool_status().phase, Some(Phase::Committed));
    c.configure_limits(Limits {
        battery: true,
        ..Default::default()
    })?;
    right.send(Msg::Commit(h))?;
    assert!(right.recv().is_err());
    drop(left);
    idle(&b);
    idle(&c);
    assert!(b.node.renew(a.id(), &p.binding(), g).is_err());
    Ok(())
}
#[test]
fn renewal_identity_expiry_and_restart() -> Result<()> {
    let (a, b) = peers()?;
    let plan = a.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
    let (mut ctl, g) = prepare(&a, &b, &plan)?;
    assert!(b.node.renew(a.id(), &plan.binding(), g).is_err());
    ctl.send(Msg::Commit(g))?;
    ctl.expect_ok()?;
    let mut renew = a.node.dial(b.id())?;
    renew.binding = plan.binding();
    renew.send(Msg::Renew(g))?;
    renew.expect_ok()?;
    assert!(b.node.renew(b.id(), &plan.binding(), g).is_err());
    assert!(b.node.renew(a.id(), "wrong", g).is_err());
    assert!(b.node.renew(a.id(), &plan.binding(), g + 1).is_err());
    b.node.expire_for_test();
    assert!(b.node.renew(a.id(), &plan.binding(), g).is_err());
    idle(&b);
    assert!(ctl.recv().is_err());
    let replacement = Peer::start(vec![Artifact::Qwen], true)?;
    pair(&a, &replacement)?;
    assert!(hold(&a, &replacement, &plan).is_err());
    Ok(())
}
#[test]
fn accounting_and_config() -> Result<()> {
    let b = Budget {
        cap: 800,
        free: Some(600),
        headroom: 100,
    };
    assert_eq!(b.available(200, 100), 400);
    assert_eq!(b.available(750, 100), 0);
    assert_eq!(b.available(0, u64::MAX), 0);
    assert_eq!(Budget::automatic(8 << 30, 5 << 30, false).headroom, 2 << 30);
    let (a, owner) = peers()?;
    let q = Artifact::Tied;
    let whole = owner.span(0, 24).demand(q)?;
    let parts = owner.span(0, 12).demand(q)?.host + owner.span(12, 24).demand(q)?.host;
    assert!(whole.host + 128 * 1024 * 1024 < parts);
    owner.configure_limits(Limits {
        host: b,
        ..Default::default()
    })?;
    assert!(
        owner
            .configure_limits(Limits {
                queue_depth: 0,
                ..Default::default()
            })
            .is_err()
    );
    let p = a.plan(Artifact::Qwen, vec![owner.span(0, 24)], 1);
    assert!(prepare(&a, &owner, &p).is_err());
    assert!(!owner.pool_status().exclusive);
    Ok(())
}
fn wait_depth(a: &Peer, n: usize) {
    let until = Instant::now() + Duration::from_secs(3);
    while a.pool_status().queued != n {
        assert!(Instant::now() < until);
        thread::sleep(Duration::from_millis(2));
    }
}
#[test]
fn queue_full_cancel_and_deadline() -> Result<()> {
    let (a, b) = peers()?;
    a.configure_limits(Limits {
        queue_depth: 1,
        ..Default::default()
    })?;
    let _slot = b.node.reserve()?;
    let opts = QueueOptions::until(Instant::now() + Duration::from_secs(4));
    let run = |o: &QueueOptions| {
        a.generate_queued(Artifact::Qwen, vec![b.span(0, 24)], "test", 1, o, |_, _| {
            Ok(())
        })
        .unwrap_err()
        .downcast::<QueueError>()
        .unwrap()
    };
    thread::scope(|s| {
        let first = s.spawn(|| run(&opts));
        wait_depth(&a, 1);
        assert_eq!(*run(&opts), QueueError::Full);
        opts.cancel();
        assert_eq!(*first.join().unwrap(), QueueError::Cancelled);
    });
    assert_eq!(
        *run(&QueueOptions::until(
            Instant::now() + Duration::from_millis(45)
        )),
        QueueError::Deadline
    );
    assert_eq!(a.pool_status().queued, 0);
    Ok(())
}
#[test]
#[ignore = "requires CPU worker and pinned model"]
fn fifo_after_release() -> Result<()> {
    let (a, b) = peers()?;
    let slot = b.node.reserve()?;
    let opts = QueueOptions::until(Instant::now() + Duration::from_secs(15));
    let order = Mutex::new(vec![]);
    let run = |id| {
        a.generate_queued(
            Artifact::Qwen,
            vec![b.span(0, 24)],
            "test",
            1,
            &opts,
            |_, _| {
                order.lock().unwrap().push(id);
                Ok(())
            },
        )
    };
    thread::scope(|s| -> Result<()> {
        let first = s.spawn(|| run(1));
        wait_depth(&a, 1);
        let second = s.spawn(|| run(2));
        wait_depth(&a, 2);
        drop(slot);
        first.join().unwrap()?;
        second.join().unwrap()?;
        Ok(())
    })?;
    assert_eq!(*order.lock().unwrap(), [1, 2]);
    idle(&b);
    Ok(())
}

#[test]
fn revocation_interrupts_a_silent_owner_connection() -> Result<()> {
    let (a, b) = peers()?;
    let p = a.plan(Artifact::Qwen, vec![b.span(0, 24)], 1);
    let mut ctl = hold(&a, &b, &p)?;
    b.revoke(a.id())?;
    idle(&b);
    assert!(ctl.recv().is_err());
    Ok(())
}
