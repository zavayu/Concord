use super::*;

fn fault(name: &str) -> Session {
    let mut cmd = Command::new(native().join(format!(
        "concord-fault-worker{}",
        std::env::consts::EXE_SUFFIX
    )));
    cmd.env("CONCORD_TEST_FAULT", name);
    let mut s = Session::start(Backend::Worker(process::Process::start(cmd).unwrap())).unwrap();
    s.load(Model::Qwen, 1, 2).unwrap();
    s
}

#[test]
#[ignore = "requires concord-m2 and verified models"]
fn faults_and_recovery() {
    let row = vec![0.125; WIDTH];
    for name in [
        "partial", "crash", "stale", "reuse", "shape", "hang", "cancel",
    ] {
        let mut s = fault(if name == "cancel" { "hang" } else { name });
        s.timeout = Duration::from_millis(if name == "hang" { 100 } else { 3000 });
        let cancel = s.cancellation();
        let task = (name == "cancel").then(|| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(40));
                cancel.cancel();
                cancel.cancel();
            })
        });
        let e = s.rows(&row).unwrap_err();
        assert_eq!(
            e.kind(),
            match name {
                "cancel" => io::ErrorKind::Interrupted,
                "hang" => io::ErrorKind::TimedOut,
                "partial" | "crash" => io::ErrorKind::UnexpectedEof,
                _ => io::ErrorKind::InvalidData,
            },
            "{name}"
        );
        if let Some(t) = task {
            t.join().unwrap();
        }
        assert!(s.fenced() && s.rows(&row).is_err());
        s.cancel().unwrap();
        let mut next = fault("");
        assert!(matches!(next.rows(&row).unwrap(), Output::Rows(_)));
        next.shutdown().unwrap();
    }
}

#[test]
#[ignore = "requires concord-m2 and verified models"]
fn invalid_commands() {
    for attack in 0..5 {
        let mut s = fault("");
        match attack {
            0 => s.sequence -= 1,
            1 => s.request += 1,
            2 => s.generation += 1,
            3 => {
                assert!(s.rows(&[0.0; WIDTH - 1]).is_err());
            }
            _ => {
                assert!(
                    s.command(5, [2, u64::MAX, WIDTH as u64], &[], [0; 3])
                        .is_err()
                );
            }
        }
        if attack < 3 {
            assert!(s.rows(&[0.0; WIDTH]).is_err());
        }
        assert!(s.fenced());
    }
}

#[cfg(windows)]
fn resources() -> usize {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessHandleCount};
    let mut n = 0;
    unsafe {
        assert_ne!(GetProcessHandleCount(GetCurrentProcess(), &mut n), 0);
    }
    n as usize
}
#[cfg(target_os = "linux")]
fn resources() -> usize {
    assert!(
        !std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .contains("memfd:concord")
    );
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

#[test]
#[ignore = "requires isolated process and verified models"]
fn lifecycle_100() {
    fn cycle(i: usize) {
        let mut s = Session::worker().unwrap();
        s.load(Model::Qwen, 1, 2).unwrap();
        let out = s.rows(&[0.125; WIDTH]).unwrap();
        s.reset().unwrap();
        assert_eq!(s.rows(&[0.125; WIDTH]).unwrap(), out);
        match i % 4 {
            0 => {
                s.cancel().unwrap();
                s.cancel().unwrap();
            }
            1 => drop(s),
            2 => s.shutdown().unwrap(),
            _ => {
                s.unload().unwrap();
                assert!(s.inspect(Model::Tied, 12, 24).unwrap() > 0);
                s.shutdown().unwrap();
            }
        }
    }
    for i in 0..4 {
        cycle(i);
    }
    let initial = resources();
    for i in 0..100 {
        cycle(i);
    }
    let final_count = resources();
    eprintln!("100 cycles: {initial} -> {final_count}");
    assert!(final_count <= initial);
}

#[test]
#[ignore = "requires verified models"]
fn native_equivalence() {
    for model in [Model::Tied, Model::Qwen] {
        let mut a = Session::worker().unwrap();
        let mut b = Session::direct_benchmark().unwrap();
        for s in [&mut a, &mut b] {
            s.load(model, 0, 12).unwrap();
        }
        let ids = a.tokenize("The ocean is").unwrap();
        assert_eq!(ids, b.tokenize("The ocean is").unwrap());
        assert_eq!(a.tokens(&ids).unwrap(), b.tokens(&ids).unwrap());
        assert_eq!(a.tokens(&[12]).unwrap(), b.tokens(&[12]).unwrap());
        for s in [&mut a, &mut b] {
            s.unload().unwrap();
            s.load(model, 12, 24).unwrap();
        }
        let input = vec![0.125; WIDTH * 3];
        let token = a.rows(&input).unwrap();
        assert!(matches!(token, Output::Token(_)));
        assert_eq!(token, b.rows(&input).unwrap());
        a.shutdown().unwrap();
        b.shutdown().unwrap();
    }
}

#[test]
fn capacity_geometry() {
    let g = Model::Qwen32.geometry();
    assert_eq!(512 * g.width * 4, CAP);
    assert_eq!(g.kv_bytes_per_layer * g.layers, 512 << 20);
    assert_eq!(Model::Tied.geometry().width, WIDTH);
}

#[test]
#[ignore = "requires rebuilt workers and verified models"]
fn admission_and_accounting() {
    let mut s = Session::worker().unwrap();
    s.set_budget(1).unwrap();
    assert!(s.load(Model::Qwen, 1, 2).is_err());
    assert!(s.fenced());
    let mut s = Session::worker().unwrap();
    s.set_budget(2 << 30).unwrap();
    let weights = s.inspect(Model::Qwen, 1, 2).unwrap();
    s.load(Model::Qwen, 1, 2).unwrap();
    let [actual, kv, compute] = s.allocations().unwrap();
    assert!(actual >= weights && compute > 0);
    assert_eq!(kv, 1 << 20);
    s.unload().unwrap();
    assert_eq!(s.budget, 1 << 30);
    assert!(s.inspect(Model::Qwen, 23, 25).is_err());
}

#[test]
#[ignore = "requires CPU worker and verified model"]
fn idle_model_survives_request_thread() -> io::Result<()> {
    let mut retained = std::thread::spawn(|| -> io::Result<ParkedWorker> {
        let mut worker = Session::worker()?;
        worker.load(Model::Qwen, 0, 1)?;
        worker.park()
    })
    .join()
    .unwrap()?;
    assert!(retained.chat_length(&" x".repeat(2100))? > 2048);
    assert!(retained.chat_length("next request")? > 0);
    retained.resume().shutdown()
}
