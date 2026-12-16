use std::{
    ffi::c_void,
    io::Write,
    os::windows::io::{AsRawHandle, RawHandle as H},
    process::{Command, Stdio},
    ptr::null_mut,
    time::Instant,
};

#[link(name = "kernel32")]
extern "system" {
    fn CreateFileMappingW(file: H, attr: H, protect: u32, high: u32, low: u32, name: H) -> H;
    fn MapViewOfFile(h: H, access: u32, high: u32, low: u32, size: usize) -> *mut c_void;
    fn CreateEventW(attr: H, manual: i32, initial: i32, name: H) -> H;
    fn SetEvent(h: H) -> i32;
    fn WaitForSingleObject(h: H, ms: u32) -> u32;
    fn GetCurrentProcess() -> H;
    fn DuplicateHandle(
        src: H,
        h: H,
        dest: H,
        out: *mut H,
        access: u32,
        inherit: i32,
        options: u32,
    ) -> i32;
    fn CloseHandle(h: H) -> i32;
    fn UnmapViewOfFile(p: H) -> i32;
}
extern "C" {
    fn transform(data: *mut f32, count: u32);
}

const CAP: u32 = 8192 * 128;
fn main() {
    // Single writer per phase. No Rust references into the buffer live across
    // the request event. Wait for the reply before reading or reusing it.
    unsafe {
        let nil = null_mut();
        let map = CreateFileMappingW(-1isize as H, nil, 4, 0, 64 + 4 * CAP, nil);
        let request = CreateEventW(nil, 0, 0, nil);
        let reply = CreateEventW(nil, 0, 0, nil);
        let handles = [map, request, reply];
        assert!(handles.iter().all(|h| !h.is_null()));
        let header = MapViewOfFile(map, 6, 0, 0, 0).cast::<u32>();
        assert!(!header.is_null());
        let data = header.add(16).cast::<f32>();
        let mut child = Command::new(
            std::env::current_exe()
                .unwrap()
                .with_file_name("worker.exe"),
        )
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
        let mut pipe = child.stdin.take().unwrap();
        for h in handles {
            let mut remote = nil;
            assert_ne!(
                DuplicateHandle(
                    GetCurrentProcess(),
                    h,
                    child.as_raw_handle(),
                    &mut remote,
                    0,
                    0,
                    2
                ),
                0
            );
            write!(pipe, "{} ", remote as usize).unwrap();
        }
        writeln!(pipe, "{CAP}").unwrap();
        drop(pipe);
        let mut sequence = 0u32;
        let mut round_trip = |ipc: bool, count: u32| {
            sequence += 1;
            // Producer writes every element. Exactly representable FP32 inputs.
            let value = (sequence % 1024) as f32;
            std::slice::from_raw_parts_mut(data, count as usize).fill(value);
            if ipc {
                header.write_volatile(count);
                header.add(1).write_volatile(sequence);
                assert_ne!(SetEvent(request), 0);
                assert_eq!(
                    WaitForSingleObject(reply, 5000),
                    0,
                    "worker failed or timed out"
                );
                assert_eq!(header.add(2).read_volatile(), sequence);
            } else {
                transform(data, count);
            }
            if count > 0 {
                assert_eq!(
                    data.add((sequence % count) as usize).read_volatile(),
                    2. * value + 1.
                );
            }
            value
        };

        println!("bytes,path,rounds,p50_us,p95_us,p99_us");
        for count in [0, 896, 8192, 8192 * 16, CAP] {
            let rounds = if count == CAP { 500 } else { 5000 };
            let mut samples = [Vec::new(), Vec::new()];
            for i in 0..rounds + 100 {
                for path in [i % 2, 1 - i % 2] {
                    let start = Instant::now();
                    let value = round_trip(path == 1, count);
                    let elapsed = start.elapsed().as_secs_f64() * 1e6;
                    if i >= 100 {
                        samples[path].push(elapsed);
                    }
                    if i == 99 || i == rounds + 99 {
                        assert!(std::slice::from_raw_parts(data, count as usize)
                            .iter()
                            .all(|&v| v == 2. * value + 1.));
                    }
                }
            }
            for (name, mut sample) in ["ffi", "ipc"].into_iter().zip(samples) {
                sample.sort_by(f64::total_cmp);
                let q = |p| sample[rounds * p / 100];
                println!(
                    "{},{name},{rounds},{:.3},{:.3},{:.3}",
                    4 * count,
                    q(50),
                    q(95),
                    q(99)
                );
            }
        }
        header.write_volatile(u32::MAX);
        assert_ne!(SetEvent(request), 0);
        assert!(child.wait().unwrap().success());
        UnmapViewOfFile(header.cast());
        for h in handles {
            CloseHandle(h);
        }
    }
}
