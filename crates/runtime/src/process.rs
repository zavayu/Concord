use super::*;
use std::{
    io::{Read, Write},
    process::{ChildStdin, Stdio},
    sync::mpsc::{self, Receiver},
    thread::{self, JoinHandle},
};

pub struct Process {
    child: Child,
    input: Option<ChildStdin>,
    replies: Option<Receiver<Frame>>,
    reader: Option<JoinHandle<()>>,
    pub slot: Mapping,
    reaped: bool,
}
impl Process {
    #[cfg(feature = "fault-tests")]
    pub fn test_kill(&mut self) -> io::Result<()> {
        self.child.kill()?;
        self.child.wait()?;
        Ok(())
    }
    pub fn start(mut cmd: Command) -> io::Result<Self> {
        let slot = Mapping::new()?;
        if cfg!(feature = "bundle") {
            let dir = std::path::PathBuf::from(cmd.get_program());
            cmd.current_dir(dir.parent().ok_or_else(|| bad("worker path"))?);
        } else {
            cmd.current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
        }
        slot.prepare(&mut cmd);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
        // Linux delivers PDEATHSIG when the spawning *thread* exits. A
        // request thread can end while the model stays warm. Spawn from
        // the reader instead, whose lifetime matches the control pipe.
        let (ready, startup) = mpsc::sync_channel(0);
        let (tx, rx) = mpsc::sync_channel(1);
        let reader = thread::Builder::new()
            .name("concord-control".into())
            .spawn(move || {
                let mut child = match cmd.spawn() {
                    Ok(child) => child,
                    Err(error) => {
                        let _ = ready.send(Err(error));
                        return;
                    }
                };
                let mut out = child.stdout.take().unwrap();
                if let Err(mpsc::SendError(Ok(mut abandoned))) = ready.send(Ok(child)) {
                    let _ = abandoned.kill();
                    let _ = abandoned.wait();
                    return;
                }
                let mut frame = [0u64; 12];
                while out.read_exact(bytemuck::bytes_of_mut(&mut frame)).is_ok() {
                    if tx.send(frame).is_err() {
                        break;
                    }
                }
            })?;
        let child = match startup.recv().map_err(|_| bad("spawn thread"))? {
            Ok(child) => child,
            Err(e) => {
                let _ = reader.join();
                return Err(e);
            }
        };
        let mut p = Self {
            child,
            input: None,
            replies: Some(rx),
            reader: Some(reader),
            slot,
            reaped: false,
        };
        let handle = p.slot.attach(&p.child)?;
        let mut input = p.child.stdin.take().unwrap();
        input.write_all(&handle.to_le_bytes())?;
        p.input = Some(input);
        Ok(p)
    }
    pub fn exchange(
        &mut self,
        f: &mut Frame,
        deadline: Instant,
        cancel: &Cancel,
    ) -> io::Result<()> {
        // At most one 96-byte command can be pending in an otherwise empty pipe.
        self.input
            .as_mut()
            .ok_or_else(|| bad("closed"))?
            .write_all(bytemuck::bytes_of(f))?;
        loop {
            cancel.check()?;
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match self
                .replies
                .as_ref()
                .unwrap()
                .recv_timeout(left.min(Duration::from_millis(5)))
            {
                Ok(reply) => {
                    cancel.check()?;
                    *f = reply;
                    return Ok(());
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
    pub fn finish(&mut self, graceful: bool) -> io::Result<()> {
        if self.reaped {
            return Ok(());
        }
        self.input.take();
        self.replies.take();
        let until = Instant::now() + Duration::from_secs(2);
        while graceful && self.child.try_wait()?.is_none() && Instant::now() < until {
            thread::sleep(Duration::from_millis(1));
        }
        if self.child.try_wait()?.is_none() {
            let _ = self.child.kill();
        }
        let status = self.child.wait()?;
        self.reaped = true;
        if let Some(reader) = self.reader.take() {
            reader.join().map_err(|_| bad("reader"))?
        }
        if graceful && !status.success() {
            return Err(bad("shutdown failed"));
        }
        Ok(())
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.finish(false);
        if cfg!(test) {
            assert!(self.reaped && self.reader.is_none());
        }
    }
}
