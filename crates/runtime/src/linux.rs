use super::*;
use std::os::{
    fd::{AsRawFd, FromRawFd, OwnedFd},
    unix::process::CommandExt,
};

pub struct Mapping {
    fd: OwnedFd,
    pub ptr: *mut u8,
}
impl Mapping {
    pub fn new() -> io::Result<Self> {
        // Only this descriptor is made inheritable, in the forked child.
        unsafe {
            let raw = libc::memfd_create(c"concord".as_ptr(), libc::MFD_CLOEXEC);
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            let fd = OwnedFd::from_raw_fd(raw);
            if libc::ftruncate(raw, CAP as i64) != 0 {
                return Err(io::Error::last_os_error());
            }
            let p = libc::mmap(
                std::ptr::null_mut(),
                CAP,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                raw,
                0,
            );
            if p == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { fd, ptr: p.cast() })
        }
    }
    pub fn prepare(&self, cmd: &mut Command) {
        let fd = self.fd.as_raw_fd();
        let parent = std::process::id();
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) < 0
                    || libc::fcntl(fd, libc::F_SETFD, 0) < 0
                {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() as u32 != parent {
                    return Err(io::Error::from_raw_os_error(libc::ESRCH));
                }
                Ok(())
            });
        }
    }
    pub fn attach(&self, _: &Child) -> io::Result<u64> {
        Ok(self.fd.as_raw_fd() as u64)
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            let result = libc::munmap(self.ptr.cast(), CAP);
            if cfg!(test) {
                assert_eq!(result, 0);
            }
        }
    }
}
