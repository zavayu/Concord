use super::*;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use windows_sys::Win32::{
    Foundation::*,
    System::{JobObjects::*, Memory::*, Threading::GetCurrentProcess},
};

pub struct Mapping {
    file: OwnedHandle,
    job: OwnedHandle,
    pub ptr: *mut u8,
}
unsafe fn owned(h: HANDLE) -> io::Result<OwnedHandle> {
    if h.is_null() {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { OwnedHandle::from_raw_handle(h) })
    }
}
impl Mapping {
    pub fn new() -> io::Result<Self> {
        // Unnamed, noninheritable kernel objects. Keep the job alive until reaping.
        unsafe {
            let job = owned(CreateJobObjectW(std::ptr::null(), std::ptr::null()))?;
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if SetInformationJobObject(
                job.as_raw_handle(),
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of_val(&info) as u32,
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let file = owned(CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                CAP as u32,
                std::ptr::null(),
            ))?;
            let ptr: *mut u8 = MapViewOfFile(file.as_raw_handle(), FILE_MAP_WRITE, 0, 0, CAP)
                .Value
                .cast();
            if ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { file, job, ptr })
        }
    }
    pub fn prepare(&self, _: &mut Command) {}
    pub fn attach(&self, child: &Child) -> io::Result<u64> {
        let mut copy = std::ptr::null_mut();
        unsafe {
            if AssignProcessToJobObject(self.job.as_raw_handle(), child.as_raw_handle()) == 0
                || DuplicateHandle(
                    GetCurrentProcess(),
                    self.file.as_raw_handle(),
                    child.as_raw_handle(),
                    &mut copy,
                    0,
                    0,
                    DUPLICATE_SAME_ACCESS,
                ) == 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(copy as u64)
    }
}
impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe {
            let released = UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ptr.cast(),
            });
            if cfg!(test) {
                assert_ne!(released, 0);
            }
        }
    }
}
