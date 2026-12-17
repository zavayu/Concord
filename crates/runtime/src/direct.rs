use super::*;
use libloading::Library;
use std::ffi::c_void;
type Call = unsafe extern "C" fn(*mut c_void, *mut Frame, *mut u8) -> i32;
type Destroy = unsafe extern "C" fn(*mut c_void);

// Benchmark-only. The trusted bridge and its v1 symbols live through destruction.
pub struct Direct {
    _lib: Library,
    state: *mut c_void,
    call: Call,
    destroy: Destroy,
    pub slot: Vec<u8>,
}
impl Direct {
    pub fn new() -> io::Result<Self> {
        let path = native().join(libloading::library_filename("concord_bridge"));
        unsafe {
            let lib = Library::new(path).map_err(io::Error::other)?;
            let create = lib
                .get::<unsafe extern "C" fn(*const std::ffi::c_char) -> *mut c_void>(b"cc_create")
                .map_err(io::Error::other)?;
            let call = *lib.get::<Call>(b"cc_call").map_err(io::Error::other)?;
            let destroy = *lib
                .get::<Destroy>(b"cc_destroy")
                .map_err(io::Error::other)?;
            let root =
                std::ffi::CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")).unwrap();
            let state = create(root.as_ptr());
            if state.is_null() {
                return Err(bad("native init"));
            }
            Ok(Self {
                _lib: lib,
                state,
                call,
                destroy,
                slot: vec![0; CAP],
            })
        }
    }
    pub fn exchange(&mut self, f: &mut Frame) -> io::Result<()> {
        // The bridge copies into the bounded slot synchronously and retains no borrow.
        if unsafe { (self.call)(self.state, f, self.slot.as_mut_ptr()) } != 0 {
            return Err(bad("native rejection"));
        }
        Ok(())
    }
}
impl Drop for Direct {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.state) }
    }
}
