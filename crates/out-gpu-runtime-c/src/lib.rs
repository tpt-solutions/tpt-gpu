//! TPT Runtime - C ABI
//!
//! Stable C interface over `tpt-gpu-runtime`. Generated header:
//! `include/tptr/tptr_capi.h` (see `cbindgen.toml`).
//!
//! Safety model: every export that touches a device goes through
//! [`run_on_device`], which rejects null pointers, recovers a poisoned mutex,
//! and catches Rust panics. A panic must never unwind across the `extern "C"`
//! boundary (that is undefined behaviour), so it is converted to
//! `ErrorGeneric` with a message readable via `tptr_last_error`.
#![allow(non_camel_case_types)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;
use tpt_gpu_runtime::device::DeviceProperties;
use tpt_gpu_runtime::{
    Device, ErrorCode, Kernel, KernelConfig, KernelHandle, MemAccess, MemType, MemoryAllocation,
    MemoryRegion, TptrError,
};

/// Opaque device handle (owns a `Mutex<Device>`).
pub struct tptr_device_t {
    inner: Mutex<Device>,
}

/// Opaque memory allocation handle.
pub struct tptr_memory_t {
    inner: MemoryAllocation,
}

/// Opaque kernel handle.
pub struct tptr_kernel_t {
    inner: Kernel,
}

/// Opaque kernel-launch configuration handle.
pub struct tptr_kernel_config_t {
    inner: KernelConfig,
}

/// Opaque kernel-launch result handle.
pub struct tptr_kernel_handle_t {
    inner: KernelHandle,
}

/// Status codes returned by the C API.
#[repr(i32)]
#[derive(Debug, PartialEq, Eq)]
pub enum tptr_status_t {
    TptrOk = 0,
    ErrorGeneric = -1,
    ErrorOutOfMemory = -2,
    ErrorInvalidAddress = -3,
    ErrorArgumentMismatch = -4,
    ErrorConfiguration = -5,
    ErrorInvalidKernel = -6,
    ErrorNullPointer = -7,
}

fn map_err(err: &TptrError) -> tptr_status_t {
    match err.code {
        ErrorCode::OutOfMemory => tptr_status_t::ErrorOutOfMemory,
        ErrorCode::InvalidAddress => tptr_status_t::ErrorInvalidAddress,
        ErrorCode::ArgumentMismatch => tptr_status_t::ErrorArgumentMismatch,
        ErrorCode::ConfigurationError => tptr_status_t::ErrorConfiguration,
        ErrorCode::InvalidKernel => tptr_status_t::ErrorInvalidKernel,
        _ => tptr_status_t::ErrorGeneric,
    }
}

thread_local! {
    /// Last error message storage (thread-local for safety).
    static LAST_ERROR: std::cell::RefCell<String> =
        const { std::cell::RefCell::new(String::new()) };
}

fn set_last_error(msg: &str) {
    LAST_ERROR.with(|e| e.borrow_mut().clone_from(&msg.to_string()));
}

fn store_err(err: &TptrError) -> tptr_status_t {
    set_last_error(&err.to_string());
    map_err(err)
}

/// Run `f` with exclusive access to the device behind `dev`.
///
/// Returns `Err(ErrorNullPointer)` for a null handle and `Err(ErrorGeneric)` if
/// `f` panicked. A mutex poisoned by an earlier panic is recovered, because the
/// device state is still usable for the next call.
fn run_on_device<R>(
    dev: *mut tptr_device_t,
    f: impl FnOnce(&mut Device) -> R,
) -> Result<R, tptr_status_t> {
    if dev.is_null() {
        return Err(tptr_status_t::ErrorNullPointer);
    }
    // SAFETY: the caller passes a handle obtained from `tptr_device_create`/`open`
    // and not yet destroyed. Null is rejected above.
    let dev_ref: &tptr_device_t = unsafe { &*dev };
    catch_unwind(AssertUnwindSafe(|| {
        let mut guard = dev_ref.inner.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut guard)
    }))
    .map_err(|_| {
        set_last_error("internal panic in tptr runtime");
        tptr_status_t::ErrorGeneric
    })
}

/// Run a non-device operation, converting any panic into `None`.
fn catch_panic<R>(f: impl FnOnce() -> R) -> Option<R> {
    catch_unwind(AssertUnwindSafe(f)).ok()
}

#[no_mangle]
pub extern "C" fn tptr_device_create(
    index: u32,
    total_memory_bytes: u64,
    out: *mut *mut tptr_device_t,
) -> tptr_status_t {
    if out.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let created = catch_panic(|| {
        let props =
            DeviceProperties::simulated(&format!("TPT Device {}", index), total_memory_bytes);
        Device::new_simulated(index as u64, props)
    });
    let Some(dev) = created else {
        set_last_error("internal panic while creating device");
        return tptr_status_t::ErrorGeneric;
    };
    unsafe {
        *out = Box::into_raw(Box::new(tptr_device_t {
            inner: Mutex::new(dev),
        }))
    };
    tptr_status_t::TptrOk
}

/// Open the best available device backend. When the `cuda` feature is enabled
/// and an NVIDIA GPU is present this returns a real CUDA-backed device;
/// otherwise it falls back to the simulated device. Mirrors the Rust
/// `Device::open()` entry point used by external integrations.
#[no_mangle]
pub extern "C" fn tptr_device_open(_index: u32, out: *mut *mut tptr_device_t) -> tptr_status_t {
    if out.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    match catch_panic(Device::open) {
        Some(Ok(dev)) => {
            unsafe {
                *out = Box::into_raw(Box::new(tptr_device_t {
                    inner: Mutex::new(dev),
                }))
            };
            tptr_status_t::TptrOk
        }
        Some(Err(e)) => store_err(&e),
        None => {
            set_last_error("internal panic while opening device");
            tptr_status_t::ErrorGeneric
        }
    }
}

/// Returns non-zero if the device is backed by real hardware (e.g. CUDA).
#[no_mangle]
pub extern "C" fn tptr_device_is_real(dev: *mut tptr_device_t) -> u32 {
    run_on_device(dev, |d| d.is_real() as u32).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn tptr_device_destroy(dev: *mut tptr_device_t) {
    if !dev.is_null() {
        unsafe { drop(Box::from_raw(dev)) };
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_allocate(
    dev: *mut tptr_device_t,
    size: u64,
    mem_type: u32,
    access: u32,
    out: *mut *mut tptr_memory_t,
) -> tptr_status_t {
    if out.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let mt = match mem_type {
        1 => MemType::HostPinned,
        2 => MemType::Managed,
        _ => MemType::Device,
    };
    let acc = match access {
        1 => MemAccess::ReadOnly,
        2 => MemAccess::WriteOnly,
        _ => MemAccess::ReadWrite,
    };
    let result = match run_on_device(dev, |d| d.allocate(size, MemoryRegion::Global, mt, acc)) {
        Ok(r) => r,
        Err(status) => return status,
    };
    match result {
        Ok(alloc) => {
            unsafe { *out = Box::into_raw(Box::new(tptr_memory_t { inner: alloc })) };
            tptr_status_t::TptrOk
        }
        Err(e) => store_err(&e),
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_free(
    dev: *mut tptr_device_t,
    mem: *mut tptr_memory_t,
) -> tptr_status_t {
    if dev.is_null() || mem.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let alloc = unsafe { (*mem).inner.clone() };
    let outcome = run_on_device(dev, |d| d.free(&alloc));
    // The handle is consumed even on failure, matching the documented contract.
    unsafe { drop(Box::from_raw(mem)) };
    match outcome {
        Ok(Ok(())) => tptr_status_t::TptrOk,
        Ok(Err(e)) => store_err(&e),
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_memcpy_htod(
    dev: *mut tptr_device_t,
    dst: *mut tptr_memory_t,
    src: *const u8,
    size: u64,
    dst_offset: u64,
) -> tptr_status_t {
    if dst.is_null() || src.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let slice = unsafe { std::slice::from_raw_parts(src, size as usize) };
    let alloc = unsafe { (*dst).inner.clone() };
    match run_on_device(dev, |d| d.memcpy_htod(&alloc, slice, size, dst_offset)) {
        Ok(Ok(())) => tptr_status_t::TptrOk,
        Ok(Err(e)) => store_err(&e),
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_memcpy_dtoh(
    dev: *mut tptr_device_t,
    src: *mut tptr_memory_t,
    dst: *mut u8,
    size: u64,
    src_offset: u64,
) -> tptr_status_t {
    if src.is_null() || dst.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(dst, size as usize) };
    let alloc = unsafe { (*src).inner.clone() };
    match run_on_device(dev, |d| d.memcpy_dtoh(slice, &alloc, size, src_offset)) {
        Ok(Ok(())) => tptr_status_t::TptrOk,
        Ok(Err(e)) => store_err(&e),
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_create_kernel(
    dev: *mut tptr_device_t,
    name: *const std::os::raw::c_char,
    out: *mut *mut tptr_kernel_t,
) -> tptr_status_t {
    if out.is_null() || name.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned();
    match run_on_device(dev, |d| d.create_kernel(&name)) {
        Ok(kernel) => {
            unsafe { *out = Box::into_raw(Box::new(tptr_kernel_t { inner: kernel })) };
            tptr_status_t::TptrOk
        }
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_load_module(
    dev: *mut tptr_device_t,
    tptir_text: *const std::os::raw::c_char,
    out: *mut *mut tptr_kernel_t,
) -> tptr_status_t {
    if out.is_null() || tptir_text.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let text = unsafe { std::ffi::CStr::from_ptr(tptir_text) }
        .to_string_lossy()
        .into_owned();
    match run_on_device(dev, |d| d.load_module(&text)) {
        Ok(Ok(kernel)) => {
            unsafe { *out = Box::into_raw(Box::new(tptr_kernel_t { inner: kernel })) };
            tptr_status_t::TptrOk
        }
        Ok(Err(e)) => store_err(&e),
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_kernel_destroy(kernel: *mut tptr_kernel_t) {
    if !kernel.is_null() {
        unsafe { drop(Box::from_raw(kernel)) };
    }
}

#[no_mangle]
pub extern "C" fn tptr_kernel_config_create(
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    block_y: u32,
    block_z: u32,
    out: *mut *mut tptr_kernel_config_t,
) -> tptr_status_t {
    if out.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let cfg = KernelConfig::new((grid_x, grid_y, grid_z), (block_x, block_y, block_z));
    unsafe { *out = Box::into_raw(Box::new(tptr_kernel_config_t { inner: cfg })) };
    tptr_status_t::TptrOk
}

#[no_mangle]
pub extern "C" fn tptr_kernel_config_destroy(cfg: *mut tptr_kernel_config_t) {
    if !cfg.is_null() {
        unsafe { drop(Box::from_raw(cfg)) };
    }
}

#[no_mangle]
pub extern "C" fn tptr_device_launch_kernel(
    dev: *mut tptr_device_t,
    kernel: *mut tptr_kernel_t,
    cfg: *mut tptr_kernel_config_t,
    out: *mut *mut tptr_kernel_handle_t,
) -> tptr_status_t {
    if kernel.is_null() || cfg.is_null() || out.is_null() {
        return tptr_status_t::ErrorNullPointer;
    }
    let k = unsafe { (*kernel).inner.clone() };
    let c = unsafe { (*cfg).inner.clone() };
    match run_on_device(dev, |d| d.launch_kernel(&k, &c, &[])) {
        Ok(handle) => {
            unsafe { *out = Box::into_raw(Box::new(tptr_kernel_handle_t { inner: handle })) };
            tptr_status_t::TptrOk
        }
        Err(status) => status,
    }
}

#[no_mangle]
pub extern "C" fn tptr_kernel_handle_destroy(handle: *mut tptr_kernel_handle_t) {
    if !handle.is_null() {
        unsafe { drop(Box::from_raw(handle)) };
    }
}

#[no_mangle]
pub extern "C" fn tptr_kernel_handle_is_complete(handle: *mut tptr_kernel_handle_t) -> bool {
    if handle.is_null() {
        return false;
    }
    let h = unsafe { &(*handle).inner };
    catch_panic(|| h.is_complete()).unwrap_or(false)
}

#[no_mangle]
pub extern "C" fn tptr_device_synchronize(dev: *mut tptr_device_t) {
    // Errors are reported via tptr_last_error; the void signature is kept for ABI stability.
    let _ = run_on_device(dev, |d| d.synchronize());
}

/// Returns the last error message for the calling thread, or NULL if none.
#[no_mangle]
pub extern "C" fn tptr_last_error() -> *const std::os::raw::c_char {
    LAST_ERROR.with(|e| {
        let s = e.borrow();
        if s.is_empty() {
            std::ptr::null()
        } else {
            // Leak the CString for the caller to read; it is tiny and bounded.
            let c = std::ffi::CString::new(s.clone()).unwrap_or_default();
            c.into_raw()
        }
    })
}

/// Frees a string previously returned by `tptr_last_error`.
#[no_mangle]
pub extern "C" fn tptr_string_free(s: *mut std::os::raw::c_char) {
    if !s.is_null() {
        unsafe { drop(std::ffi::CString::from_raw(s)) };
    }
}

/// Returns the major version of the runtime.
#[no_mangle]
pub extern "C" fn tptr_version_major() -> u32 {
    env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap_or(0)
}

/// Returns the minor version of the runtime.
#[no_mangle]
pub extern "C" fn tptr_version_minor() -> u32 {
    env!("CARGO_PKG_VERSION_MINOR").parse().unwrap_or(0)
}

/// Returns the patch version of the runtime.
#[no_mangle]
pub extern "C" fn tptr_version_patch() -> u32 {
    env!("CARGO_PKG_VERSION_PATCH").parse().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_sim_device() -> *mut tptr_device_t {
        let mut dev: *mut tptr_device_t = std::ptr::null_mut();
        let st = tptr_device_create(0, 1 << 30, &mut dev);
        assert!(matches!(st, tptr_status_t::TptrOk));
        dev
    }

    #[test]
    fn null_device_is_rejected_not_dereferenced() {
        assert_eq!(tptr_device_is_real(std::ptr::null_mut()), 0);
        tptr_device_synchronize(std::ptr::null_mut());
        let mut out: *mut tptr_memory_t = std::ptr::null_mut();
        let st = tptr_device_allocate(std::ptr::null_mut(), 16, 0, 0, &mut out);
        assert!(matches!(st, tptr_status_t::ErrorNullPointer));
    }

    #[test]
    fn panic_inside_device_call_becomes_error_and_device_recovers() {
        let dev = new_sim_device();
        // Panic while holding the device lock: this poisons the mutex.
        let poisoned: Result<(), tptr_status_t> = run_on_device(dev, |_| panic!("boom"));
        assert!(matches!(poisoned, Err(tptr_status_t::ErrorGeneric)));

        // The poisoned device must still answer instead of aborting the process.
        let mut out: *mut tptr_memory_t = std::ptr::null_mut();
        let st = tptr_device_allocate(dev, 64, 0, 0, &mut out);
        assert!(matches!(st, tptr_status_t::TptrOk));
        assert!(!out.is_null());
        assert_eq!(tptr_device_free(dev, out), tptr_status_t::TptrOk);
        tptr_device_destroy(dev);
    }
}
