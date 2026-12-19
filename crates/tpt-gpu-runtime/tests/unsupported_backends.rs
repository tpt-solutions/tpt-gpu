//! `Device::new_rocm` / `Device::new_metal` must fail loudly, not silently
//! fall back to simulation (todo.md Phase 17, B8).

use tpt_gpu_runtime::{Device, ErrorCode};

#[test]
fn rocm_device_reports_unsupported_instead_of_simulating() {
    let err = Device::new_rocm(0).expect_err("ROCm must not return a device");
    assert_eq!(err.code, ErrorCode::DeviceNotFound);
    assert!(err.to_string().contains("ROCm"));
}

#[test]
fn metal_device_reports_unsupported_instead_of_simulating() {
    let err = Device::new_metal(0).expect_err("Metal must not return a device");
    assert_eq!(err.code, ErrorCode::DeviceNotFound);
    assert!(err.to_string().contains("Metal"));
}
