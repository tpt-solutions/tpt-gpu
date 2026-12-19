// Build script for the Python extension module.
//
// With pyo3's `extension-module` feature, the CPython symbols (_PyBaseObject_Type,
// _PyErr_SetString, ...) are intentionally left unresolved at link time: the
// interpreter that loads the .so/.dylib provides them. Linux and Windows accept
// that by default, but Apple's ld64 rejects undefined symbols in a dylib unless
// they are told to be resolved dynamically at load time.
fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
