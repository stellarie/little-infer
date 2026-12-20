use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let gemm_build = manifest_dir.join("gemm").join("build");

    println!("cargo:rerun-if-changed=gemm/include/little_gemm.h");
    println!("cargo:rustc-link-search=native={}", gemm_build.display());
    println!("cargo:rustc-link-lib=dylib=little_gemm");

    #[cfg(target_os = "linux")]
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", gemm_build.display());
}
