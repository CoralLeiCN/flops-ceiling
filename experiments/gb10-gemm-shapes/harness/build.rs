fn main() {
    let cuda = "/usr/local/cuda";
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
}
