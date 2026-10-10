//! Experiment-only cuBLASLt inventory and measurement driver. The private ABI
//! and resource ownership pattern are shared with the parent package.
#![allow(dead_code)]
mod analysis;
mod engine;
#[path = "../../../../src/ffi.rs"]
mod ffi;
mod inputs;
mod native;
mod outputs;
mod roofline;
mod run;
mod tensor;
mod theory;
use ffi::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    ffi::CStr,
    fs,
    io::Write,
    path::Path,
    ptr::null_mut,
    time::{SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, String>;
unsafe extern "C" {
    fn cublasLtMatmulAlgoConfigSetAttribute(
        algo: *mut Algo,
        attr: i32,
        buf: *const std::ffi::c_void,
        size: usize,
    ) -> i32;
    fn cublasLtMatmulAlgoCheck(
        lt: Handle,
        op: Handle,
        a: Handle,
        b: Handle,
        c: Handle,
        d: Handle,
        algo: *const Algo,
        result: *mut Heuristic,
    ) -> i32;
}
fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
fn check(status: i32, name: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(format!("{name}: status {status}"))
    }
}
struct Object {
    ptr: Handle,
    destroy: unsafe extern "C" fn(Handle) -> i32,
}
impl Object {
    fn new(
        create: impl FnOnce(*mut Handle) -> i32,
        destroy: unsafe extern "C" fn(Handle) -> i32,
        name: &str,
    ) -> Result<Self> {
        let mut ptr = null_mut();
        check(create(&mut ptr), name)?;
        Ok(Self { ptr, destroy })
    }
}
impl Drop for Object {
    fn drop(&mut self) {
        unsafe {
            (self.destroy)(self.ptr);
        }
    }
}
struct Buffer {
    ptr: Handle,
    len: usize,
}
impl Buffer {
    fn new(len: usize) -> Result<Self> {
        let mut ptr = null_mut();
        if len > 0 {
            check(unsafe { cudaMalloc(&mut ptr, len) }, "cudaMalloc")?;
        }
        Ok(Self { ptr, len })
    }
    fn upload(data: &[u8]) -> Result<Self> {
        let b = Self::new(data.len())?;
        if !data.is_empty() {
            check(
                unsafe { cudaMemcpy(b.ptr, data.as_ptr().cast(), data.len(), 1) },
                "upload",
            )?;
        }
        Ok(b)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Mode {
    name: String,
    a: i32,
    b: i32,
    output: i32,
    compute: i32,
    scale_a: i32,
    scale_b: i32,
}
impl Mode {
    fn scalar_type(&self) -> i32 {
        match self.compute {
            64 => 2,
            72 => 10,
            70 => 1,
            _ => 0,
        }
    }
    fn tensor(&self) -> bool {
        self.compute != 69
    }
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Shape {
    m: usize,
    n: usize,
    k: usize,
}
impl Shape {
    fn name(self) -> String {
        format!("{}x{}x{}", self.m, self.n, self.k)
    }
}
fn dtype(t: i32) -> &'static str {
    match t {
        0 => "fp32",
        1 => "fp64",
        2 => "fp16",
        14 => "bf16",
        28 => "e4m3",
        29 => "e5m2",
        31 => "e2m3",
        32 => "e3m2",
        33 => "e2m1",
        3 => "i8",
        8 => "u8",
        16 => "i4",
        18 => "u4",
        10 => "i32",
        _ => "unknown",
    }
}
fn modes() -> Vec<Mode> {
    let mut out = vec![];
    let mut add = |a, b, output, compute, scale_a, scale_b| {
        out.push(Mode {
            name: format!(
                "{}-{}-s{}-{}-c{}-out{}",
                dtype(a),
                dtype(b),
                scale_a,
                scale_b,
                compute,
                dtype(output)
            ),
            a,
            b,
            output,
            compute,
            scale_a,
            scale_b,
        })
    };
    add(0, 0, 0, 77, -1, -1);
    add(0, 0, 0, 69, -1, -1);
    for t in [2, 14] {
        for o in [0, t] {
            add(t, t, o, 68, -1, -1);
        }
    }
    add(2, 2, 2, 64, -1, -1);
    add(1, 1, 1, 70, -1, -1);
    for a in [3, 8, 16, 18] {
        for b in [3, 8, 16, 18] {
            if (a < 16) == (b < 16) {
                add(a, b, 10, 72, -1, -1);
            }
        }
    }
    for a in [28, 29, 31, 32, 33] {
        for b in [28, 29, 31, 32, 33] {
            for s in [0, 1, 2] {
                for o in [0, 14, 2] {
                    add(a, b, o, 68, s, s);
                }
            }
        }
    }
    // Library-specific FP8 scaling controls and mixed FP4/FP8 block layouts.
    for a in [28, 29] {
        for b in [28, 29] {
            for (sa, sb) in [(3, 3), (4, 4), (4, 5), (5, 4)] {
                add(a, b, 0, 68, sa, sb);
            }
        }
    }
    for a in [28, 29, 33] {
        for b in [28, 29, 33] {
            if a != b {
                add(
                    a,
                    b,
                    14,
                    68,
                    if a == 33 { 1 } else { 2 },
                    if b == 33 { 1 } else { 2 },
                );
            }
        }
    }
    out
}
fn attr<T>(op: Handle, key: i32, value: &T) -> Result<()> {
    check(
        unsafe {
            cublasLtMatmulDescSetAttribute(op, key, (value as *const T).cast(), size_of::<T>())
        },
        &format!("matmul attribute {key}"),
    )
}
fn layout(t: i32, rows: usize, cols: usize) -> Result<Object> {
    unsafe {
        Object::new(
            |p| cublasLtMatrixLayoutCreate(p, t, rows as u64, cols as u64, rows as i64),
            cublasLtMatrixLayoutDestroy,
            "layout",
        )
    }
}
struct Descriptors {
    lt: Object,
    op: Object,
    ad: Object,
    bd: Object,
    cd: Object,
    pref: Object,
}
impl Descriptors {
    fn new(mode: &Mode, s: Shape, sa: Handle, sb: Handle) -> Result<Self> {
        unsafe {
            let lt = Object::new(|p| cublasLtCreate(p), cublasLtDestroy, "cublasLtCreate")?;
            let op = Object::new(
                |p| cublasLtMatmulDescCreate(p, mode.compute, mode.scalar_type()),
                cublasLtMatmulDescDestroy,
                "matmul descriptor",
            )?;
            attr(op.ptr, 3, &1_i32)?;
            attr(op.ptr, 4, &0_i32)?;
            if mode.scale_a >= 0 {
                attr(op.ptr, 31, &mode.scale_a)?;
                attr(op.ptr, 17, &sa)?;
            }
            if mode.scale_b >= 0 {
                attr(op.ptr, 32, &mode.scale_b)?;
                attr(op.ptr, 18, &sb)?;
            }
            let ad = layout(mode.a, s.k, s.m)?;
            let bd = layout(mode.b, s.k, s.n)?;
            let cd = layout(mode.output, s.m, s.n)?;
            let pref = Object::new(
                |p| cublasLtMatmulPreferenceCreate(p),
                cublasLtMatmulPreferenceDestroy,
                "preference",
            )?;
            let bytes = 64_usize * 1024 * 1024;
            check(
                cublasLtMatmulPreferenceSetAttribute(
                    pref.ptr,
                    1,
                    (&bytes as *const usize).cast(),
                    size_of::<usize>(),
                ),
                "workspace preference",
            )?;
            Ok(Self {
                lt,
                op,
                ad,
                bd,
                cd,
                pref,
            })
        }
    }
    fn heuristics(&self) -> Result<Vec<Heuristic>> {
        let mut hs = vec![Heuristic::default(); 32];
        let mut n = 0;
        check(
            unsafe {
                cublasLtMatmulAlgoGetHeuristic(
                    self.lt.ptr,
                    self.op.ptr,
                    self.ad.ptr,
                    self.bd.ptr,
                    self.cd.ptr,
                    self.cd.ptr,
                    self.pref.ptr,
                    32,
                    hs.as_mut_ptr(),
                    &mut n,
                )
            },
            "heuristics",
        )?;
        hs.truncate(n as usize);
        Ok(hs)
    }
}
fn flags(a: &Algo) -> Result<u64> {
    let mut flags = 0_u64;
    let mut n = 0;
    check(
        unsafe {
            cublasLtMatmulAlgoCapGetAttribute(a, 15, (&mut flags as *mut u64).cast(), 8, &mut n)
        },
        "numerical flags",
    )?;
    Ok(flags)
}
fn config(a: &Algo) -> Value {
    let mut o = serde_json::Map::new();
    for (key, name) in [
        (0, "id"),
        (1, "tile_id"),
        (2, "split_k"),
        (3, "reduction"),
        (4, "swizzle"),
        (5, "custom"),
        (6, "stages"),
        (7, "inner_shape"),
        (8, "cluster_shape"),
    ] {
        let mut value = 0_i32;
        let mut written = 0;
        let status = unsafe {
            cublasLtMatmulAlgoConfigGetAttribute(
                a,
                key,
                (&mut value as *mut i32).cast(),
                if key >= 7 { 2 } else { 4 },
                &mut written,
            )
        };
        o.insert(name.into(), json!({"value":value,"status":status}));
    }
    Value::Object(o)
}
fn device() -> Result<Value> {
    check(unsafe { cudaSetDevice(0) }, "cudaSetDevice")?;
    let mut props = serde_json::Map::new();
    for (key, name) in [
        (16, "sm_count"),
        (75, "cc_major"),
        (76, "cc_minor"),
        (38, "l2_bytes"),
        (1, "max_threads_block"),
        (39, "max_threads_sm"),
        (81, "shared_bytes_sm"),
        (82, "registers_sm"),
        (97, "shared_bytes_block_optin"),
        (106, "max_blocks_sm"),
        (10, "warp_size"),
        (13, "clock_khz"),
    ] {
        let mut v = 0;
        let s = unsafe { cudaDeviceGetAttribute(&mut v, key, 0) };
        props.insert(
            name.into(),
            json!({"value":if s==0{Some(v)}else{None},"status":s}),
        );
    }
    let (mut runtime, mut driver) = (0, 0);
    check(unsafe { cudaRuntimeGetVersion(&mut runtime) }, "runtime")?;
    check(unsafe { cudaDriverGetVersion(&mut driver) }, "driver")?;
    let mut pci = [0 as std::ffi::c_char; 32];
    check(
        unsafe { cudaDeviceGetPCIBusId(pci.as_mut_ptr(), 32, 0) },
        "pci",
    )?;
    Ok(
        json!({"properties":props,"runtime":runtime,"driver_api":driver,"cublasLt":unsafe{cublasLtGetVersion()},"pci_bus":unsafe{CStr::from_ptr(pci.as_ptr())}.to_string_lossy(),"libraries":fs::read_to_string("/proc/self/maps").unwrap_or_default().lines().filter(|l|l.contains("libcublas")||l.contains("libcudart")).collect::<Vec<_>>() }),
    )
}
fn inventory(out: &Path) -> Result<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    fs::write(
        out.join("device.json"),
        serde_json::to_vec_pretty(&device()?).unwrap(),
    )
    .map_err(|e| e.to_string())?;
    let scale = Buffer::upload(&vec![127; 1024 * 1024])?;
    let mut file = fs::File::create(out.join("library-probes.jsonl")).map_err(|e| e.to_string())?;
    let mut counts = (0, 0);
    for mode in modes() {
        for shape in [
            Shape {
                m: 128,
                n: 128,
                k: 256,
            },
            Shape {
                m: 4096,
                n: 4096,
                k: 4096,
            },
        ] {
            let result = (|| {
                let d = Descriptors::new(&mode, shape, scale.ptr, scale.ptr)?;
                let hs = d.heuristics()?;
                let cs=hs.iter().map(|h|json!({"status":h.state,"workspace":h.workspace_size,"waves":h.waves,"flags":flags(&h.algo).ok(),"config":config(&h.algo)})).collect::<Vec<_>>();
                Ok::<_, String>(cs)
            })();
            counts.0 += 1;
            if result.as_ref().is_ok_and(|cs| !cs.is_empty()) {
                counts.1 += 1;
            }
            writeln!(file,"{}",json!({"experiment":"GB10-GEMM-SHAPES-001","unix_ms":now(),"mode":mode,"shape":shape,"result":result,"scope":"descriptor/heuristic only; no GEMM executed"})).map_err(|e|e.to_string())?;
        }
    }
    println!(
        "Inventory: {} configurations, {} returned candidates; no execution claim",
        counts.0, counts.1
    );
    Ok(())
}
fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let result=match args.get(1).map(String::as_str){
        Some("inventory")=>inventory(Path::new(&args[2])),
        Some("case")=>run::case(Path::new(&args[2]),Path::new(&args[3])),
        Some("validate")=>run::validate(Path::new(&args[2]),Path::new(&args[3])),
        Some("native")=>run::native(Path::new(&args[2]),Path::new(&args[3])),
        Some("summarize-native")=>run::summarize_native(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("sweep")=>run::sweep(Path::new(&args[2]),Path::new(&args[3])),
        Some("predict")=>run::predictions(Path::new(&args[2]),Path::new(&args[3])),
        Some("summarize")=>analysis::summarize(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("confirm")=>analysis::confirm(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5])),
        Some("audit-partial")=>analysis::partial(Path::new(&args[2]),Path::new(&args[3])),
        Some("audit-stopped")=>roofline::stopped(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-plan")=>roofline::design(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-fixed-plan")=>roofline::fixed(Path::new(&args[2]),Path::new(&args[3])),
        Some("roofline-analyze")=>roofline::analyze(Path::new(&args[2]),Path::new(&args[3])),
        Some("diagnose-fp16")=>engine::diagnostic::run(Path::new(&args[2])),
        Some("preflight")=>run::preflight(Path::new(&args[2]),Path::new(&args[3])),
        Some("analyze-numerical")=>analysis::numerical(Path::new(&args[2]),Path::new(&args[3])),
        Some("export-profiles")=>analysis::export_profiles(Path::new(&args[2]),Path::new(&args[3])),
        Some("profile-selection")=>analysis::profile_selection(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("compile-native")=>native::compile(Path::new(&args[2])),
        Some("audit-native")=>native::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("execute-native")=>native::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("fp64-plan")=>run::fp64_plan(Path::new(&args[2])),
        Some("jobs")=>run::jobs(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-plan")=>tensor::plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-run")=>tensor::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-profile-plan")=>tensor::profiles(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("tensor-audit")=>tensor::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("tensor-theory")=>theory::analyze(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4])),
        Some("outputs-prepare")=>outputs::prepare(Path::new(&args[2])),
        Some("outputs-plan")=>outputs::plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-run")=>outputs::execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-confirm-plan")=>outputs::confirmation(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-profile-plan")=>outputs::profiles(Path::new(&args[2]),Path::new(&args[3])),
        Some("outputs-audit")=>outputs::audit(Path::new(&args[2]),Path::new(&args[3])),
        Some("compare")=>analysis::compare(Path::new(&args[2]),Path::new(&args[3]),Path::new(&args[4]),Path::new(&args[5])),
        Some("fixed-plan")=>analysis::fixed_plan(Path::new(&args[2]),Path::new(&args[3])),
        Some("rounding-compile")=>native::rounding_compile(Path::new(&args[2])),
        Some("rounding-execute")=>native::rounding_execute(Path::new(&args[2]),Path::new(&args[3])),
        Some("diagnostic-profile")=>engine::diagnostic::profile(Path::new(&args[2]),Path::new(&args[3])),
        Some("profile-jobs")=>run::profile_jobs(Path::new(&args[2]),Path::new(&args[3])),
        _=>Err("usage: inventory OUTPUT | validate INVENTORY OUTPUT | native VALIDATION OUTPUT | summarize-native VALIDATION NATIVE OUTPUT | sweep ELIGIBLE OUTPUT | case JOB OUTPUT".into())};
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
