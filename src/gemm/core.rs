use super::*;
use crate::ffi::*;
use std::{ffi::CStr, fs, ptr::null_mut};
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
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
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
    fn new(
        mode: &RawMode,
        s: Shape,
        sa: Handle,
        sb: Handle,
        workspace_bytes: usize,
    ) -> Result<Self> {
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
            let bytes = workspace_bytes;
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
    fn heuristics(&self, count: usize) -> Result<Vec<Heuristic>> {
        let mut hs = vec![Heuristic::default(); count];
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
                    count as i32,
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
            cublasLtMatmulAlgoCapGetAttribute(
                a,
                CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                (&mut flags as *mut u64).cast(),
                8,
                &mut n,
            )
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
pub(super) fn device(ordinal: i32) -> Result<Value> {
    let _device = DeviceGuard::select(ordinal)?;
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
        let s = unsafe { cudaDeviceGetAttribute(&mut v, key, ordinal) };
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
        unsafe { cudaDeviceGetPCIBusId(pci.as_mut_ptr(), 32, ordinal) },
        "pci",
    )?;
    Ok(
        json!({"properties":props,"runtime":runtime,"driver_api":driver,"cublasLt":unsafe{cublasLtGetVersion()},"pci_bus":unsafe{CStr::from_ptr(pci.as_ptr())}.to_string_lossy(),"libraries":fs::read_to_string("/proc/self/maps").unwrap_or_default().lines().filter(|l|l.contains("libcublas")||l.contains("libcudart")).filter_map(|l|l.split_whitespace().last()).collect::<std::collections::BTreeSet<_>>() }),
    )
}

struct DeviceGuard(i32);
impl DeviceGuard {
    fn select(device: i32) -> Result<Self> {
        let mut original = 0;
        check(unsafe { cudaGetDevice(&mut original) }, "current device")?;
        check(unsafe { cudaSetDevice(device) }, "select device")?;
        Ok(Self(original))
    }
}
impl Drop for DeviceGuard {
    fn drop(&mut self) {
        unsafe {
            cudaSetDevice(self.0);
        }
    }
}
struct ProfilerRange;
impl ProfilerRange {
    fn start() -> Result<Self> {
        check(unsafe { cudaProfilerStart() }, "profiler start")?;
        Ok(Self)
    }
}
impl Drop for ProfilerRange {
    fn drop(&mut self) {
        unsafe {
            cudaDeviceSynchronize();
            cudaProfilerStop();
        }
    }
}

use super::inputs::Operand;
use super::inputs::half;
struct Plan {
    #[cfg(feature = "cutile")]
    tile: Option<crate::tile::Kernel>,
    d: Descriptors,
    a: Buffer,
    b: Buffer,
    output: Buffer,
    workspace: Buffer,
    _sa: Buffer,
    _sb: Buffer,
    stream: Object,
    mode: RawMode,
    validation_policy: ValidationPolicy,
}
impl Drop for Plan {
    fn drop(&mut self) {
        unsafe {
            cudaStreamSynchronize(self.stream.ptr);
        }
    }
}
impl Plan {
    fn new(mode: &RawMode, s: Shape, a: &Operand, b: &Operand, c: &Config) -> Result<Self> {
        unsafe {
            let stream = Object::new(
                |p| cudaStreamCreateWithFlags(p, 1),
                cudaStreamDestroy,
                "stream",
            )?;
            let upload_scales = |a: &Operand, rows: usize| {
                if c.backend == Backend::Cutile && mode.a == 33 {
                    let cols = s.k / 16;
                    let packed: Vec<u8> = (0..rows)
                        .flat_map(|r| (0..cols).map(move |i| a.scales[inputs::offset(r, i, cols)]))
                        .collect();
                    Buffer::upload(&packed)
                } else {
                    Buffer::upload(&a.scales)
                }
            };
            let sa = upload_scales(a, s.m)?;
            let sb = upload_scales(b, s.n)?;
            let d = Descriptors::new(mode, s, sa.ptr, sb.ptr, c.tuning.workspace_bytes)?;
            #[allow(unused_mut)]
            let mut plan = Self {
                d,
                a: Buffer::upload(&a.bytes)?,
                b: Buffer::upload(&b.bytes)?,
                output: Buffer::new(c.mode.output.storage_bytes(s.m * s.n)?)?,
                workspace: Buffer::new(c.tuning.workspace_bytes)?,
                _sa: sa,
                _sb: sb,
                stream,
                mode: mode.clone(),
                validation_policy: c.validation.clone(),
                #[cfg(feature = "cutile")]
                tile: None,
            };
            #[cfg(feature = "cutile")]
            if c.backend == Backend::Cutile {
                plan.tile = Some(
                    crate::tile::Kernel::new(
                        c.device,
                        c.mode.cutile_precision()?,
                        plan.stream.ptr,
                        s,
                        plan.a.ptr,
                        plan.b.ptr,
                        plan._sa.ptr,
                        plan._sb.ptr,
                        plan.output.ptr,
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
            Ok(plan)
        }
    }
    fn sync(&self) -> Result<()> {
        check(
            unsafe { cudaStreamSynchronize(self.stream.ptr) },
            "synchronize",
        )
    }
    fn launch(&self, a: &Algo) -> Result<()> {
        #[cfg(feature = "cutile")]
        if let Some(tile) = &self.tile {
            return tile
                .launch([a.data[0] as usize, a.data[1] as usize, a.data[2] as usize])
                .map_err(|e| e.to_string());
        }
        let one = match self.mode.scalar_type() {
            2 => 0x3c00_u64,
            10 => 1,
            1 => 1_f64.to_bits(),
            _ => 1_f32.to_bits() as u64,
        };
        let zero = 0_u64;
        check(
            unsafe {
                cublasLtMatmul(
                    self.d.lt.ptr,
                    self.d.op.ptr,
                    (&one as *const u64).cast(),
                    self.a.ptr,
                    self.d.ad.ptr,
                    self.b.ptr,
                    self.d.bd.ptr,
                    (&zero as *const u64).cast(),
                    self.output.ptr,
                    self.d.cd.ptr,
                    self.output.ptr,
                    self.d.cd.ptr,
                    a,
                    self.workspace.ptr,
                    self.workspace.len,
                    self.stream.ptr,
                )
            },
            "matmul",
        )
    }
    fn poison(&self) -> Result<()> {
        check(
            unsafe { cudaMemsetAsync(self.output.ptr, 255, self.output.len, self.stream.ptr) },
            "poison",
        )
    }
    fn validation(&self, reference: &[(usize, f64)]) -> Result<Value> {
        self.sync()?;
        let mut bytes = vec![0_u8; self.output.len];
        check(
            unsafe { cudaMemcpy(bytes.as_mut_ptr().cast(), self.output.ptr, bytes.len(), 2) },
            "download",
        )?;
        let t = self.mode.output;
        let size = match t {
            0 | 10 => 4,
            1 => 8,
            _ => 2,
        };
        let read = |b: &[u8]| -> f64 {
            match t {
                0 => f32::from_ne_bytes(b.try_into().unwrap()) as f64,
                1 => f64::from_ne_bytes(b.try_into().unwrap()),
                10 => i32::from_ne_bytes(b.try_into().unwrap()) as f64,
                14 => {
                    f32::from_bits((u16::from_ne_bytes(b.try_into().unwrap()) as u32) << 16) as f64
                }
                2 => half(u16::from_ne_bytes(b.try_into().unwrap())) as f64,
                _ => unreachable!(),
            }
        };
        let finite = bytes.chunks_exact(size).all(|b| read(b).is_finite());
        let norm = reference.iter().map(|(_, v)| v * v).sum::<f64>();
        let rms = (norm / reference.len() as f64).sqrt();
        let (rel, abs) = (
            self.validation_policy.relative_limit,
            self.validation_policy.rms_limit,
        );
        let (mut err2, mut max_scaled, mut exact) = (0.0, 0.0_f64, true);
        for &(i, v) in reference {
            let got = read(&bytes[i * size..(i + 1) * size]);
            let err = (got - v).abs();
            exact &= got == v;
            err2 += err * err;
            max_scaled = max_scaled.max(err / (rel * v.abs() + abs * rms).max(1e-12));
        }
        let rr = (err2 / norm.max(1e-30)).sqrt();
        let passed = finite
            && if t == 10 {
                exact
            } else {
                rr < rel && max_scaled <= 1.0
            };
        Ok(
            json!({"samples":reference.len(),"all_outputs_finite":finite,"relative_rmse":rr,"max_scaled_error":max_scaled,"integer_exact":if t==10{Some(exact)}else{None},"passed":passed,"relative_limit":rel,"rms_limit":abs}),
        )
    }
}
fn graph(p: &Plan, a: &Algo, n: usize) -> Result<Object> {
    unsafe {
        check(cudaStreamBeginCapture(p.stream.ptr, 0), "capture begin")?;
        let launches = (0..n).try_for_each(|_| p.launch(a));
        let mut raw = null_mut();
        let status = cudaStreamEndCapture(p.stream.ptr, &mut raw);
        let graph = (!raw.is_null()).then_some(Object {
            ptr: raw,
            destroy: cudaGraphDestroy,
        });
        launches?;
        check(status, "capture end")?;
        let graph = graph.ok_or("empty graph")?;
        Object::new(
            |e| cudaGraphInstantiateWithFlags(e, graph.ptr, 0),
            cudaGraphExecDestroy,
            "instantiate",
        )
    }
}
fn replay(p: &Plan, g: &Object) -> Result<()> {
    check(
        unsafe { cudaGraphLaunch(g.ptr, p.stream.ptr) },
        "graph launch",
    )
}
fn measure(p: &Plan, g: Option<&Object>, algo: &Algo, count: usize) -> Result<f64> {
    unsafe {
        let start = Object::new(|e| cudaEventCreate(e), cudaEventDestroy, "event")?;
        let end = Object::new(|e| cudaEventCreate(e), cudaEventDestroy, "event")?;
        check(cudaEventRecord(start.ptr, p.stream.ptr), "event record")?;
        if let Some(g) = g {
            replay(p, g)?;
        } else {
            for _ in 0..count {
                p.launch(algo)?;
            }
        }
        check(cudaEventRecord(end.ptr, p.stream.ptr), "event record")?;
        check(cudaEventSynchronize(end.ptr), "event sync")?;
        let mut ms = 0.;
        check(cudaEventElapsedTime(&mut ms, start.ptr, end.ptr), "elapsed")?;
        if ms <= 0. || !ms.is_finite() {
            return Err("invalid elapsed".into());
        }
        Ok(ms as f64 / count as f64)
    }
}
pub(super) fn execute(c: &Config) -> Result<Value> {
    c.validate()?;
    let _device = DeviceGuard::select(c.device)?;
    let dev = device(c.device)?;
    let mode = &RawMode::from(&c.mode);
    let s = c.shape;
    let correctness = c.validation.samples == Samples::Exhaustive;
    let validation_only = c.execution == Execution::Validate;
    let profile = c.profile;
    let edge = c.inputs.edge_values;
    let replay_result = c.replay.as_ref();
    if let Some(saved) = replay_result {
        saved.validate(c, &dev)?;
    }
    let start = now();
    let tuning =
        !validation_only && replay_result.is_none() && c.tuning.selection == Selection::Tune;
    let tune_warmup = if !tuning { 0 } else { c.tuning.warmup };
    let tune_iterations = if !tuning { 0 } else { c.tuning.iterations };
    let final_warmup = c.timing.warmup;
    let a = inputs::generate(
        s.m,
        s.k,
        c.mode.a,
        c.mode.scale_a,
        c.inputs.seed_a,
        &c.inputs,
    )?;
    let b = inputs::generate(
        s.n,
        s.k,
        c.mode.b,
        c.mode.scale_b,
        c.inputs.seed_b,
        &c.inputs,
    )?;
    let expected = inputs::reference(s, &a, &b, &c.validation.samples)?;
    let p = Plan::new(mode, s, &a, &b, c)?;
    let footprints = json!({"a":a.bytes.len(),"b":b.bytes.len(),"output":p.output.len,"a_scales":a.scales.len(),"b_scales":b.scales.len(),"workspace_cap":p.workspace.len,"quantization_rmse_a":a.quantization_rmse,"quantization_rmse_b":b.quantization_rmse});
    let mut hs = if let Some(r) = replay_result {
        vec![Heuristic {
            algo: Algo { data: r.opaque },
            workspace_size: r.workspace,
            ..Heuristic::default()
        }]
    } else if c.backend == Backend::Cutile {
        tile_candidates(c)
    } else {
        p.d.heuristics(c.tuning.candidates)?
    };
    let mut search_checks = vec![];
    if c.backend == Backend::Cublaslt && replay_result.is_none() && mode.compute != 72 {
        let original = hs.clone();
        let mut seen = hs
            .iter()
            .map(|h| h.algo.data)
            .collect::<std::collections::BTreeSet<_>>();
        for h in original {
            if h.state != 0 {
                continue;
            }
            for &split in &c.tuning.split_k {
                let mut algo = h.algo;
                let reduction = 1_i32;
                let set_split = unsafe {
                    cublasLtMatmulAlgoConfigSetAttribute(
                        &mut algo,
                        2,
                        (&split as *const i32).cast(),
                        4,
                    )
                };
                let set_reduce = unsafe {
                    cublasLtMatmulAlgoConfigSetAttribute(
                        &mut algo,
                        3,
                        (&reduction as *const i32).cast(),
                        4,
                    )
                };
                if !seen.insert(algo.data) {
                    continue;
                }
                let mut checked = Heuristic::default();
                let status = if set_split == 0 && set_reduce == 0 {
                    unsafe {
                        cublasLtMatmulAlgoCheck(
                            p.d.lt.ptr,
                            p.d.op.ptr,
                            p.d.ad.ptr,
                            p.d.bd.ptr,
                            p.d.cd.ptr,
                            p.d.cd.ptr,
                            &algo,
                            &mut checked,
                        )
                    }
                } else {
                    -1
                };
                let accepted =
                    status == 0 && checked.state == 0 && checked.workspace_size <= p.workspace.len;
                search_checks.push(json!({"config":config(&algo),"set_status":[set_split,set_reduce],"check_status":status,"state":checked.state,"workspace":checked.workspace_size,"accepted":accepted}));
                if accepted {
                    checked.algo = algo;
                    hs.push(checked);
                }
            }
        }
    }
    if c.backend == Backend::Cublaslt && replay_result.is_some() {
        let mut h = Heuristic::default();
        check(
            unsafe {
                cublasLtMatmulAlgoCheck(
                    p.d.lt.ptr,
                    p.d.op.ptr,
                    p.d.ad.ptr,
                    p.d.bd.ptr,
                    p.d.cd.ptr,
                    p.d.cd.ptr,
                    &hs[0].algo,
                    &mut h,
                )
            },
            "saved algorithm check",
        )?;
        check(h.state, "saved algorithm state")?;
        if h.workspace_size > p.workspace.len {
            return Err("saved algorithm workspace exceeds cap".into());
        }
        // Shape transfer can change the required workspace and wave estimate.
        // Preserve the opaque algorithm, but report the checked current shape.
        hs[0].workspace_size = h.workspace_size;
        hs[0].waves = h.waves;
    }
    let mut records = vec![];
    let mut selected = None;
    let mut best = f64::INFINITY;
    for (i, h) in hs.iter().enumerate() {
        let mut rec = json!({"index":i,"opaque":h.algo.data,"workspace":h.workspace_size,"flags":null,"config":null,"waves":h.waves});
        let attempt = (|| -> Result<f64> {
            check(h.state, "heuristic state")?;
            if h.workspace_size > p.workspace.len {
                return Err("workspace exceeds cap".into());
            }
            let f = if c.backend == Backend::Cublaslt {
                rec["config"] = config(&h.algo);
                flags(&h.algo)?
            } else {
                rec["config"] = json!({"tile":[h.algo.data[0],h.algo.data[1],h.algo.data[2]]});
                0
            };
            rec["flags"] = json!(f);
            // Zero flags on block-scaled kernels require separate profiler evidence.
            if c.require_tensor_candidate
                && f != 0
                && f & CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK == 0
            {
                return Err("non-tensor candidate excluded".into());
            }
            if c.backend == Backend::Cublaslt
                && mode.compute == 77
                && (f
                    & (CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F
                        | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
                    != (CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F
                        | CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32))
            {
                return Err("non-TF32 candidate excluded".into());
            }
            if mode.compute == 69 && f & CUBLASLT_NUMERICAL_IMPL_FLAGS_TENSOR_OP_MASK != 0 {
                return Err("tensor fallback in full FP32".into());
            }
            p.poison()?;
            p.sync()?;
            let capture = if validation_only && profile {
                Some(ProfilerRange::start()?)
            } else {
                None
            };
            let launched = p.launch(&h.algo).and_then(|_| p.sync());
            drop(capture);
            launched?;
            let v = p.validation(&expected)?;
            let pass = v["passed"] == true;
            rec["validation"] = v;
            if !pass {
                return Err("candidate numerical validation failed".into());
            }
            if validation_only
                || replay_result.is_some()
                || c.tuning.selection == Selection::Heuristic
            {
                return Ok(0.);
            }
            for _ in 0..tune_warmup {
                p.launch(&h.algo)?;
            }
            p.sync()?;
            let g = if c.timing.kind == Timing::Graph {
                let g = graph(&p, &h.algo, tune_iterations)?;
                replay(&p, &g)?;
                p.sync()?;
                Some(g)
            } else {
                None
            };
            let mut times = vec![];
            for _ in 0..c.tuning.trials {
                times.push(measure(&p, g.as_ref(), &h.algo, tune_iterations)?);
            }
            rec["tuning_ms"] = json!(times);
            times.sort_by(f64::total_cmp);
            Ok(times[times.len() / 2])
        })();
        match attempt {
            Ok(ms) => {
                if ms < best {
                    best = ms;
                    selected = Some(i);
                }
            }
            Err(e) => {
                rec["error"] = json!(e);
                p.sync()?;
            }
        }
        records.push(rec);
        if selected.is_some() && c.tuning.selection == Selection::Heuristic {
            break;
        }
    }
    let Some(i) = selected else {
        return Err(format!("no validated candidate: {}", json!(records)));
    };
    let chosen = records[i].clone();
    let saved = SavedAlgorithm::new(c, &dev, hs[i].algo.data, hs[i].workspace_size);
    if validation_only {
        return Ok(
            json!({"schema_version":2,"configuration":c,"device":dev,"saved_algorithm":saved,"mode":mode,"shape":s,"edge_inputs":edge,"started_ms":start,"finished_ms":now(),"candidates":records,"selected":chosen,"footprints":footprints,"correctness_only":true,"exhaustive":correctness,"candidate_search_checks":search_checks}),
        );
    }
    let algo = &hs[i].algo;
    let warmup_started = now();
    for _ in 0..final_warmup {
        p.launch(algo)?;
    }
    p.sync()?;
    let count = c.timing.iterations;
    let g = if c.timing.kind == Timing::Graph {
        Some(graph(&p, algo, count)?)
    } else {
        None
    };
    if let Some(g) = &g {
        replay(&p, g)?;
        p.sync()?;
    }
    let measurement_started = now();
    let capture = if profile {
        Some(ProfilerRange::start()?)
    } else {
        None
    };
    let mut times = vec![];
    let mut trial_boundaries = vec![];
    let result = (|| {
        for _ in 0..c.timing.trials {
            let started = now();
            times.push(measure(&p, g.as_ref(), algo, count)?);
            let finished = now();
            let telemetry = if profile {
                json!(null)
            } else {
                serde_json::to_value(crate::telemetry(
                    dev["pci_bus"].as_str().ok_or("missing PCI identity")?,
                ))
                .map_err(|e| e.to_string())?
            };
            trial_boundaries.push(
                json!({"started_ms":started,"finished_ms":finished,"telemetry_after":telemetry}),
            );
        }
        Ok::<_, String>(())
    })();
    drop(capture);
    result?;
    let measurement_finished = now();
    let validation = p.validation(&expected)?;
    if validation["passed"] != true {
        return Err(format!("post-measurement validation failed: {validation}"));
    }
    let work = 2.0 * s.m as f64 * s.n as f64 * s.k as f64;
    let rates = times.iter().map(|ms| work / ms / 1e9).collect::<Vec<_>>();
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    Ok(
        json!({"schema_version":2,"configuration":c,"device":dev,"saved_algorithm":saved,"mode":mode,"shape":s,"started_ms":start,"warmup_started_ms":warmup_started,"measurement_started_ms":measurement_started,"measurement_finished_ms":measurement_finished,"finished_ms":now(),"candidates":records,"selected":chosen,"validation_after":validation,"footprints":footprints,"useful_ops":work,"unit":if mode.compute==72{"TOPS"}else{"TFLOPS"},"iterations":count,"warmup":final_warmup,"tune_warmup":tune_warmup,"tune_trials":if tuning{c.tuning.trials}else{0},"tune_iterations":tune_iterations,"candidate_search_checks":search_checks,"gpu_ms":times,"trial_boundaries":trial_boundaries,"rates":rates,"mean_rate":mean,"profile":profile,"saved_algorithm_replay":replay_result.is_some()}),
    )
}

fn tile_candidates(c: &Config) -> Vec<Heuristic> {
    let tiles = if c.mode.compute == Compute::PedanticFp32 {
        [
            [16, 16, 8],
            [16, 32, 8],
            [32, 16, 8],
            [32, 32, 8],
            [16, 16, 16],
            [16, 32, 16],
            [32, 16, 16],
            [32, 32, 16],
        ]
    } else {
        [
            [64, 64, 128],
            [128, 64, 128],
            [64, 128, 128],
            [128, 128, 128],
            [64, 64, 256],
            [128, 64, 256],
            [64, 128, 256],
            [128, 128, 256],
        ]
    };
    tiles
        .into_iter()
        .take(c.tuning.candidates)
        .map(|[m, n, k]| Heuristic {
            algo: Algo {
                data: [m, n, k, 0, 0, 0, 0, 0],
            },
            ..Default::default()
        })
        .collect()
}
pub(super) fn valid_tile(c: &Config, words: [u64; 8]) -> bool {
    tile_candidates(c).iter().any(|h| h.algo.data == words)
}
pub(super) fn probe(
    mode: &Mode,
    shape: Shape,
    device: i32,
    workspace: usize,
    candidates: usize,
) -> Result<Vec<Value>> {
    let _device = DeviceGuard::select(device)?;
    let scale = Buffer::upload(&vec![127; 1024 * 1024])?;
    let d = Descriptors::new(&RawMode::from(mode), shape, scale.ptr, scale.ptr, workspace)?;
    Ok(d.heuristics(candidates)?.iter().map(|h|json!({"status":h.state,"workspace":h.workspace_size,"waves":h.waves,"flags":flags(&h.algo).ok(),"config":config(&h.algo)})).collect())
}

/// Owned GEMM session for numerical diagnostics. This interface does not accept
/// unchecked pointers and never promotes failed validation to a performance result.
pub struct Inspection {
    plan: Plan,
    config: Config,
    // Drop the plan before restoring the caller's device.
    _device: DeviceGuard,
}
impl Inspection {
    pub fn new(c: &Config, a: &Operand, b: &Operand) -> Result<Self> {
        c.validate()?;
        if c.backend != Backend::Cublaslt {
            return Err("diagnostic inspection requires cuBLASLt".into());
        }
        for (operand, rows, t, scale) in [
            (a, c.shape.m, c.mode.a, c.mode.scale_a),
            (b, c.shape.n, c.mode.b, c.mode.scale_b),
        ] {
            let count = rows * c.shape.k;
            let expected = match t {
                DataType::Fp32 => count * 4,
                DataType::Fp64 => count * 8,
                DataType::Fp16 | DataType::Bf16 => count * 2,
                DataType::E2m1 => count / 2,
                DataType::E4m3 | DataType::E5m2 | DataType::Int8 => count,
                _ => return Err("unsupported diagnostic encoding".into()),
            };
            let scales = match scale {
                ScaleMode::None | ScaleMode::ScalarFp32 => 4,
                ScaleMode::Vec16E4m3 => rows.div_ceil(128) * (c.shape.k / 16).div_ceil(4) * 512,
                ScaleMode::Vec32E8m0 => rows.div_ceil(128) * (c.shape.k / 32).div_ceil(4) * 512,
                _ => return Err("unsupported diagnostic scaling".into()),
            };
            if operand.bytes.len() != expected
                || operand.scales.len() != scales
                || operand.decoded.len() != count
            {
                return Err("diagnostic operand length mismatch".into());
            }
        }
        let device = DeviceGuard::select(c.device)?;
        Ok(Self {
            plan: Plan::new(&RawMode::from(&c.mode), c.shape, a, b, c)?,
            config: c.clone(),
            _device: device,
        })
    }
    /// Include requested split/reduction mutations and retain backend rejections.
    pub fn algorithms(&self, splits: &[i32], reductions: &[i32]) -> Result<Vec<Value>> {
        let _device = DeviceGuard::select(self.config.device)?;
        let mut out = vec![];
        let mut seen = std::collections::BTreeSet::new();
        for h in self.plan.d.heuristics(self.config.tuning.candidates)? {
            for (split, reduction) in std::iter::once((0, 0)).chain(
                splits
                    .iter()
                    .flat_map(|s| reductions.iter().map(move |r| (*s, *r))),
            ) {
                let mut algo = h.algo;
                let mut statuses = [0, 0];
                if split != 0 {
                    unsafe {
                        statuses[0] = cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo,
                            2,
                            (&split as *const i32).cast(),
                            4,
                        );
                        statuses[1] = cublasLtMatmulAlgoConfigSetAttribute(
                            &mut algo,
                            3,
                            (&reduction as *const i32).cast(),
                            4,
                        );
                    }
                }
                if !seen.insert(algo.data) {
                    continue;
                }
                let mut checked = Heuristic::default();
                let status = unsafe {
                    cublasLtMatmulAlgoCheck(
                        self.plan.d.lt.ptr,
                        self.plan.d.op.ptr,
                        self.plan.d.ad.ptr,
                        self.plan.d.bd.ptr,
                        self.plan.d.cd.ptr,
                        self.plan.d.cd.ptr,
                        &algo,
                        &mut checked,
                    )
                };
                out.push(json!({"opaque":algo.data,"workspace":checked.workspace_size,"flags":flags(&algo)?,"config":config(&algo),"split_requested":split,"reduction_requested":reduction,"config_set_status":statuses,"check_status":status,"state":checked.state,"accepted":statuses==[0,0]&&status==0&&checked.state==0&&checked.workspace_size<=self.plan.workspace.len}));
            }
        }
        Ok(out)
    }
    /// Backend-check a descriptor, then return validation and sampled outputs even
    /// when the numerical check fails. The caller controls diagnostic interpretation.
    pub fn inspect(
        &self,
        opaque: [u64; 8],
        expected: &[(usize, f64)],
        warmup: usize,
        profile: bool,
    ) -> Result<Value> {
        let _device = DeviceGuard::select(self.config.device)?;
        if expected.is_empty()
            || expected
                .iter()
                .any(|(i, v)| *i >= self.config.shape.m * self.config.shape.n || !v.is_finite())
        {
            return Err("invalid diagnostic reference coordinates".into());
        }
        let algo = Algo { data: opaque };
        let mut checked = Heuristic::default();
        check(
            unsafe {
                cublasLtMatmulAlgoCheck(
                    self.plan.d.lt.ptr,
                    self.plan.d.op.ptr,
                    self.plan.d.ad.ptr,
                    self.plan.d.bd.ptr,
                    self.plan.d.cd.ptr,
                    self.plan.d.cd.ptr,
                    &algo,
                    &mut checked,
                )
            },
            "diagnostic algorithm check",
        )?;
        check(checked.state, "diagnostic algorithm state")?;
        if checked.workspace_size > self.plan.workspace.len {
            return Err("workspace cap".into());
        }
        for _ in 0..warmup {
            self.plan.launch(&algo)?;
        }
        self.plan.poison()?;
        self.plan.sync()?;
        let capture = if profile {
            Some(ProfilerRange::start()?)
        } else {
            None
        };
        let launched = self.plan.launch(&algo).and_then(|_| self.plan.sync());
        drop(capture);
        launched?;
        let validation = self.plan.validation(expected)?;
        let mut bytes = vec![0u8; self.plan.output.len];
        check(
            unsafe {
                cudaMemcpy(
                    bytes.as_mut_ptr().cast(),
                    self.plan.output.ptr,
                    bytes.len(),
                    2,
                )
            },
            "diagnostic download",
        )?;
        let size = match self.config.mode.output {
            DataType::Fp64 => 8,
            DataType::Fp32 | DataType::Int32 => 4,
            _ => 2,
        };
        let outputs = expected
            .iter()
            .map(|(i, _)| {
                let b = &bytes[i * size..(i + 1) * size];
                match self.config.mode.output {
                    DataType::Fp64 => f64::from_ne_bytes(b.try_into().unwrap()),
                    DataType::Fp32 => f32::from_ne_bytes(b.try_into().unwrap()) as f64,
                    DataType::Int32 => i32::from_ne_bytes(b.try_into().unwrap()) as f64,
                    DataType::Bf16 => {
                        f32::from_bits((u16::from_ne_bytes(b.try_into().unwrap()) as u32) << 16)
                            as f64
                    }
                    _ => half(u16::from_ne_bytes(b.try_into().unwrap())) as f64,
                }
            })
            .collect::<Vec<_>>();
        Ok(json!({"validation":validation,"outputs":outputs}))
    }
}

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuModuleLoad(module: *mut Handle, path: *const std::ffi::c_char) -> i32;
    fn cuModuleUnload(module: Handle) -> i32;
    fn cuModuleGetFunction(
        function: *mut Handle,
        module: Handle,
        name: *const std::ffi::c_char,
    ) -> i32;
    fn cuLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        params: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
}
pub(crate) unsafe fn run_probe(
    device: i32,
    path: &std::path::Path,
    entry: &str,
    output_words: usize,
    values: &[u32],
    profile: bool,
) -> Result<Vec<u32>> {
    let _device = DeviceGuard::select(device)?;
    let bytes = output_words
        .checked_mul(4)
        .filter(|n| *n > 0 && *n <= isize::MAX as usize)
        .ok_or("invalid output size")?;
    let buffer = Buffer::new(bytes)?;
    let path =
        std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    let name = std::ffi::CString::new(entry).map_err(|e| e.to_string())?;
    let module = Object::new(
        |p| unsafe { cuModuleLoad(p, path.as_ptr()) },
        cuModuleUnload,
        "module load",
    )?;
    let mut function = null_mut();
    check(
        unsafe { cuModuleGetFunction(&mut function, module.ptr, name.as_ptr()) },
        "probe entry",
    )?;
    let stream = unsafe {
        Object::new(
            |s| cudaStreamCreateWithFlags(s, 1),
            cudaStreamDestroy,
            "probe stream",
        )?
    };
    check(
        unsafe { cudaMemsetAsync(buffer.ptr, 255, buffer.len, stream.ptr) },
        "probe poison",
    )?;
    check(
        unsafe { cudaStreamSynchronize(stream.ptr) },
        "probe initialize",
    )?;
    let mut output_ptr = buffer.ptr;
    let mut values = values.to_vec();
    let mut params = vec![(&mut output_ptr as *mut Handle).cast()];
    params.extend(values.iter_mut().map(|v| (v as *mut u32).cast()));
    let capture = if profile {
        Some(ProfilerRange::start()?)
    } else {
        None
    };
    let status = unsafe {
        cuLaunchKernel(
            function,
            1,
            1,
            1,
            32,
            1,
            1,
            0,
            stream.ptr,
            params.as_mut_ptr(),
            null_mut(),
        )
    };
    let sync = unsafe { cudaStreamSynchronize(stream.ptr) };
    drop(capture);
    check(status, "probe launch")?;
    check(sync, "probe synchronize")?;
    let mut out = vec![0u32; output_words];
    check(
        unsafe { cudaMemcpy(out.as_mut_ptr().cast(), buffer.ptr, buffer.len, 2) },
        "probe download",
    )?;
    Ok(out)
}
