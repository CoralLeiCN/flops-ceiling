//! Native capability probes, distinct from complete GEMM shape measurements.
use super::*;
use std::{ffi::CString, process::Command};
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
#[derive(Clone, Serialize, Deserialize)]
struct Probe {
    a: String,
    b: String,
    kind: String,
    k: u32,
}
impl Probe {
    fn name(&self) -> String {
        format!("{}-{}-{}", self.kind, self.a, self.b)
    }
    fn float(&self) -> bool {
        self.a.starts_with('e')
    }
    fn scaled(&self) -> bool {
        self.kind == "mx" || self.kind == "mxf4"
    }
    fn instruction(&self) -> String {
        let types = if self.float() {
            format!("f32.{}.{}.f32", self.a, self.b)
        } else {
            format!("s32.{}.{}.s32", self.a, self.b)
        };
        let kind = match self.kind.as_str() {
            "float" => ".kind::f8f6f4",
            "mx" => ".kind::mxf8f6f4.block_scale.scale_vec::1X",
            "mxf4" => ".kind::mxf4nvf4.block_scale.scale_vec::2X",
            _ => "",
        };
        let suffix = if self.scaled() {
            ".ue8m0".into()
        } else if self.kind == "and" || self.kind == "xor" {
            format!(".{}.popc", self.kind)
        } else {
            String::new()
        };
        format!(
            "mma.sync.aligned.m16n8k{}.row.col{kind}.{types}{suffix}",
            self.k
        )
    }
}
fn modes() -> Vec<Probe> {
    let mut v = vec![];
    for kind in ["float", "mx"] {
        for a in ["e4m3", "e5m2", "e3m2", "e2m3", "e2m1"] {
            for b in ["e4m3", "e5m2", "e3m2", "e2m3", "e2m1"] {
                v.push(Probe {
                    a: a.into(),
                    b: b.into(),
                    kind: kind.into(),
                    k: 32,
                });
            }
        }
    }
    v.push(Probe {
        a: "e2m1".into(),
        b: "e2m1".into(),
        kind: "mxf4".into(),
        k: 64,
    });
    for (k, types) in [(32, ["s8", "u8"]), (64, ["s4", "u4"])] {
        for a in types {
            for b in types {
                v.push(Probe {
                    a: a.into(),
                    b: b.into(),
                    kind: "integer".into(),
                    k,
                });
            }
        }
    }
    for kind in ["and", "xor"] {
        v.push(Probe {
            a: "b1".into(),
            b: "b1".into(),
            kind: kind.into(),
            k: 256,
        });
    }
    v
}
fn ptx(p: &Probe) -> String {
    let mut text=".version 9.0\n.target sm_121a\n.address_size 64\n.visible .entry probe(.param .u64 output,.param .u32 aa,.param .u32 bb,.param .u32 scale_a,.param .u32 scale_b){\n.reg .b32 a,b,sa,sb;\n.reg .u32 tid;\n.reg .u64 out,offset,address;\nld.param.u64 out,[output];\nld.param.u32 a,[aa];\nld.param.u32 b,[bb];\nld.param.u32 sa,[scale_a];\nld.param.u32 sb,[scale_b];\n".to_owned();
    if p.float() {
        text.push_str(".reg .f32 d<4>;\n");
        for j in 0..4 {
            text.push_str(&format!("mov.f32 d{j},0f{:08x};\n", (j as f32).to_bits()));
        }
    } else {
        text.push_str(".reg .b32 d<4>;\n");
        for j in 0..4 {
            text.push_str(&format!("mov.b32 d{j},{j};\n"));
        }
    }
    let scale = if p.scaled() { ",sa,{0,0},sb,{0,0}" } else { "" };
    text.push_str(&format!(
        "{} {{d0,d1,d2,d3}},{{a,a,a,a}},{{b,b}},{{d0,d1,d2,d3}}{scale};\n",
        p.instruction()
    ));
    text.push_str(
        "mov.u32 tid,%tid.x;\nmul.wide.u32 offset,tid,16;\nadd.u64 address,out,offset;\n",
    );
    for j in 0..4 {
        text.push_str(&format!("st.global.b32 [address+{}],d{j};\n", j * 4));
    }
    text.push_str("ret;\n}\n");
    text
}
fn packed(t: &str, value: i32, nibble: bool) -> u32 {
    let c = match t {
        "e4m3" => match value {
            0 => 0,
            1 => 0x38,
            2 => 0x40,
            -1 => 0xb8,
            _ => unreachable!(),
        },
        "e5m2" => match value {
            0 => 0,
            1 => 0x3c,
            2 => 0x40,
            -1 => 0xbc,
            _ => unreachable!(),
        },
        "e3m2" => match value {
            0 => 0,
            1 => 0x0c,
            2 => 0x10,
            -1 => 0x2c,
            _ => unreachable!(),
        },
        "e2m3" => match value {
            0 => 0,
            1 => 0x08,
            2 => 0x10,
            -1 => 0x28,
            _ => unreachable!(),
        },
        "e2m1" => match value {
            0 => 0,
            1 => 2,
            2 => 4,
            -1 => 10,
            _ => unreachable!(),
        },
        "s8" | "u8" => (value as u32) & 255,
        "s4" | "u4" => (value as u32) & 15,
        _ => unreachable!(),
    };
    // PTX f8f6f4/mxf8f6f4 places E2M1 in bits 5:2 of each byte.
    // The separate packed mxf4/nvf4 form uses consecutive nibbles instead.
    let c = if t == "e2m1" && !nibble { c << 2 } else { c };
    c * if nibble || t.ends_with('4') {
        0x11111111
    } else {
        0x01010101
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn e2m1_mma_container_layout_regression() {
        // PTX ISA 9.0 mma: padded E2M1 occupies the central four bits.
        assert_eq!(super::packed("e2m1", 1, false), 0x08080808);
        assert_eq!(super::packed("e2m1", 2, false), 0x10101010);
        assert_eq!(super::packed("e2m1", -1, false), 0x28282828);
        assert_eq!(super::packed("e2m1", 0, false), 0);
        assert_eq!(super::packed("e2m1", 1, true), 0x22222222);
        assert_eq!(super::packed("e2m1", -1, true), 0xaaaaaaaa);
    }
}
fn controls(p: &Probe, case: u32) -> ([u32; 4], f64) {
    if p.a == "b1" {
        let (a, b) = match case {
            0 => (u32::MAX, 0),
            1 => (0xaaaaaaaa, 0xcccccccc),
            _ => (0xaaaaaaaa, 0),
        };
        let n = if p.kind == "and" {
            (a & b).count_ones()
        } else {
            (a ^ b).count_ones()
        };
        return ([a, b, 0, 0], (n * p.k / 32) as f64);
    }
    let a = match case {
        0 => 1,
        1 => {
            if p.a.starts_with('u') {
                3
            } else {
                -1
            }
        }
        _ => 0,
    };
    let b = if case == 0 { 2 } else { 1 };
    let scale = if p.scaled() && case == 1 { 2 } else { 1 };
    (
        [
            packed(&p.a, a, p.kind == "mxf4"),
            packed(&p.b, b, p.kind == "mxf4"),
            if scale == 2 { 0x80808080 } else { 0x7f7f7f7f },
            0x7f7f7f7f,
        ],
        (p.k as i32 * a * b * scale) as f64,
    )
}
pub fn compile(out: &Path) -> Result<()> {
    if out.exists() {
        return Err("native compile directory exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut records = vec![];
    for probe in modes() {
        let dir = out.join(probe.name());
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        fs::write(dir.join("probe.ptx"), ptx(&probe)).map_err(|e| e.to_string())?;
        let args = vec![
            "-arch=sm_121a".into(),
            "-v".into(),
            dir.join("probe.ptx").to_string_lossy().into_owned(),
            "-o".into(),
            dir.join("probe.cubin").to_string_lossy().into_owned(),
        ];
        let result = Command::new("/usr/local/cuda/bin/ptxas")
            .args(&args)
            .output()
            .map_err(|e| e.to_string())?;
        fs::write(dir.join("ptxas.stdout"), &result.stdout).map_err(|e| e.to_string())?;
        fs::write(dir.join("ptxas.stderr"), &result.stderr).map_err(|e| e.to_string())?;
        let r = json!({"probe":probe,"command":{"program":"/usr/local/cuda/bin/ptxas","args":args},"exit_code":result.status.code(),"compiled":result.status.success(),"directory":dir,"finished_ms":now()});
        run::write(&dir.join("compile.json"), &r)?;
        records.push(r);
    }
    run::write(&out.join("compilation.json"), &json!(records))?;
    println!(
        "Native instruction forms compiled: {}/{}",
        records.iter().filter(|r| r["compiled"] == true).count(),
        records.len()
    );
    Ok(())
}
pub fn execute(compiled: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("native execution directory exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("device.json"), &device()?)?;
    let records = run::read(&compiled.join("compilation.json"))?;
    let buffer = Buffer::new(32 * 4 * 4)?;
    let mut results = vec![];
    for r in records
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["compiled"] == true)
    {
        let p: Probe = serde_json::from_value(r["probe"].clone()).map_err(|e| e.to_string())?;
        let path = Path::new(r["directory"].as_str().unwrap()).join("probe.cubin");
        let name = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let module = Object::new(
            |m| unsafe { cuModuleLoad(m, name.as_ptr()) },
            cuModuleUnload,
            "module load",
        )?;
        let mut function = null_mut();
        let entry = CString::new("probe").unwrap();
        check(
            unsafe { cuModuleGetFunction(&mut function, module.ptr, entry.as_ptr()) },
            "probe function",
        )?;
        let mut probes = vec![];
        for case in 0..3 {
            let (mut values, increment) = controls(&p, case);
            for repeat in 0..3 {
                check(
                    unsafe { cudaMemsetAsync(buffer.ptr, 255, buffer.len, null_mut()) },
                    "probe poison",
                )?;
                check(unsafe { cudaStreamSynchronize(null_mut()) }, "probe sync")?;
                let mut ptr = buffer.ptr;
                let mut params = vec![(&mut ptr as *mut Handle).cast()];
                for value in &mut values {
                    params.push((value as *mut u32).cast());
                }
                if case == 0 && repeat == 0 {
                    check(unsafe { cudaProfilerStart() }, "probe profiler start")?;
                }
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
                        null_mut(),
                        params.as_mut_ptr(),
                        null_mut(),
                    )
                };
                let sync = unsafe { cudaStreamSynchronize(null_mut()) };
                if case == 0 && repeat == 0 {
                    check(unsafe { cudaProfilerStop() }, "probe profiler stop")?;
                }
                check(status, "native launch")?;
                check(sync, "native synchronize")?;
                let mut output = vec![0_u32; 128];
                check(
                    unsafe { cudaMemcpy(output.as_mut_ptr().cast(), buffer.ptr, buffer.len, 2) },
                    "native output",
                )?;
                let expected = (0..128)
                    .map(|i| {
                        if p.float() {
                            ((increment + (i % 4) as f64) as f32).to_bits()
                        } else {
                            (increment as i32 + (i % 4) as i32) as u32
                        }
                    })
                    .collect::<Vec<_>>();
                let passed = output == expected;
                probes.push(json!({"case":case,"repeat":repeat,"operands":values,"expected_bits":expected,"actual_bits":output,"passed":passed}));
                if !passed {
                    run::write(
                        &out.join(format!("{}.json", p.name())),
                        &json!({"probe":p,"checks":probes,"success":false}),
                    )?;
                    return Err(format!("native numerical mismatch {}", p.name()));
                }
            }
        }
        run::write(
            &out.join(format!("{}.json", p.name())),
            &json!({"probe":p,"checks":probes,"success":true}),
        )?;
        println!("native {}: 9 exact checks passed", p.name());
        results.push(json!({"probe":p,"success":true}));
    }
    run::write(
        &out.join("completed.json"),
        &json!({"results":results,"finished_ms":now()}),
    )
}

/// Audit the finite register controls and join each capture to its compiled form.
/// This reports instruction evidence without claiming complete GEMM coverage.
pub fn audit(root: &Path, out: &Path) -> Result<()> {
    let compilation = run::read(&root.join("compiled/compilation.json"))?;
    let completed = run::read(&root.join("execution/completed.json"))?;
    let accepted = compilation
        .as_array()
        .ok_or("compilation array")?
        .iter()
        .filter(|r| r["compiled"] == true)
        .collect::<Vec<_>>();
    let executed = completed["results"].as_array().ok_or("execution results")?;
    if accepted.len() != executed.len() {
        return Err("native execution coverage mismatch".into());
    }
    let csv =
        fs::read_to_string(root.join("profile-export/details.csv")).map_err(|e| e.to_string())?;
    let mut counters = std::collections::BTreeMap::new();
    for line in csv.lines().skip(1) {
        let f = run::csv(line);
        if f.len() >= 15 && f[12] == "sm__inst_executed_pipe_tensor.sum" {
            let id = f[0].parse::<usize>().map_err(|e| e.to_string())?;
            let count = f[14]
                .replace(',', "")
                .parse::<f64>()
                .map_err(|e| e.to_string())?;
            if counters.insert(id, count).is_some() || count <= 0. {
                return Err("duplicate or nonpositive native counter".into());
            }
        }
    }
    if counters.len() != accepted.len() {
        return Err("profile launch coverage mismatch".into());
    }
    let mut rows = vec![];
    for (id, (compiled, execution)) in accepted.iter().zip(executed).enumerate() {
        if compiled["probe"] != execution["probe"] || execution["success"] != true {
            return Err("native execution order/probe mismatch".into());
        }
        let p: Probe =
            serde_json::from_value(compiled["probe"].clone()).map_err(|e| e.to_string())?;
        let result = run::read(&root.join("execution").join(format!("{}.json", p.name())))?;
        let checks = result["checks"].as_array().ok_or("checks")?;
        if result["success"] != true || checks.len() != 9 {
            return Err("native control coverage mismatch".into());
        }
        for (i, check) in checks.iter().enumerate() {
            if check["case"] != i / 3
                || check["repeat"] != i % 3
                || check["passed"] != true
                || check["expected_bits"] != check["actual_bits"]
                || check["actual_bits"].as_array().map(Vec::len) != Some(128)
            {
                return Err("native exact control audit failed".into());
            }
        }
        let sass_path = root.join("compiled-sass").join(format!("{}.txt", p.name()));
        let sass = fs::read_to_string(&sass_path).map_err(|e| e.to_string())?;
        let opcodes = sass
            .split_whitespace()
            .filter(|s| {
                ["QMMA.", "OMMA.", "HMMA.", "IMMA.", "BMMA.", "DMMA."]
                    .iter()
                    .any(|prefix| s.starts_with(prefix))
            })
            .map(str::to_owned)
            .collect::<Vec<_>>();
        if opcodes.is_empty() {
            return Err("missing matrix opcode in compiled SASS".into());
        }
        let widened_to_int8 = (p.a.ends_with('4') || p.a == "b1")
            && !p.float()
            && opcodes
                .iter()
                .all(|o| o.starts_with("IMMA.") && o.contains('8'));
        rows.push(json!({"probe":p,"checks":9,"output_values_checked":1152,
            "capture_id":id,"tensor_instructions":counters.get(&id).ok_or("missing capture ID")?,
            "matrix_opcodes":opcodes,"compiler_lowered_to_int8":widened_to_int8,
            "compiled_sass":sass_path}));
    }
    run::write(
        out,
        &json!({"experiment":"GB10-GEMM-SHAPES-001","source":root,
        "forms":rows.len(),"checks":rows.len()*9,"rows":rows,
        "scope":"finite register controls and instruction attribution; not complete GEMM validation or shape coverage"}),
    )
}

pub fn rounding_compile(out: &Path) -> Result<()> {
    if out.exists() {
        return Err("rounding compile output exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let source = r#".version 9.0
.target sm_121a
.address_size 64
.visible .entry probe(.param .u64 output,.param .u32 aa,.param .u32 bb,.param .f32 cc){
.reg .b32 a,b,z,pa,pb;
.reg .u32 lane,part;
.reg .pred first;
.reg .u64 out,offset,address;
.reg .f32 c,d<4>;
ld.param.u64 out,[output];
ld.param.u32 a,[aa];
ld.param.u32 b,[bb];
ld.param.f32 c,[cc];
mov.u32 lane,%tid.x;
and.b32 part,lane,3;
setp.eq.u32 first,part,0;
selp.b32 pa,a,0,first;
selp.b32 pb,b,0,first;
mov.b32 z,0;
mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {d0,d1,d2,d3},{pa,pa,z,z},{pb,z},{c,c,c,c};
mul.wide.u32 offset,lane,16;
add.u64 address,out,offset;
st.global.f32 [address],d0;
st.global.f32 [address+4],d1;
st.global.f32 [address+8],d2;
st.global.f32 [address+12],d3;
ret;
}
"#;
    fs::write(out.join("probe.ptx"), source).map_err(|e| e.to_string())?;
    let args = vec![
        "-arch=sm_121a".into(),
        "-v".into(),
        out.join("probe.ptx").to_string_lossy().into_owned(),
        "-o".into(),
        out.join("probe.cubin").to_string_lossy().into_owned(),
    ];
    let result = Command::new("/usr/local/cuda/bin/ptxas")
        .args(&args)
        .output()
        .map_err(|e| e.to_string())?;
    fs::write(out.join("ptxas.stdout"), &result.stdout).map_err(|e| e.to_string())?;
    fs::write(out.join("ptxas.stderr"), &result.stderr).map_err(|e| e.to_string())?;
    run::write(
        &out.join("compile.json"),
        &json!({"command":{"program":"/usr/local/cuda/bin/ptxas","args":args},"exit_code":result.status.code(),"finished_ms":now()}),
    )?;
    if !result.status.success() {
        return Err("rounding probe compilation failed".into());
    }
    Ok(())
}
pub fn rounding_execute(compiled: &Path, out: &Path) -> Result<()> {
    if out.exists() {
        return Err("rounding output exists".into());
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    run::write(&out.join("device.json"), &device()?)?;
    let buffer = Buffer::new(512)?;
    let path = CString::new(compiled.join("probe.cubin").to_string_lossy().as_bytes()).unwrap();
    let module = Object::new(
        |m| unsafe { cuModuleLoad(m, path.as_ptr()) },
        cuModuleUnload,
        "rounding module",
    )?;
    let mut function = null_mut();
    let name = CString::new("probe").unwrap();
    check(
        unsafe { cuModuleGetFunction(&mut function, module.ptr, name.as_ptr()) },
        "rounding function",
    )?;
    let mut cases = vec![(0_f32, 1_f32, 2_f32), (0., -1., 2.)];
    for c in [1.5, -1.5] {
        for numerator in [-3., -1., 1., 3.] {
            cases.push((c, numerator * 2_f32.powi(-13), 2_f32.powi(-12)));
        }
    }
    let mut results = vec![];
    for (i, (mut c, a, b)) in cases.into_iter().enumerate() {
        let mut pa = inputs::to_half(a) as u32;
        let mut pb = inputs::to_half(b) as u32;
        if inputs::half(pa as u16) != a || inputs::half(pb as u16) != b {
            return Err("probe input not exact half".into());
        }
        let exact = c as f64 + a as f64 * b as f64;
        let rn = exact as f32;
        let rz = if (rn as f64).abs() > exact.abs() {
            f32::from_bits(rn.to_bits() - 1)
        } else {
            rn
        };
        let mut repeats = vec![];
        for repeat in 0..3 {
            check(
                unsafe { cudaMemsetAsync(buffer.ptr, 255, buffer.len, null_mut()) },
                "rounding poison",
            )?;
            check(
                unsafe { cudaStreamSynchronize(null_mut()) },
                "rounding sync",
            )?;
            let mut ptr = buffer.ptr;
            let mut params: Vec<Handle> = vec![
                (&mut ptr as *mut Handle).cast(),
                (&mut pa as *mut u32).cast(),
                (&mut pb as *mut u32).cast(),
                (&mut c as *mut f32).cast(),
            ];
            if i == 5 && repeat == 0 {
                check(unsafe { cudaProfilerStart() }, "rounding profiler start")?;
            }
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
                    null_mut(),
                    params.as_mut_ptr(),
                    null_mut(),
                )
            };
            let sync = unsafe { cudaStreamSynchronize(null_mut()) };
            if i == 5 && repeat == 0 {
                check(unsafe { cudaProfilerStop() }, "rounding profiler stop")?;
            }
            check(status, "rounding launch")?;
            check(sync, "rounding synchronize")?;
            let mut output = vec![0_f32; 128];
            check(
                unsafe { cudaMemcpy(output.as_mut_ptr().cast(), buffer.ptr, buffer.len, 2) },
                "rounding download",
            )?;
            if i < 2 && output.iter().any(|v| *v as f64 != exact) {
                run::write(
                    &out.join("mapping-failure.json"),
                    &json!({"case":i,"expected":exact,"outputs":output}),
                )?;
                return Err("rounding fragment placement control failed".into());
            }
            repeats.push(json!({"round_to_nearest_matches":output.iter().all(|v|v.to_bits()==rn.to_bits()),"round_toward_zero_matches":output.iter().all(|v|v.to_bits()==rz.to_bits()),"output_bits":output.iter().map(|v|v.to_bits()).collect::<Vec<_>>()}));
        }
        results.push(
            json!({"case":i,"c":c,"a":a,"b":b,"exact":exact,"rne":rn,"rz":rz,"repeats":repeats}),
        );
        run::write(&out.join("results.json"), &json!(results))?;
    }
    run::write(
        &out.join("completed.json"),
        &json!({"cases":10,"launches":30,"finished_ms":now()}),
    )
}
