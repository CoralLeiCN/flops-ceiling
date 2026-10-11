//! Statistics and Nsight CSV decoding, without study acceptance rules.
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub fn csv(line: &str) -> Vec<String> {
    let mut fields = vec![];
    let mut field = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if quoted && chars.peek() == Some(&'"') {
                    field.push('"');
                    chars.next();
                } else {
                    quoted = !quoted;
                }
            }
            ',' if !quoted => {
                fields.push(std::mem::take(&mut field));
            }
            _ => field.push(c),
        }
    }
    fields.push(field);
    fields
}

pub fn summary(x: &[f64]) -> Value {
    if x.is_empty() || x.iter().any(|v| !v.is_finite()) {
        return json!({"n":x.len(),"unavailable":"empty or nonfinite sample"});
    }
    let s = crate::Statistics::of(x);
    json!({"n":x.len(),"mean":s.mean,"sample_sd":s.sample_stddev,"min":s.min,"max":s.max})
}
pub fn ncu_details(text: &str) -> BTreeMap<String, Value> {
    let mut kernels: BTreeMap<String, Value> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f = csv(line);
        if f.len() < 15 {
            continue;
        }
        let r = kernels
            .entry(f[0].clone())
            .or_insert_with(|| json!({"kernel":f[4],"block":f[7],"grid":f[8],"metrics":{}}));
        r["metrics"][&f[12]] =
            json!({"unit":f[13],"value":f[14],"number":f[14].replace(',',"").parse::<f64>().ok()});
    }
    kernels
}
pub fn metric_si(m: &Value, name: &str) -> Result<f64, String> {
    let v = &m[name];
    let scale = match v["unit"].as_str().ok_or("metric unit missing")? {
        "byte" | "s" | "%" | "inst" | "block" | "" => 1.0,
        "Kbyte" => 1e3,
        "Mbyte" => 1e6,
        "Gbyte" => 1e9,
        "ns" => 1e-9,
        "us" => 1e-6,
        "ms" => 1e-3,
        unit => return Err(format!("unhandled metric unit {unit}")),
    };
    Ok(v["number"].as_f64().ok_or("numeric metric missing")? * scale)
}
