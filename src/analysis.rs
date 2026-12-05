//! Statistics and Nsight CSV decoding, without study acceptance rules.
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub mod cohort;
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

/// Summarize numeric CSV columns whose first whitespace-delimited token is a
/// number (for example nvidia-smi's unit-suffixed values). Skip the header;
/// count malformed rows separately and never treat unavailable/nonfinite values as zero.
pub fn csv_columns(text: &str, width: usize, columns: &[(usize, &str)]) -> Result<Value, String> {
    if width == 0 || columns.iter().any(|(i, _)| *i >= width) {
        return Err("invalid CSV column selection".into());
    }
    let rows: Vec<_> = text
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(csv)
        .collect();
    let valid: Vec<_> = rows.iter().filter(|r| r.len() == width).collect();
    let mut result = serde_json::Map::new();
    for (index, name) in columns {
        let values: Vec<_> = valid
            .iter()
            .filter_map(|r| r[*index].split_whitespace().next()?.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .collect();
        result.insert((*name).into(), json!({"available_samples":values.len(),"unavailable_samples":valid.len()-values.len(),
            "min":values.iter().copied().reduce(f64::min),"max":values.iter().copied().reduce(f64::max)}));
    }
    Ok(json!({"samples":valid.len(),"malformed_rows":rows.len()-valid.len(),"columns":result}))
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
