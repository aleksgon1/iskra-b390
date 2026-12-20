//! Small, non-streaming benchmark against the already running local Qwen4.
//! Only send synthetic completions after an explicit --run. Print metrics only.
use serde_json::{Value, json};
use std::error::Error;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MODEL: &str = "Qwen4-35B-A3B";
const FILE: &str = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
const CASES: [(&str, &str); 2] = [
    (
        "ru",
        "Опиши простыми словами, почему небо голубое, приведи один пример и дай краткий вывод.",
    ),
    (
        "rust",
        "Напиши функцию на Rust, которая находит самую длинную строку в срезе строк. Добавь тест.",
    ),
];

fn request(path: &str, payload: Option<&Value>) -> Result<Value> {
    let addr = SocketAddr::from(([127, 0, 0, 1], 8354));
    let timeout = Duration::from_secs(3);
    let mut stream = TcpStream::connect_timeout(&addr, timeout)?;
    stream.set_write_timeout(Some(timeout))?;
    stream.set_read_timeout(Some(if payload.is_some() {
        Duration::from_secs(90)
    } else {
        timeout
    }))?;
    let method = if payload.is_some() { "POST" } else { "GET" };
    let body = payload.map(Value::to_string).unwrap_or_default();
    // HTTP/1.0 plus close-delimited messages avoids chunked transfer encoding.
    write!(
        stream,
        "{method} {path} HTTP/1.0\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut bytes = Vec::new();
    stream.take(2 * 1024 * 1024).read_to_end(&mut bytes)?;
    let split = bytes
        .windows(4)
        .position(|s| s == b"\r\n\r\n")
        .ok_or("invalid HTTP response")?;
    let status = std::str::from_utf8(&bytes[..split])?
        .split_whitespace()
        .nth(1);
    if status != Some("200") {
        return Err(format!("{path} returned HTTP {}. Stopping.", status.unwrap_or("?")).into());
    }
    Ok(serde_json::from_slice(&bytes[split + 4..])?)
}

fn check_idle(props: &Value, slots: &Value) -> Result<u64> {
    if props["model_alias"] != MODEL || !props["model_path"].as_str().unwrap_or("").ends_with(FILE)
    {
        return Err("unexpected model on port 8354".into());
    }
    if props["is_sleeping"] != false {
        return Err("model is sleeping or unavailable".into());
    }
    if slots.as_array().map(Vec::len) != Some(1) || slots[0]["is_processing"] != false {
        return Err("expected one idle slot".into());
    }
    Ok(slots[0]["n_ctx"].as_u64().ok_or("missing slot context")?)
}

fn probe() -> Result<u64> {
    let props = request("/props", None)?;
    if props["is_sleeping"] != false || props["model_alias"] != MODEL {
        return Err("model sleeping or unexpected server, no task submitted".into());
    }
    check_idle(&props, &request("/slots?fail_on_no_slot=1", None)?)
}

fn main() -> Result<()> {
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [flag] if flag == "--check" => {
            println!("{}", json!({"model": MODEL, "n_ctx":probe()?, "idle":true}));
            return Ok(());
        }
        [flag] if flag == "--run" => (),
        _ => return Err("usage: baseline --check | --run".into()),
    }
    let mut samples = Vec::new();
    for (case, prompt) in CASES {
        let ctx = probe()?;
        let body = json!({
            "model": MODEL,
            "messages":[{"role":"user", "content":prompt}],
            "temperature":0, "seed":42, "max_tokens":64, "stream":false,
            "cache_prompt":false, "chat_template_kwargs":{"enable_thinking":false}
        });
        let start = Instant::now();
        let reply = request("/v1/chat/completions", Some(&body))?;
        let wall_ms = start.elapsed().as_millis();
        let t = &reply["timings"];
        if !t["predicted_per_second"].is_number() || !t["prompt_per_second"].is_number() {
            return Err("server did not provide timing counters".into());
        }
        let mut sample = json!({"case":case, "n_ctx":ctx, "wall_ms":wall_ms});
        for key in [
            "cache_n",
            "prompt_n",
            "prompt_ms",
            "prompt_per_second",
            "predicted_n",
            "predicted_ms",
            "predicted_per_second",
            "draft_n",
            "draft_n_accepted",
        ] {
            if t[key].is_number() {
                sample[key] = t[key].clone();
            }
        }
        samples.push(sample);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "protocol":"iskra-short-v1", "model":MODEL, "gguf":FILE, "samples":samples
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requires_idle_local_model() {
        let mut props = json!({"model_alias":MODEL, "model_path":FILE, "is_sleeping":false});
        let slots = json!([{"n_ctx":16384, "is_processing":false}]);
        assert_eq!(check_idle(&props, &slots).unwrap(), 16384);
        assert!(check_idle(&props, &json!([{"n_ctx":16384,"is_processing":true}])).is_err());
        assert!(check_idle(&props, &json!([])).is_err());
        props["is_sleeping"] = json!(true);
        assert!(check_idle(&props, &slots).is_err());
        props["is_sleeping"] = json!(false);
        props["model_path"] = json!("other.gguf");
        assert!(check_idle(&props, &slots).is_err());
    }
}
