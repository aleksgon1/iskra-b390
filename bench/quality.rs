//! Black-box checks of the installed Iskra CLI. Stdout is JSON Lines.
use anyhow::{Context, Result, ensure};
use clap::Parser;
use serde_json::{Value, json};
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const SHORT: [(&str, &str, &str); 3] = [
    (
        "arithmetic",
        "На складе 6 коробок по 8 ламп. Выдали 13 ламп. Сколько осталось? Ответь только числом.",
        "35",
    ),
    (
        "rust",
        "Что выведет эта программа на Rust? Напиши только число.\nfn main() { let a = [4, 7, 9]; println!(\"{}\", a[1] * 2 + a[0]); }",
        "18",
    ),
    (
        "extract",
        "Журнал отправлений:\nЛипа | 4172\nСосна | 9053\nКедр | 7304\nКакой код у отправления Сосна? Ответь только четырьмя цифрами.",
        "9053",
    ),
];
const BEGIN: &str = "Найди три метки в журнале.\nМетка Север = 4831\n";
const MIDDLE: &str = "Метка Центр = 7264\n";
const END: &str = "Метка Юг = 1598\nВерни значения меток Север, Центр, Юг в этом порядке. Только три числа через один пробел, без пояснений.";
const LONG_KEY: &str = "4831 7264 1598";
const RESERVE: usize = 32;

#[derive(Parser)]
#[command(about = "Искра · проверка точных ответов, вывод JSONL")]
struct Options {
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u8).range(1..=64))]
    threads: u8,
    #[arg(long)]
    gpu: bool,
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=5))]
    mtp: u8,
    /// Вызвать однократный chat вместо bench.
    #[arg(long)]
    chat: bool,
    /// Дополнительно дописывать JSONL в этот файл.
    #[arg(long)]
    log: Option<PathBuf>,
    /// Только длинное извлечение. Размер окна включает резерв ответа.
    #[arg(long, value_parser = ["65536", "262144", "524288"], requires = "run_long")]
    long: Option<String>,
    /// Подтверждаю длительный прогон, который может занять много часов.
    #[arg(long, requires = "long")]
    run_long: bool,
}

fn token_count(exe: &Path, prompt: &str, raw: bool) -> Result<usize> {
    let mut cmd = Command::new(exe);
    cmd.arg("tokens").arg(prompt);
    if raw {
        cmd.arg("--raw");
    }
    let out = cmd.output()?;
    ensure!(
        out.status.success(),
        "tokens: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(serde_json::from_slice::<Vec<u32>>(&out.stdout)?.len())
}

// All record IDs have six digits. Qwen4 splits digits individually. The
// terminating newline keeps successive records independent under BPE.
fn filler(text: &mut String, extra: usize, row_tokens: usize, id: &mut usize) {
    use std::fmt::Write as _;
    for _ in 0..extra / row_tokens {
        writeln!(text, "Запись {:06} принята", *id).unwrap();
        *id += 1;
    }
    // Replace the two-token placeholder "0\n" and add the remainder.
    text.push_str(&"0".repeat(1 + extra % row_tokens));
    text.push('\n');
}

fn long_prompt(exe: &Path, ctx: usize) -> Result<String> {
    let skeleton = format!("{BEGIN}0\n{MIDDLE}0\n{END}");
    let base = token_count(exe, &skeleton, false)?;
    let row = token_count(exe, "Запись 000000 принята\n", true)?;
    ensure!(
        row >= 6 && base + RESERVE < ctx,
        "Неожиданный размер шаблона"
    );
    Ok(journal(ctx - RESERVE - base, row))
}

fn journal(extra: usize, row: usize) -> String {
    let mut text = BEGIN.to_string();
    let mut id = 0;
    filler(&mut text, extra / 2, row, &mut id);
    text.push_str(MIDDLE);
    filler(&mut text, extra - extra / 2, row, &mut id);
    text.push_str(END);
    text
}

struct PromptFile(PathBuf);
impl Drop for PromptFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run(exe: &Path, opts: &Options, ctx: usize, prompt: &str) -> Result<Value> {
    let mut cmd = Command::new(exe);
    cmd.arg(if opts.chat { "chat" } else { "bench" })
        .args([
            "--ctx",
            &ctx.to_string(),
            "--threads",
            &opts.threads.to_string(),
        ])
        .args([
            "--mtp",
            &opts.mtp.to_string(),
            "--max-tokens",
            &RESERVE.to_string(),
        ])
        .args(["--effort", "off"])
        .stdin(Stdio::null());
    if opts.gpu {
        cmd.arg("--gpu");
    }
    let _guard;
    if opts.long.is_some() {
        let path = std::env::temp_dir().join(format!("iskra-quality-{}.txt", std::process::id()));
        let mut file = File::create_new(&path)?;
        _guard = PromptFile(path);
        file.write_all(prompt.as_bytes())?;
        drop(file);
        cmd.arg("--file").arg(&_guard.0).stderr(Stdio::inherit());
    } else {
        cmd.arg("--prompt").arg(prompt);
    }
    let start = Instant::now();
    let output = cmd
        .output()
        .context("Не удалось запустить соседний long227.exe")?;
    let elapsed = start.elapsed().as_secs_f64();
    ensure!(
        output.status.success(),
        "iskra {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let mut data = if opts.chat {
        json!({"answer":String::from_utf8(output.stdout)?})
    } else {
        serde_json::from_slice::<Value>(&output.stdout).context("Ожидался один отчёт bench")?
    };
    ensure!(data["answer"].is_string(), "Отсутствует ответ модели");
    data["wall_s"] = elapsed.into();
    Ok(data)
}

fn main() -> Result<()> {
    let opts = Options::parse();
    let exe =
        std::env::current_exe()?.with_file_name(format!("long227{}", std::env::consts::EXE_SUFFIX));
    ensure!(exe.is_file(), "Положите quality рядом с long227.exe");
    let mut log = opts
        .log
        .as_ref()
        .map(|p| OpenOptions::new().create(true).append(true).open(p))
        .transpose()?;
    let ctx = opts.long.as_deref().unwrap_or("4096").parse::<usize>()?;
    let long;
    let cases: &[(&str, &str, &str)] = if opts.long.is_some() {
        eprintln!("Длинная проверка, окно {ctx}. Ввод может занять много часов.");
        long = long_prompt(&exe, ctx)?;
        &[("markers", long.as_str(), LONG_KEY)]
    } else {
        &SHORT
    };
    let mut passed = 0;
    for &(name, prompt, key) in cases {
        let mut record = json!({
            "suite":"iskra-ru-v1", "case":name, "expected":key,
            "started_unix":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
            "mode":if opts.chat {"chat"} else {"bench"},
            "config":{"threads":opts.threads,"gpu":opts.gpu,"mtp":opts.mtp,"ctx":ctx,"max_tokens":RESERVE},
        });
        let result = run(&exe, &opts, ctx, prompt);
        let ok = match &result {
            Ok(data) => {
                let matching = data["answer"].as_str().is_some_and(|s| s.trim() == key);
                let measured = if opts.long.is_some() && !opts.chat {
                    let expected = (ctx - RESERVE) as u64;
                    let valid = data["input"].as_u64() == Some(expected);
                    record["expected_input"] = expected.into();
                    record["input_ok"] = valid.into();
                    valid
                } else {
                    true
                };
                record["answer_ok"] = matching.into();
                record["metrics"] = data.clone();
                matching && measured
            }
            Err(e) => {
                record["error"] = format!("{e:#}").into();
                false
            }
        };
        record["pass"] = ok.into();
        println!("{record}");
        if let Some(f) = &mut log {
            writeln!(f, "{record}")?;
            f.flush()?;
        }
        result?;
        passed += usize::from(ok);
    }
    eprintln!("Успешно {passed} из {}", cases.len());
    ensure!(
        passed == cases.len(),
        "Есть несовпадения. Подробности в JSONL"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn long_requires_explicit_consent() {
        assert!(Options::try_parse_from(["quality", "--long", "65536"]).is_err());
        assert!(Options::try_parse_from(["quality", "--run-long"]).is_err());
        assert!(Options::try_parse_from(["quality", "--long", "65000", "--run-long"]).is_err());
        for n in ["65536", "262144", "524288"] {
            assert!(Options::try_parse_from(["quality", "--long", n, "--run-long"]).is_ok());
        }
    }
    #[test]
    fn filler_accounts_for_remainder() {
        for extra in 0..40 {
            let mut s = String::new();
            let mut id = 0;
            filler(&mut s, extra, 11, &mut id);
            let digits = s.lines().last().unwrap().len();
            assert_eq!((s.lines().count() - 1) * 11 + digits + 1, extra + 2);
        }
    }
    #[test]
    fn markers_bracket_two_equal_sized_runs() {
        for ctx in [65536, 262144, 524288] {
            let text = journal(ctx - RESERVE - 107, 11);
            let body = text.strip_prefix(BEGIN).unwrap().strip_suffix(END).unwrap();
            let (a, b) = body.split_once(MIDDLE).unwrap();
            assert!(!b.contains(MIDDLE));
            let tokens = |s: &str| {
                let (digits, rows) = (s.lines().last().unwrap(), s.lines().count() - 1);
                rows * 11 + digits.len() + 1
            };
            assert!(tokens(a).abs_diff(tokens(b)) <= 1);
            assert_eq!(tokens(a) + tokens(b) - 4 + 107 + RESERVE, ctx);
        }
    }
}
