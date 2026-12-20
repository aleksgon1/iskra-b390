//! One process, one immutable document, independent questions over stdin.
//! No listener, background service or cross-request answer history.
use super::*;
use crate::engine::resident::Bookmark;

pub(super) fn validate(args: &Cli) -> Result<()> {
    ensure!(
        args.document.is_some()
            && args.effort == "off"
            && matches!(
                &args.command,
                Command::Chat {
                    prompt: None,
                    file: None
                } | Command::Bench {
                    raw: false,
                    prompts: None,
                    file: None,
                    dialog: false,
                    sweep_mtp: false,
                    repeat: 1,
                    ..
                }
            ),
        "Для --resident используйте chat или bench с документом и вопросами на stdin"
    );
    Ok(())
}

pub(super) fn prepare(m: &mut Qwen4Exec, ids: &[u32], args: &Cli, boundary: usize) -> Result<()> {
    let mut rows = boundary;
    #[cfg(feature = "vulkan")]
    if args.graph_input {
        rows = document_tile(ids.len(), boundary).unwrap_or(boundary);
        if args.graph && args.mtp > 0 && ids.len() < 2048 {
            m.capture_draft_prefix(ids.len());
        }
        if m.graph_input(&ids[..rows.min(2048)])? {
            m.end_fast_decode_for(ids.len());
            if rows > 2048 {
                m.sparse_input(&ids[..rows])?;
                m.end_fast_decode_for(ids.len());
            }
        }
    }
    if m.history().len() < rows {
        feed(m, &ids[..rows], args.chunk)?;
    }
    ensure!(
        m.history() == &ids[..rows],
        "Не удалось подготовить документ"
    );
    Ok(())
}

// Tokenize the document once, including the same delimiter as add_document.
// Each question keeps its own template suffix and generation marker.
struct Document {
    prefix: Vec<u32>,
    begin: usize,
}
impl Document {
    fn encode(model: &Model, doc: &str) -> Result<Self> {
        let mut prefix = model.chat_with_effort("", "off")?;
        let old = prefix.len();
        let boundary = model.add_document(&mut prefix, doc, "off")?;
        let begin = boundary
            .checked_sub(prefix.len() - old)
            .context("Граница шаблона")?;
        prefix.truncate(boundary);
        Ok(Self { prefix, begin })
    }
    fn insert(&self, mut ids: Vec<u32>) -> Result<Vec<u32>> {
        ensure!(
            ids.starts_with(&self.prefix[..self.begin]),
            "Некорректный шаблон вопроса"
        );
        ids.splice(..self.begin, self.prefix.iter().copied());
        Ok(ids)
    }
}

pub(super) fn run(
    model: &Model,
    session: &mut Qwen4Exec,
    args: &Cli,
    doc: &str,
    t0: Instant,
) -> Result<()> {
    let chat = matches!(args.command, Command::Chat { .. });
    let document = Document::encode(model, doc)?;
    let boundary = document.prefix.len();
    ensure!(
        boundary + args.max_tokens < args.ctx,
        "Для вопроса в окне не осталось места"
    );
    let mut checkpoint: Option<Bookmark> = None;
    let mut index = 0;
    let open = t0.elapsed().as_secs_f64();
    eprintln!("Независимые вопросы · один документ · /exit для выхода");
    let mut line = String::new();
    loop {
        if chat {
            print!("\nВопрос › ");
            io::stdout().flush()?;
        }
        line.clear();
        if io::stdin().read_line(&mut line)? == 0 {
            break;
        }
        let text = line.trim_end_matches(['\r', '\n']);
        if text.trim().is_empty() {
            continue;
        }
        if matches!(text.trim(), "/exit" | "/quit") {
            break;
        }
        let start = Instant::now();
        let power_start = power::read();
        let awake = power::awake_ticks();
        let ids = document.insert(model.chat_with_effort(text, "off")?)?;
        if ids.len() + args.max_tokens > args.ctx {
            let reason = format!(
                "Вход {} и резерв {} превышают окно {}",
                ids.len(),
                args.max_tokens,
                args.ctx
            );
            if chat {
                eprintln!("{reason}");
            } else {
                println!("{}", serde_json::json!({"error":reason}));
                io::stdout().flush()?;
            }
            continue;
        }
        let (reused, rewind_s) = if let Some(mark) = &checkpoint {
            let restore = Instant::now();
            mark.restore(session, &ids[..boundary])?;
            (mark.len(), restore.elapsed().as_secs_f64())
        } else {
            session.reset();
            (0, 0.)
        };
        if chat {
            print!("Искра › ");
            io::stdout().flush()?;
        }
        let (reply, mut m, _) = generate(
            model,
            session,
            &ids,
            args,
            start,
            chat,
            boundary,
            text,
            Some(&mut checkpoint),
        )?;
        let elapsed = start.elapsed().as_secs_f64();
        let first = index == 0;
        index += 1;
        if chat {
            println!();
            eprintln!(
                "{} ток. · {:.2} с · из памяти {reused} ток.",
                m["generated"],
                m["total_s"].as_f64().unwrap_or_default()
            );
        } else {
            m["answer"] = reply.into();
            m["dialog"] = false.into();
            m["resident"] = true.into();
            m["prompt_index"] = index.into();
            m["run"] = 1.into();
            m["requested_depth"] = args.mtp.into();
            m["resident_tokens"] = reused.into();
            m["rewind_s"] = rewind_s.into();
            m["open_s"] = if first { open.into() } else { 0.0.into() };
            m["power_start"] = power_start;
            m["power_end"] = power::read();
            m["sleep_estimate_s"] = power::gap_seconds(awake, power::awake_ticks(), elapsed).into();
            println!("{m}");
            io::stdout().flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn document_replaces_template_once_and_preserves_new_question() -> Result<()> {
        let d = Document {
            begin: 2,
            prefix: vec![5, 6, 7, 8, 9],
        };
        assert_eq!(d.insert(vec![5, 6, 11, 12])?, vec![5, 6, 7, 8, 9, 11, 12]);
        assert_eq!(d.insert(vec![5, 6, 13])?, vec![5, 6, 7, 8, 9, 13]);
        assert!(d.insert(vec![5, 1]).is_err());
        Ok(())
    }
    #[test]
    fn independent_questions_do_not_activate_chat_history() {
        assert!(
            Cli::try_parse_from([
                "iskra",
                "bench",
                "--resident",
                "--document",
                "x",
                "--prompt",
                "bad"
            ])
            .is_err()
        );
        for mode in ["bench", "chat"] {
            let c = Cli::parse_from(["iskra", mode, "--resident", "--document", "x"]);
            assert!(validate(&c).is_ok());
            #[cfg(feature = "vulkan")]
            assert!(c.independent() && !c.continuing_chat());
        }
        let c = Cli::parse_from([
            "iskra",
            "chat",
            "--resident",
            "--document",
            "x",
            "--prompt",
            "bad",
        ]);
        assert!(validate(&c).is_err());
    }
}
