//! Iskra, local Qwen4-35B-A3B inference for the Zenbook Duo UX8407AA.
#[cfg(feature = "vulkan")]
mod device;
#[cfg(feature = "vulkan")]
mod edit;
mod engine;
#[cfg(feature = "vulkan")]
mod gpu;
mod kv;
mod model;
#[cfg(feature = "vulkan")]
mod pattern;
mod power;
mod profile;
mod resident;
mod tuning;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use engine::Qwen4Exec;
use model::Model;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    version,
    about = "Искра · локальный инференс Qwen4 на Intel Core Ultra X7 / Arc B390"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
    /// Профиль Arc B390 для чата, правки или генерации строк таблицы
    #[arg(long,global=true,value_enum,conflicts_with_all=["mtp","predict_edit","predict_rows"])]
    b390: Option<tuning::Profile>,
    /// Первая часть UD-IQ4_XS
    #[arg(long, global = true, env = "ISKRA_MODEL")]
    model: Option<PathBuf>,
    /// Максимум токенов с учётом ответа
    #[arg(long, global = true, default_value_t = 262144)]
    ctx: usize,
    /// Общий документ UTF-8, помещаемый перед первым вопросом
    #[arg(long, global = true)]
    document: Option<PathBuf>,
    /// Независимые вопросы по одному документу, без повторной загрузки модели
    #[arg(long, global = true, requires = "document")]
    resident: bool,
    /// Сохранить состояние документа или первого запроса и использовать при следующем запуске
    #[arg(long, global = true)]
    prefix_cache: Option<PathBuf>,
    /// Число потоков CPU
    #[arg(long, global = true, default_value_t = 12)]
    threads: usize,
    /// Сколько токенов входа обрабатывать за один проход по слоям
    #[arg(long, global = true, default_value_t = 64)]
    chunk: usize,
    /// Число генерируемых токенов
    #[arg(short = 'n', long, global = true, default_value_t = 128)]
    max_tokens: usize,
    /// Режим рассуждений Qwen4
    #[arg(long,global=true,default_value="off",value_parser=["off","low","high","xhigh"])]
    effort: String,
    /// Передать плотные проекции и часть слоёв MoE на Arc
    #[arg(long, global = true)]
    gpu: bool,
    /// Записанный граф Vulkan для генерации в первых 2048 позициях
    #[arg(long, global = true)]
    graph: bool,
    /// Использовать память будущего KV для графа до 2048 позиций, затем освободить лишние веса
    #[arg(long, global = true, requires = "graph")]
    elastic: bool,
    /// Обрабатывать короткий ввод тем же графом, что и генерацию
    #[arg(long, global = true, requires = "graph")]
    graph_input: bool,
    /// Подать вход в граф блоками до 16 токенов независимо от глубины MTP
    #[arg(long, global = true, requires = "graph")]
    wide_input: bool,
    /// Предлагать буквальные замены идентификаторов для проверки моделью
    #[arg(long, global = true, requires = "wide_input")]
    predict_edit: bool,
    /// Продолжать числовые последовательности в строках текущего ответа
    #[arg(
        long,
        global = true,
        requires = "wide_input",
        conflicts_with = "predict_edit"
    )]
    predict_rows: bool,
    /// Ширина подгруппы Vulkan
    #[arg(long, global = true, default_value_t = 16)]
    subgroup: u32,
    /// Лимит весов на GPU в МиБ, 0 — по ОЗУ, окну и бюджету драйвера
    #[arg(long, global = true, default_value_t = 0)]
    gpu_mib: u64,
    /// Отключить пакетный XMX и оставить матрично-векторные ядра
    #[arg(long, global = true)]
    no_xmx: bool,
    /// Экспериментальная глубина MTP 0–7 с графом или 0–5 без, 0 отключает черновики
    #[arg(long, global = true, default_value_t = 0)]
    mtp: usize,
}

#[derive(Subcommand)]
enum Command {
    /// Прочитать заголовки обеих частей модели
    Info,
    /// Проверить ядра на B390 и сравнить SIMD16 с SIMD32
    Gpu,
    /// Заполнить KV синтетической историей и проверить последний шаг всех слоёв
    CheckContext,
    /// Показать токены Qwen4
    Tokens {
        text: String,
        #[arg(long)]
        raw: bool,
    },
    /// Диалог в терминале. /reset очищает историю, /exit завершает
    Chat {
        #[arg(short, long)]
        prompt: Option<String>,
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Один воспроизводимый запрос с жадной генерацией и замерами JSON
    Bench {
        #[arg(
            short,
            long,
            conflicts_with = "resident",
            default_value = "Сколько будет 7 + 8? Ответь только числом."
        )]
        prompt: String,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        raw: bool,
        #[arg(long, default_value_t = 1)]
        repeat: usize,
        /// Сравнить обычную генерацию и все глубины до --mtp за одну загрузку
        #[arg(long)]
        sweep_mtp: bool,
        /// Набор независимых запросов, по одному на строку UTF-8
        #[arg(long, conflicts_with_all=["file","prompt","prefix_cache"])]
        prompts: Option<PathBuf>,
        /// Строки --prompts являются последовательными репликами одного чата
        #[arg(long, requires = "prompts", conflicts_with = "raw")]
        dialog: bool,
        /// Записать в JSON токены входа и ответа. По ним восстанавливается текст.
        #[arg(long)]
        token_ids: bool,
    },
}

fn model_path(path: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = path {
        return Ok(p);
    }
    Ok(
        PathBuf::from(std::env::var_os("USERPROFILE").context("Задайте --model")?)
            .join("AI/Qwen4-B390/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"),
    )
}

#[cfg(any(feature = "vulkan", test))]
impl Cli {
    // Both the VRAM estimate and the decoder must use the same row limit.
    fn graph_rows(&self) -> usize {
        if !self.graph {
            0
        } else if self.wide_input {
            16
        } else {
            1 + self.mtp.max(if self.graph_input { 3 } else { 0 })
        }
    }

    fn independent(&self) -> bool {
        self.resident
            || matches!(
                self.command,
                Command::Chat {
                    prompt: Some(_),
                    ..
                } | Command::Chat { file: Some(_), .. }
                    | Command::Bench { dialog: false, .. }
            )
    }

    fn continuing_chat(&self) -> bool {
        !self.resident
            && self.effort == "off"
            && matches!(
                self.command,
                Command::Chat {
                    prompt: None,
                    file: None
                } | Command::Bench { dialog: true, .. }
            )
    }
}

fn main() -> Result<()> {
    let mut args = Cli::parse();
    if args.resident {
        resident::validate(&args)?;
    }
    tuning::init(&mut args)?;
    // In a live chat only the proposer may use a shortlist. All committed
    // decisions still come from the original full target vocabulary.
    let draft_chat = std::env::var("ISKRA_DRAFT_SCREEN").as_deref() == Ok("trial")
        && matches!(args.command, Command::Chat { .. })
        && args.b390 == Some(tuning::Profile::Chat)
        && args.prefix_cache.is_none()
        && args.document.is_none();
    if std::env::var_os("ISKRA_SCREEN").is_some()
        || (std::env::var_os("ISKRA_DRAFT_SCREEN").is_some() && !draft_chat)
    {
        ensure!(
            args.b390 == Some(tuning::Profile::Chat)
                && args.prefix_cache.is_none()
                && args.document.is_none()
                && matches!(
                    args.command,
                    Command::Bench {
                        token_ids: true,
                        raw: false,
                        sweep_mtp: false,
                        ..
                    }
                ),
            "Эксперимент отбора словаря доступен только в bench --b390 chat --token-ids без кеша."
        );
    }
    args.graph_input |= args.wide_input;
    ensure!(
        !(args.predict_edit || args.predict_rows) || (args.mtp == 7 && args.effort == "off"),
        "--predict-edit и --predict-rows требуют --mtp 7 и --effort off"
    );
    ensure!(
        !matches!(args.command, Command::Bench { dialog: true, .. }) || args.effort == "off",
        "--dialog поддерживает --effort off"
    );
    if args.graph {
        args.elastic |= std::env::var_os("ISKRA_ELASTIC_GRAPH").is_some_and(|v| v == "1");
        args.gpu = true;
        ensure!(
            args.subgroup == 16 && args.mtp <= 7,
            "--graph требует --subgroup 16 и --mtp от 0 до 7"
        );
    }
    if matches!(args.command, Command::Gpu) {
        #[cfg(not(feature = "vulkan"))]
        anyhow::bail!("Эта сборка поддерживает только CPU");
        #[cfg(feature = "vulkan")]
        return gpu::run();
    }
    ensure!(
        (1..=64).contains(&args.threads)
            && (1..=1048576).contains(&args.ctx)
            && (1..=args.ctx).contains(&args.max_tokens)
            && (1..=128).contains(&args.chunk)
            && args.mtp <= if args.graph { 7 } else { 5 },
        "Проверь --threads, --ctx, --chunk и --max-tokens"
    );
    if power::refresh() {
        eprintln!("Iskra · Windows HighQoS · питание от сети");
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(args.threads)
        .stack_size(8 * 1024 * 1024)
        .build()?
        .install(|| execute(args))
}

fn execute(mut args: Cli) -> Result<()> {
    let t0 = Instant::now();
    let model = Model::open(&model_path(args.model.clone())?)?;
    match &args.command {
        Command::Info => {
            model.info();
            let kv_bytes = (args.ctx as u64) * 10 * 2 * 2 * 256 / 32 * 34;
            println!(
                "KV Q8_0 для окна {} без индексатора и MTP: {:.2} ГиБ",
                args.ctx,
                kv_bytes as f64 / 1073741824.
            );
            return Ok(());
        }
        Command::Tokens { text, raw } => {
            let ids = if *raw {
                model.encode(text)?
            } else if args.effort == "off" {
                model.chat(text)?
            } else {
                model.chat_with_effort(text, &args.effort)?
            };
            println!("{}", serde_json::json!(ids));
            return Ok(());
        }
        _ => {}
    }
    let document = args
        .document
        .as_ref()
        .map(std::fs::read_to_string)
        .transpose()
        .context("Чтение документа UTF-8")?;
    ensure!(
        document.is_none() || !matches!(args.command, Command::Bench { raw: true, .. }),
        "--document требует шаблон чата"
    );
    let mut session = Qwen4Exec::new(model.gguf(), args.ctx)?;
    #[cfg(feature = "vulkan")]
    if args.gpu
        && args.graph
        && args.elastic
        && args.graph_input
        && document.is_some()
        && args.b390 == Some(tuning::Profile::Chat)
        && let Some(path) = args.prefix_cache.as_deref()
    {
        session.begin_restore228(path)?;
    }
    #[cfg(not(feature = "vulkan"))]
    ensure!(!args.gpu, "Эта сборка поддерживает только CPU");
    #[cfg(feature = "vulkan")]
    if args.gpu {
        ensure!(
            matches!(args.subgroup, 16 | 32) && args.gpu_mib <= 24576,
            "Проверь --subgroup и --gpu-mib"
        );
        let mut gpu = device::Offload::load(
            &model.gguf(),
            args.subgroup,
            args.gpu_mib,
            args.ctx,
            !args.no_xmx,
            args.graph_rows(),
            args.elastic,
        )?;
        if args.graph {
            gpu.prediction = if args.predict_rows {
                device::Prediction::Rows
            } else if args.predict_edit {
                device::Prediction::Edit
            } else {
                device::Prediction::Standard
            };
            if args.mtp > 0 && gpu.suffix_start() != 0 {
                ensure!(
                    !matches!(
                        &args.command,
                        Command::Bench {
                            sweep_mtp: true,
                            ..
                        }
                    ),
                    "Сравнение MTP требует 40 слоёв на Arc, доступны {}. Освободите ОЗУ или сократите --ctx.",
                    40 - gpu.suffix_start()
                );
                eprintln!(
                    "Для MTP в графе нужны все 40 слоёв на Arc. Продолжаю с обычной генерацией."
                );
                args.mtp = 0;
            }
            let width = if args.graph_input && gpu.suffix_start() == 0 {
                args.graph_rows() - 1
            } else {
                args.mtp
            };
            if args.mtp > 0
                && gpu.prediction == device::Prediction::Standard
                && document.is_none()
                && matches!(
                    args.command,
                    Command::Chat { .. }
                        | Command::Bench {
                            sweep_mtp: false,
                            ..
                        }
                )
                && std::env::var_os("ISKRA_PREPARE_DRAFT").is_some_and(|s| s == "1")
            {
                gpu.build_with_draft(&model.gguf(), &session, width)?;
            } else {
                gpu.graph = Some(engine::graph::Decoder::new(&session, &gpu, width)?);
            }
        }
        session.enable_gpu(gpu);
    }
    if matches!(args.command, Command::CheckContext) {
        let report = session.check_context()?;
        println!("{report}");
        return Ok(());
    }
    let open_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "Qwen4-35B-A3B · UD-IQ4_XS · {} потоков · окно {} · открытие {open_s:.3} с",
        args.threads, args.ctx
    );
    if args.resident {
        return resident::run(
            &model,
            &mut session,
            &args,
            document.as_deref().context("Нет документа")?,
            t0,
        );
    }
    match &args.command {
        Command::Bench {
            prompt,
            file,
            raw,
            repeat,
            sweep_mtp,
            prompts,
            dialog,
            #[cfg(feature = "vulkan")]
            token_ids,
            #[cfg(not(feature = "vulkan"))]
                token_ids: _,
        } => {
            ensure!((1..=100).contains(repeat), "--repeat от 1 до 100");
            let texts = if let Some(path) = prompts {
                let rows = std::fs::read_to_string(path)?
                    .lines()
                    .filter(|s| !s.trim().is_empty())
                    .map(str::to_string)
                    .collect::<Vec<_>>();
                ensure!(!rows.is_empty(), "Нет запросов для теста");
                rows
            } else {
                vec![read_prompt(file, prompt)?]
            };
            let max_depth = args.mtp;
            for depth in (if *sweep_mtp { 0 } else { max_depth })..=max_depth {
                args.mtp = depth;
                for i in 0..*repeat {
                    let mut pending = None;
                    for (index, text) in texts.iter().enumerate() {
                        let extending = *dialog && index > 0;
                        if !extending {
                            session.reset();
                        }
                        #[cfg(feature = "vulkan")]
                        session.compare_kernels(i, index, *token_ids);
                        let power_start = power::read();
                        let awake = power::awake_ticks();
                        let start = Instant::now();
                        let mut ids = if extending {
                            continuation(&model, &session, pending, text)?
                        } else if *raw {
                            model.encode(&text)?
                        } else {
                            model.chat_with_effort(&text, &args.effort)?
                        };
                        let boundary = if extending {
                            0
                        } else if let Some(doc) = &document {
                            model.add_document(&mut ids, doc, &args.effort)?
                        } else {
                            ids.len()
                        };
                        let (reply, mut metrics, tail) = generate(
                            &model,
                            &mut session,
                            &ids,
                            &args,
                            start,
                            false,
                            boundary,
                            text,
                            None,
                        )?;
                        pending = tail;
                        metrics["dialog"] = (*dialog).into();
                        ensure!(
                            !*sweep_mtp || metrics["gpu"]["prefix_retired"] != true,
                            "Сравнение MTP остановлено: граф освобождён для длинного контекста."
                        );
                        metrics["requested_depth"] = depth.into();
                        metrics["power_start"] = power_start;
                        let gap = power::gap_seconds(
                            awake,
                            power::awake_ticks(),
                            start.elapsed().as_secs_f64(),
                        );
                        metrics["sleep_estimate_s"] = gap.into();
                        if gap.is_some_and(|s| s >= 1.) {
                            eprintln!(
                                "Возможная пауза сна в замере. Время ответа включает всю задержку."
                            );
                        }
                        metrics["power_end"] = power::read();
                        metrics["answer"] = reply.into();
                        metrics["prompt_index"] = (index + 1).into();
                        metrics["run"] = (i + 1).into();
                        metrics["open_s"] = open_s.into();
                        println!("{metrics}");
                    }
                }
            }
        }
        Command::Chat { prompt, file } => {
            let once = prompt.is_some() || file.is_some();
            let mut history = Vec::new();
            let mut pending = None;
            if !once {
                eprintln!("/reset — начать заново, /exit — выход");
            }
            loop {
                let input = if once {
                    read_prompt(file, prompt.as_deref().unwrap_or(""))?
                } else {
                    print!("\nВы › ");
                    io::stdout().flush()?;
                    let mut line = String::new();
                    if io::stdin().read_line(&mut line)? == 0 {
                        break;
                    }
                    match line.trim() {
                        "/exit" | "/quit" => break,
                        "/reset" => {
                            history.clear();
                            pending = None;
                            session.reset();
                            continue;
                        }
                        "" => continue,
                        line => line.to_owned(),
                    }
                };
                let start = Instant::now();
                let extending = args.effort == "off" && !session.history().is_empty();
                let mut ids = if extending {
                    continuation(&model, &session, pending, &input)?
                } else {
                    model.chat_history(&history, &input, &args.effort)?
                };
                let boundary = match (&document, extending, history.is_empty()) {
                    (_, true, _) => 0,
                    (Some(doc), false, _) => model.add_document(&mut ids, doc, &args.effort)?,
                    (None, false, true) => ids.len(),
                    _ => 0,
                };
                if !once && ids.len() + args.max_tokens > args.ctx {
                    eprintln!(
                        "Ввод {} ток., окно {}, на ответ осталось {}. Сократите ввод или уменьшите -n (в PowerShell -Tokens).",
                        ids.len(),
                        args.ctx,
                        args.ctx.saturating_sub(ids.len())
                    );
                    continue;
                }
                if !once {
                    print!("Искра › ");
                    io::stdout().flush()?;
                }
                let (reply, m, tail) = generate(
                    &model,
                    &mut session,
                    &ids,
                    &args,
                    start,
                    true,
                    boundary,
                    &input,
                    None,
                )?;
                pending = tail;
                println!();
                eprintln!(
                    "{} ток. · {:.2} с · использовано из истории {} ток.",
                    m["generated"],
                    m["total_s"].as_f64().unwrap_or_default(),
                    m["reused"]
                );
                if once {
                    break;
                }
                history.push((
                    input,
                    reply.rsplit("</think>").next().unwrap_or("").to_owned(),
                ));
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn continuation(
    model: &Model,
    session: &Qwen4Exec,
    pending: Option<u32>,
    input: &str,
) -> Result<Vec<u32>> {
    // A length-limited answer hasn't consumed its final token yet.
    let mut ids = session.history().to_vec();
    ids.extend(pending);
    ids.extend(model.next_turn(input, "off")?);
    Ok(ids)
}

fn read_prompt(file: &Option<PathBuf>, prompt: &str) -> Result<String> {
    if let Some(file) = file {
        return Ok(std::fs::read_to_string(file)?);
    }
    Ok(prompt.to_owned())
}

#[cfg(feature = "vulkan")]
fn graph_prefix_end(graph_input: bool, caching: bool, len: usize, history: usize) -> Option<usize> {
    // Only the initial dense region can use this graph. Disk snapshots
    // still use their original arithmetic and cache key.
    (graph_input && !caching && len > 2048 && history < 2048).then_some(2048)
}

#[cfg(all(feature = "vulkan", test))]
#[test]
fn only_unprocessed_dense_prefix_can_bridge() {
    assert_eq!(graph_prefix_end(true, false, 2048, 0), None);
    assert_eq!(graph_prefix_end(true, false, 2049, 0), Some(2048));
    assert_eq!(graph_prefix_end(true, false, 262143, 512), Some(2048));
    assert_eq!(graph_prefix_end(true, false, 2052, 2048), None);
    assert_eq!(graph_prefix_end(true, true, 2052, 0), None);
    assert_eq!(graph_prefix_end(false, false, 2052, 0), None);
}

#[cfg(feature = "vulkan")]
fn document_tile(len: usize, boundary: usize) -> Option<usize> {
    let aligned = boundary / 16 * 16;
    (aligned >= 2064 && boundary < len).then_some(aligned)
}

// Preserve the exact document cut, including a final partial tile.
#[cfg(feature = "vulkan")]
fn dense_document230(len: usize, boundary: usize) -> bool {
    boundary < len && (16..2048).contains(&boundary)
}

#[cfg(all(test, feature = "vulkan"))]
#[test]
fn dense_cache_excludes_question_and_sparse_regions() {
    for n in 0..=2065 {
        let enabled = dense_document230(n + 1, n);
        assert_eq!(enabled, (16..2048).contains(&n));
        if enabled {
            assert!(document_tile(n + 1, n).is_none());
        }
        assert!(!dense_document230(n, n));
        assert!(!dense_document230(n.saturating_sub(1), n));
    }
}

#[cfg(all(test, feature = "vulkan"))]
#[test]
fn complete_tiles_never_save_part_of_the_question() {
    for end in [2048, 2049, 2063, 2064, 2065, 2079, 2080, 65536, 262000] {
        let got = document_tile(end + 1, end);
        assert_eq!(got.is_some(), end >= 2064);
        if let Some(c) = got {
            assert!(c <= end && c % 16 == 0 && end - c < 16);
        }
        assert_eq!(document_tile(end, end), None);
        assert_eq!(document_tile(end - 1, end), None);
    }
}

#[cfg(feature = "vulkan")]
fn document_mode(base: &str, args: &Cli) -> String {
    // Separate snapshots by the execution profile. Include the effective
    // tuning values even when they came from --b390 defaults.
    let mut mode = format!("g155-b390-chat-tile16-threads{}-{base}", args.threads);
    for k in [
        "ISKRA_SHORT_KERNELS",
        "ISKRA_WIDE_GATE",
        "ISKRA_WIDE_DOWN",
        "ISKRA_TUNED",
        "ISKRA_WEAVE_DOWN",
        "ISKRA_TILE_TEST",
        "ISKRA_TILE16",
        "ISKRA_BATCH_QSA",
        "ISKRA_PARALLEL_QSA",
        "ISKRA_KV_SIMD",
        "ISKRA_KV_STRIPE",
        "ISKRA_SPARSE_SKIP_HEAD",
        "ISKRA_BATCH_EMBED",
        "ISKRA_SHADER_DIR",
        "ISKRA_SHADER",
        "ISKRA_LAST_HEAD",
        "ISKRA_BF_ROUTER",
        "ISKRA_STREAM_LAYERS",
    ] {
        // The packaged launcher verifies every SPIR-V module before passing
        // the manifest digest. Keep the path in the standalone CLI identity.
        let value = if k == "ISKRA_SHADER_DIR" {
            kernel_identity(
                tuning::setting(k),
                std::env::var("ISKRA_VERIFIED_KERNELS").ok(),
            )
        } else {
            tuning::setting(k)
        };
        mode.push_str(&format!("|{k}={value:?}"));
    }
    mode
}

#[cfg(feature = "vulkan")]
fn kernel_identity(path: Option<String>, verified: Option<String>) -> Option<String> {
    match verified {
        Some(v) if path.is_some() && v.len() == 64 && v.bytes().all(|x| x.is_ascii_hexdigit()) => {
            Some(format!("modules-sha256-{}", v.to_ascii_uppercase()))
        }
        _ => path,
    }
}

fn require_restore(required: bool, restored: Option<usize>) -> Result<()> {
    ensure!(
        !required || restored.is_some_and(|n| n > 0),
        "Не удалось восстановить кэш. Проверьте документ, модель, настройки и объём свободной ОЗУ. Повторная обработка не запущена. Чтобы создать новый кэш, укажите другое имя файла."
    );
    Ok(())
}

#[test]
fn cache_must_not_silently_recompute() {
    for result in [None, Some(0), Some(2496)] {
        assert_eq!(require_restore(true, result).is_ok(), result == Some(2496));
        assert!(require_restore(false, result).is_ok());
    }
}

#[cfg(all(test, feature = "vulkan"))]
#[test]
fn verified_modules_keep_identity_after_moving() {
    let id = |dir: &str, digest: &str| kernel_identity(Some(dir.into()), Some(digest.into()));
    assert_eq!(id("a", "bad"), Some("a".into()));
    assert_eq!(id("a", &"q".repeat(64)), Some("a".into()));
    assert_eq!(id("a", &"f".repeat(64)), id("b", &"F".repeat(64)));
    assert_ne!(id("a", &"f".repeat(64)), id("a", &"e".repeat(64)));
}

fn feed(session: &mut Qwen4Exec, ids: &[u32], chunk: usize) -> Result<f64> {
    let start = session.history().len();
    if start == ids.len() {
        return Ok(0.);
    }
    let pre = Instant::now();
    let mut chunks = ids[start..].chunks(chunk).peekable();
    while let Some(batch) = chunks.next() {
        session.input_chunk(batch, chunks.peek().is_none())?;
        if ids.len() > 256 {
            eprint!("\rВвод {}/{} ", session.history().len(), ids.len());
        }
    }
    Ok(pre.elapsed().as_secs_f64())
}

fn generate(
    model: &Model,
    session: &mut Qwen4Exec,
    ids: &[u32],
    args: &Cli,
    start: Instant,
    stream: bool,
    boundary: usize,
    _input_text: &str,
    mark: Option<&mut Option<engine::resident::Bookmark>>,
) -> Result<(String, serde_json::Value, Option<u32>)> {
    ensure!(
        !ids.is_empty() && ids.len() + args.max_tokens <= args.ctx,
        "Вход {} и резерв {} не помещаются в окно {}. Текст не усечён.",
        ids.len(),
        args.max_tokens,
        args.ctx
    );
    let high_qos = power::refresh();
    // Gated DeltaNet has a recurrent state. An edit invalidates it even if
    // the stored prefix has many KV pages in common.
    // Only a strict extension can reuse this session.
    if !ids.starts_with(session.history()) || ids.len() == session.history().len() {
        session.reset();
    } else if !session.history().is_empty() {
        session.reset_turn_counters();
    }
    #[cfg(feature = "vulkan")]
    let prefix_end = graph_prefix_end(
        args.graph_input,
        args.prefix_cache.is_some() || args.resident,
        ids.len(),
        session.history().len(),
    )
    .filter(|_| std::env::var_os("ISKRA_GRAPH_PREFIX").is_some_and(|x| x == "1"));
    #[cfg(feature = "vulkan")]
    let capture = args.graph && args.mtp > 0 && ids.len() < 2048;
    let mut cache_s = 0.;
    let mut disk_reused = 0usize;
    let mut saved = 0usize;
    let mut pre_s = 0.;
    #[cfg(feature = "vulkan")]
    let doc_mode = args.document.is_some()
        && (args.prefix_cache.is_some() || args.resident)
        && args.b390 == Some(tuning::Profile::Chat)
        && args.graph_input
        && args.elastic
        && [
            "ISKRA_DOCUMENT_GRAPH",
            "ISKRA_GRAPH_PREFIX",
            "ISKRA_SPARSE_GRAPH",
            "ISKRA_SPARSE_PREFILL",
        ]
        .into_iter()
        .all(|k| std::env::var_os(k).is_some_and(|s| s == "1"));
    #[cfg(feature = "vulkan")]
    let graph_doc = document_tile(ids.len(), boundary).filter(|_| doc_mode);
    #[cfg(feature = "vulkan")]
    let defer_draft = prefix_end.is_none() && session.keep_pending228(graph_doc.is_some());
    #[cfg(feature = "vulkan")]
    if prefix_end.is_none() && !defer_draft {
        session.prepare_draft_memory(ids.len());
    }
    #[cfg(feature = "vulkan")]
    let mut doc_processed = 0usize;
    #[cfg(feature = "vulkan")]
    let mut doc_cache = false;
    #[cfg(feature = "vulkan")]
    let mut doc_prefix = None;
    if let Some(path) = &args.prefix_cache
        && boundary > 0
        && session.history().is_empty()
    {
        let required = std::env::var_os("ISKRA_REQUIRE_CACHE").is_some_and(|s| s == "1");
        let device = session.gpu_metrics();
        let mode = format!(
            "{}-chunk{}-gpu{}-simd{}-xmx{}-{}-{}-graph{}-q8{:?}",
            env!("CARGO_PKG_VERSION"),
            args.chunk,
            args.gpu,
            args.subgroup,
            !args.no_xmx,
            device
                .as_ref()
                .map_or(0, |d| d["weights_mib"].as_u64().unwrap_or(0)),
            device
                .as_ref()
                .map_or(0, |d| d["moe_layers"].as_u64().unwrap_or(0)),
            args.graph,
            std::env::var_os("OCAK_CPU_Q8")
        );
        #[cfg(not(feature = "vulkan"))]
        let graph_doc: Option<usize> = None;
        #[cfg(feature = "vulkan")]
        if let Some(rows) = graph_doc {
            doc_cache = true;
            let mode = document_mode(&mode, args);
            let t = Instant::now();
            let restored = session.restore_graph_prefix(path, &ids[..rows], &mode, ids.len())?;
            require_restore(required, restored)?;
            cache_s += t.elapsed().as_secs_f64();
            disk_reused = restored.unwrap_or(0);
            if disk_reused == 0 {
                let t = Instant::now();
                let dense = session.graph_input(&ids[..2048])?;
                if dense {
                    session.end_fast_decode_for(ids.len());
                    doc_prefix = Some((2048usize, t.elapsed().as_secs_f64()));
                    session.sparse_input(&ids[..rows])?;
                    session.end_fast_decode_for(ids.len());
                }
                pre_s += t.elapsed().as_secs_f64();
                doc_processed = session.history().len();
                if dense && restored == Some(0) && doc_processed == rows {
                    let t = Instant::now();
                    match session.save_graph_prefix(path, &mode, &ids[..rows]) {
                        Ok(true) => saved = rows,
                        Ok(false) => {}
                        Err(e) => eprintln!("Не удалось сохранить состояние документа. {e:#}"),
                    }
                    cache_s += t.elapsed().as_secs_f64();
                }
                if saved == 0 {
                    eprintln!("Кэш документа не записан. Продолжаю обработку без сохранения.");
                }
            }
            if stream {
                eprintln!("Кэш документа · прочитано {disk_reused}, сохранено {saved} ток.");
            }
        }
        if graph_doc.is_none() {
            let t = Instant::now();
            #[cfg(feature = "vulkan")]
            let dense = if doc_mode && dense_document230(ids.len(), boundary) {
                session.dense_cache_mode230(boundary, &document_mode(&mode, args))
            } else {
                None
            };
            #[cfg(not(feature = "vulkan"))]
            let dense: Option<String> = None;
            let restored = if let Some(key) = &dense {
                let n = session.restore_prefix(path, &ids[..boundary], key, true)?;
                ensure!(
                    n.is_none_or(|n| n == 0 || n == boundary),
                    "Неверная граница кэша документа"
                );
                n
            } else {
                None
            };
            // An ordinary g229 snapshot has its own cut and arithmetic.
            // Only a different identity may fall back. Never mask corruption.
            let restored = match restored {
                Some(n) => Some(n),
                None => session.restore_prefix(
                    path,
                    &ids[..boundary],
                    &mode,
                    args.graph && args.elastic,
                )?,
            };
            require_restore(required, restored)?;
            disk_reused = restored.unwrap_or(0);
            cache_s += t.elapsed().as_secs_f64();
            if restored.is_none() {
                eprintln!(
                    "Размещение или режим кэша изменились. Обработаю запрос заново, файл оставлю без изменений."
                );
            } else if disk_reused == 0 {
                #[cfg(feature = "vulkan")]
                if capture {
                    session.capture_draft_prefix(ids.len());
                }
                #[cfg(feature = "vulkan")]
                let fast = if dense.is_some()
                    && std::env::var_os("ISKRA_DENSE230").is_some_and(|s| s == "1")
                {
                    let start = Instant::now();
                    let used = session.graph_input(&ids[..boundary])?;
                    if used {
                        session.end_fast_decode();
                        session.validate_dense230(&ids[..boundary])?;
                        doc_prefix = Some((boundary, start.elapsed().as_secs_f64()));
                    }
                    pre_s += start.elapsed().as_secs_f64();
                    used
                } else {
                    false
                };
                #[cfg(not(feature = "vulkan"))]
                let fast = false;
                if !fast {
                    pre_s += feed(session, &ids[..boundary], args.chunk)?;
                }
                ensure!(
                    !session.gpu_metrics().is_some_and(|d| d["failed"] == true),
                    "Сбой GPU при обработке документа, кэш не записан"
                );
                let t = Instant::now();
                session.save_prefix(path, dense.as_deref().filter(|_| fast).unwrap_or(&mode))?;
                cache_s += t.elapsed().as_secs_f64();
                saved = boundary;
            }
            if stream {
                eprintln!("Кэш префикса · прочитано {disk_reused}, сохранено {saved} ток.");
            }
        }
    }
    #[cfg(not(feature = "vulkan"))]
    let doc_processed = 0;
    #[cfg(feature = "vulkan")]
    if defer_draft {
        // The worker has already allocated the cached rows. Recheck the
        // real remainder after admission to avoid charging those rows twice.
        ensure!(
            !session.has_pending228(),
            "Нет подходящего префикса документа"
        );
        session.prepare_draft_memory(ids.len());
    }
    let mut memory_processed = 0;
    if let Some(slot) = mark
        && slot.is_none()
    {
        if session.history().is_empty() {
            let t = Instant::now();
            resident::prepare(session, ids, args, boundary)?;
            memory_processed = session.history().len();
            pre_s += t.elapsed().as_secs_f64();
        }
        *slot = Some(engine::resident::Bookmark::capture(
            session,
            &ids[..boundary],
        )?);
    }
    let reused = session.history().len() - saved.max(doc_processed).max(memory_processed);
    let mut output = Vec::new();
    let mut printed = 0;
    let graph_start = Instant::now();
    #[cfg(feature = "vulkan")]
    let prefix_used = if let Some(end) = prefix_end {
        let start = session.history().len();
        let used = session.graph_input(&ids[..end])?;
        session.end_fast_decode_for(ids.len());
        session.prepare_draft_memory(ids.len());
        let elapsed = graph_start.elapsed().as_secs_f64();
        pre_s += elapsed;
        used.then_some((end - start, elapsed))
    } else {
        None
    };
    #[cfg(feature = "vulkan")]
    if capture && saved == 0 && memory_processed == 0 {
        // An imported snapshot has its own final residual. New snapshots
        // started capturing before the document and must keep that tail.
        session.capture_draft_prefix(ids.len());
    }
    #[cfg(feature = "vulkan")]
    let graph_prefill = args.graph_input && prefix_end.is_none() && session.graph_input(ids)?;
    // A longer follow-up can leave the resident graph before decode starts.
    // Export once, before the CPU path first reads any recurrent or KV state.
    #[cfg(feature = "vulkan")]
    if args.graph_input && !graph_prefill && prefix_end.is_none() {
        session.end_fast_decode();
    }
    #[cfg(not(feature = "vulkan"))]
    let graph_prefill = false;
    #[cfg(feature = "vulkan")]
    if args.graph_input
        && !graph_prefill
        && (args.prefix_cache.is_none() || doc_mode)
        && std::env::var_os("ISKRA_SPARSE_PREFILL").is_some_and(|v| v == "1")
    {
        let start = Instant::now();
        session.sparse_input(ids)?;
        pre_s += start.elapsed().as_secs_f64();
    }
    pre_s += if graph_prefill {
        graph_start.elapsed().as_secs_f64()
    } else {
        feed(session, ids, args.chunk)?
    };
    let mut first = None;
    let mut stop = "length";
    let mut speculative = engine::mtp::Speculator::new(session, args.mtp)?;
    #[cfg(feature = "vulkan")]
    if args.b390 == Some(tuning::Profile::Chat)
        && graph_prefill
        && (args.continuing_chat() || args.max_tokens <= 32)
    {
        speculative.begin_conversation();
    }
    #[cfg(feature = "vulkan")]
    let predict_rows = if std::env::var_os("ISKRA_TWO_ROWS").is_some_and(|s| s != "1") {
        pattern::extend
    } else if tuning::setting("ISKRA_SEED_ROW").as_deref() == Some("1") {
        pattern::seeded
    } else {
        pattern::early
    };
    #[cfg(feature = "vulkan")]
    let bootstrap_rows =
        args.predict_rows && graph_prefill && args.mtp == 7 && session.row_bootstrap();
    #[cfg(feature = "vulkan")]
    if args.predict_rows && graph_prefill && args.mtp == 7 {
        speculative.begin_table();
    }
    #[cfg(feature = "vulkan")]
    if args.predict_edit
        && graph_prefill
        && args.mtp == 7
        && let Some(ids) = edit::proposal(model, _input_text)?
    {
        speculative.attach_edit(session.history().len(), ids);
    }
    #[cfg(feature = "vulkan")]
    if args.graph {
        session.begin_fast_decode();
    }
    while output.len() < args.max_tokens {
        #[cfg(feature = "vulkan")]
        let id = session.next_id()?;
        #[cfg(not(feature = "vulkan"))]
        let id = engine::mtp::argmax(session.logits())?;
        if model.is_stop(id) {
            stop = "eos";
            break;
        }
        first.get_or_insert_with(Instant::now);
        output.push(id);
        if stream {
            let text = model.decode(&output[printed..])?;
            if !text.ends_with('\u{fffd}') {
                print!("{text}");
                io::stdout().flush()?;
                printed = output.len();
            }
        }
        if output.len() < args.max_tokens {
            #[cfg(feature = "vulkan")]
            if args.predict_rows && graph_prefill && args.mtp == 7 && session.history().len() < 2048
            {
                let text = model.decode(&output)?;
                let initial = if bootstrap_rows && text.matches('\n').take(3).count() < 3 {
                    pattern::bootstrap(_input_text, &text, 512)
                } else {
                    None
                };
                if let Some(tail) = initial.or_else(|| predict_rows(&text, 512)) {
                    speculative.suggest_rows(model.encode(&tail)?);
                }
            }
            let extra = speculative.advance(session, id, args.max_tokens - output.len())?;
            if !extra.is_empty() {
                output.extend(extra);
                if stream {
                    let text = model.decode(&output[printed..])?;
                    if !text.ends_with('\u{fffd}') {
                        print!("{text}");
                        io::stdout().flush()?;
                        printed = output.len();
                    }
                }
            }
        }
    }
    #[cfg(feature = "vulkan")]
    // A one-shot chat exits and an independent benchmark always resets.
    // Neither consumes the host copy of the final recurrent or KV state.
    // Still retire at the dense boundary so later repeats see the real mode.
    if args.graph
        && !(session.history().len() < 2048
            && (args.independent() || (graph_prefill && args.continuing_chat())))
    {
        session.end_fast_decode();
    }
    if stream && printed < output.len() {
        print!("{}", model.decode(&output[printed..])?);
    }
    let finish = Instant::now();
    let decode = first.map(|t| (finish - t).as_secs_f64()).unwrap_or(0.);
    // Only visible output tokens after the first count. Time includes any EOS step.
    let passes = output.len().saturating_sub(1);
    let mut metrics = serde_json::json!({
        "windows_high_qos":high_qos,
        "b390":args.b390.map(tuning::Profile::name),
        "version":env!("CARGO_PKG_VERSION"),"ctx":args.ctx,"input":ids.len(),"reused":reused,"generated":output.len(),"stop":stop,
        "ttft_s":first.map(|f|(f-start).as_secs_f64()),"total_s":(finish-start).as_secs_f64(),
        "cache_read_tokens":disk_reused,"cache_written_tokens":saved,"cache_io_s":cache_s,
        "prefill_tps":if pre_s>0. {Some((ids.len()-reused) as f64/pre_s)}else{None},"decode_tps":if passes>0 && decode>0. {Some(passes as f64/decode)} else {None},
        "graph_requested":args.graph,"graph_prefill":graph_prefill,"threads":args.threads,"chunk":args.chunk,"gpu_requested":args.gpu,"kv":"q8_0","effort":args.effort,
        "layer_s_hc1_mixer_hc2_ffn":&session.breakdown()[..4],
        "gpu":session.gpu_metrics(),"mtp":speculative.metrics(),
    });
    #[cfg(feature = "vulkan")]
    if args.predict_rows {
        metrics["row_bootstrap"] = bootstrap_rows.into();
    }
    #[cfg(feature = "vulkan")]
    if doc_cache {
        metrics["graph_document"] = true.into();
        if let Some(seconds) = session.take_bg_read228() {
            metrics["cache_background_s"] = seconds.into();
        }
        metrics["graph_document_processed"] = doc_processed.into();
    }
    #[cfg(feature = "vulkan")]
    if let Some((count, seconds)) = prefix_used.or(doc_prefix) {
        metrics["graph_prefix_tokens"] = count.into();
        metrics["graph_prefix_s"] = seconds.into();
    }
    // Check identical IDs even for different tokenizations of the same text.
    if matches!(
        args.command,
        Command::Bench {
            token_ids: true,
            ..
        }
    ) {
        metrics["input_ids"] = serde_json::json!(ids);
        metrics["token_ids"] = serde_json::json!(&output);
    }
    speculative.finish(session);
    if let Some(times) = profile::take() {
        metrics["profile"] = serde_json::json!(times);
    }
    let tail = if stop == "length" {
        output.last().copied()
    } else {
        None
    };
    Ok((model.decode(&output)?, metrics, tail))
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn wide_prompt_width_is_independent_of_draft_depth() {
        for (depth, width) in [("0", 4), ("2", 4), ("4", 5), ("7", 8)] {
            let common = ["iskra", "chat", "--graph", "--mtp", depth];
            let a = Cli::try_parse_from(common.into_iter().chain(["--graph-input"])).unwrap();
            assert_eq!(a.graph_rows(), width);
            let b = Cli::try_parse_from(common.into_iter().chain(["--wide-input"])).unwrap();
            assert_eq!(b.graph_rows(), 16);
            assert_eq!(b.mtp, a.mtp);
        }
        assert!(Cli::try_parse_from(["iskra", "chat", "--wide-input"]).is_err());
    }

    #[test]
    fn only_real_dialogs_extend_the_session() {
        assert!(Cli::parse_from(["iskra", "chat", "--file", "input.txt"]).independent());
        assert!(Cli::parse_from(["iskra", "chat", "-p", "hello"]).independent());
        assert!(Cli::parse_from(["iskra", "bench"]).independent());
        assert!(
            !Cli::parse_from(["iskra", "bench", "--dialog", "--prompts", "test"]).independent()
        );
        assert!(!Cli::parse_from(["iskra", "chat", "--effort", "high"]).independent());
        let bench = ["iskra", "bench", "--prompts", "test.txt"];
        let parse =
            |extra: &[&str]| Cli::try_parse_from(bench.into_iter().chain(extra.iter().copied()));
        assert!(!parse(&[]).unwrap().continuing_chat());
        assert!(parse(&["--dialog"]).unwrap().continuing_chat());
        assert!(parse(&["--dialog", "--raw"]).is_err());
        assert!(Cli::try_parse_from(["iskra", "bench", "--dialog"]).is_err());
        assert!(Cli::parse_from(["iskra", "chat"]).continuing_chat());
        assert!(!Cli::parse_from(["iskra", "chat", "-p", "text"]).continuing_chat());
        assert!(!Cli::parse_from(["iskra", "chat", "--effort", "low"]).continuing_chat());
    }
}
