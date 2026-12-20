//! Explicit B390 profiles for the CLI. The worker pool reads one immutable
//! configuration, without modifying the process environment.
use super::{Cli, Command};
use anyhow::{Result, ensure};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Profile {
    /// Один чат. Ввод по 16 позиций и адаптивный черновик до 6 токенов.
    Chat,
    /// Правка кода или таблицы с проверкой замен основной моделью.
    Edit,
    /// Генерация таблиц с числовыми последовательностями.
    Rows,
}

static ACTIVE: OnceLock<Profile> = OnceLock::new();
#[cfg(feature = "vulkan")]
static HISTORY: OnceLock<bool> = OnceLock::new();

#[cfg(feature = "vulkan")]
pub(crate) fn retain_dialog_tail() -> bool {
    HISTORY.get() == Some(&true)
        && setting("ISKRA_DIALOG_TAIL").as_deref() == Some("1")
        && setting("ISKRA_DRAFT_PREFIX")
            .and_then(|s| s.parse::<usize>().ok())
            .is_some_and(|n| n > 0)
}

impl Profile {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Edit => "edit",
            Self::Rows => "rows",
        }
    }
    fn default_for(self, key: &str) -> Option<&'static str> {
        match (self, key) {
            (_, "ISKRA_BATCH_EMBED") => Some("1"),
            (_, "ISKRA_COMPILE_THREADS") => Some("4"),
            (Self::Chat, "ISKRA_SHORT_KERNELS") => {
                Some("q5,q6,q8x4,hc,mix6,wide8,trigate,fourgate")
            }
            (Self::Chat, "ISKRA_DRAFT_PREFIX") => Some("127"),
            (Self::Chat, "ISKRA_DRAFT_VOCAB") => Some("32768"),
            (Self::Chat, "ISKRA_DRAFT_EXTEND") => Some("1"),
            (Self::Chat, "ISKRA_DRAFT_COPY_THREADS") => Some("4"),
            (Self::Chat, "ISKRA_MTP_REACH") => Some("75"),
            (Self::Chat, "ISKRA_MTP_STAGED" | "ISKRA_LAST_HEAD") => Some("1"),
            (Self::Rows, "ISKRA_SEED_ROW" | "ISKRA_ROW_BOOTSTRAP") => Some("1"),
            (Self::Rows, "ISKRA_SHORT_KERNELS") => Some("subdown16,pairtile"),
            _ => None,
        }
    }
    fn apply(self, cli: &mut Cli) -> Result<()> {
        ensure!(
            matches!(cli.command, Command::Bench { .. } | Command::Chat { .. }),
            "--b390 предназначен для chat и bench"
        );
        cli.graph = true;
        cli.elastic = true;
        cli.wide_input = true;
        cli.graph_input = true;
        cli.mtp = if self == Self::Chat { 6 } else { 7 };
        cli.predict_edit = self == Self::Edit;
        cli.predict_rows = self == Self::Rows;
        Ok(())
    }
}

pub(super) fn init(args: &mut Cli) -> Result<()> {
    if let Some(profile) = args.b390 {
        ensure!(cfg!(feature = "vulkan"), "--b390 требует сборки Vulkan");
        profile.apply(args)?;
        ensure!(ACTIVE.set(profile).is_ok());
    }
    #[cfg(feature = "vulkan")]
    ensure!(HISTORY.set(args.continuing_chat() && args.mtp > 0).is_ok());
    Ok(())
}

// Direct environment overrides keep the tuning experiments reproducible.
pub(crate) fn setting(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .or_else(|| ACTIVE.get()?.default_for(key).map(str::to_owned))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[test]
    fn profiles_apply_to_chat_and_bench_without_changing_user_limits() -> Result<()> {
        for (name, depth, edit, rows) in [
            ("chat", 6, false, false),
            ("edit", 7, true, false),
            ("rows", 7, false, true),
        ] {
            for cmd in ["chat", "bench"] {
                let mut args = Cli::try_parse_from([
                    "iskra", cmd, "--b390", name, "-n", "407", "--ctx", "65536",
                ])?;
                let profile = args.b390.unwrap();
                profile.apply(&mut args)?;
                assert!(args.graph && args.graph_input && args.elastic && args.wide_input);
                assert_eq!(args.graph_rows(), 16);
                assert_eq!(profile.default_for("ISKRA_COMPILE_THREADS"), Some("4"));
                for key in ["ISKRA_MTP_STAGED", "ISKRA_LAST_HEAD"] {
                    assert_eq!(profile.default_for(key), (name == "chat").then_some("1"));
                }
                assert_eq!(
                    profile.default_for("ISKRA_SHORT_KERNELS").is_some(),
                    name != "edit"
                );
                assert_eq!(
                    profile.default_for("ISKRA_ROW_BOOTSTRAP"),
                    (name == "rows").then_some("1")
                );
                assert_eq!(
                    (args.mtp, args.predict_edit, args.predict_rows),
                    (depth, edit, rows)
                );
                assert_eq!((args.max_tokens, args.ctx), (407, 65536));
                assert_eq!(
                    profile.default_for("ISKRA_MTP_REACH").is_some(),
                    name == "chat"
                );
            }
        }
        assert!(Cli::try_parse_from(["iskra", "bench", "--b390", "chat", "--mtp", "0"]).is_err());
        assert!(
            Cli::try_parse_from([
                "iskra",
                "bench",
                "--b390",
                "chat",
                "--predict-rows",
                "--wide-input",
                "--graph"
            ])
            .is_err()
        );
        Ok(())
    }
}
