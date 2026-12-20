//! A disposable proposal for literal source edits. Only the user's prompt
//! is inspected. The verifier still computes every output token, including
//! the first token and EOS, and always has the last word.
use crate::model::Model;

fn ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}
fn name(s: &str) -> Option<&str> {
    let x =
        s.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '«' | '»' | ',' | ';' | '.' | ':'));
    (!x.is_empty() && x.len() <= 128 && x.chars().all(ident)).then_some(x)
}

fn rename(text: &str) -> Option<String> {
    // An instruction paragraph followed by a blank line and source text.
    // Keep source whitespace verbatim except for a trailing line terminator.
    let normalized = text.replace("\r\n", "\n");
    let (instruction, source) = normalized.split_once("\n\n")?;
    if instruction.len() > 4096 || source.is_empty() {
        return None;
    }
    let words: Vec<_> = instruction.split_whitespace().collect();
    let verb = words.iter().position(|s| {
        matches!(
            s.to_lowercase().as_str(),
            "rename" | "replace" | "переименуй" | "переименовать" | "замени" | "заменить"
        )
    })?;
    let mut old_new = None;
    for group in words[verb + 1..].windows(3) {
        if matches!(
            group[1].to_lowercase().as_str(),
            "to" | "with" | "в" | "на" | "->" | "→"
        ) {
            let (Some(old), Some(new)) = (name(group[0]), name(group[2])) else {
                continue;
            };
            if old != new && source.contains(old) {
                old_new = Some((old, new));
                break;
            }
        }
    }
    let (old, new) = old_new?;
    let mut out = String::with_capacity(source.len());
    let mut prev = 0;
    for (at, _) in source.match_indices(old) {
        let end = at + old.len();
        if source[..at].chars().next_back().is_some_and(ident)
            || source[end..].chars().next().is_some_and(ident)
        {
            continue;
        }
        out.push_str(&source[prev..at]);
        out.push_str(new);
        if out.len() > 64 * 1024 {
            return None;
        }
        prev = end;
    }
    if prev == 0 {
        return None;
    }
    out.push_str(&source[prev..]);
    if out.ends_with('\n') {
        out.pop();
    }
    Some(out)
}

pub fn proposal(model: &Model, text: &str) -> anyhow::Result<Option<Vec<u32>>> {
    if text.len() > 64 * 1024 {
        return Ok(None);
    }
    let Some(code) = rename(text) else {
        return Ok(None);
    };
    Ok(Some(model.encode(&code)?))
}

#[test]
fn rename_only_complete_identifiers() {
    let s = "Rename `size` to `len` in the file.\r\n\r\nfn size(size_hint: u32){\r\n    let _ = self.size;\r\n}\r\n";
    assert_eq!(
        rename(s).as_deref(),
        Some("fn len(size_hint: u32){\n    let _ = self.len;\n}")
    );
    assert_eq!(
        rename("Переименуй поле «дата» в «день».\n\nдата = дата_2 + моя_дата").as_deref(),
        Some("день = дата_2 + моя_дата")
    );
    assert!(rename("rename i to x\n\nlet size = 1;").is_none());
    assert!(rename("What does this code do?\n\nlet i = 2;").is_none());
    assert!(rename("Replace a with b").is_none());
}
