//! Short, untrusted CSV continuations while there are too few rows to
//! extrapolate. Never substitute text for tokens accepted by the verifier.

const SEPARATORS: [char; 4] = [',', ';', '|', '\t'];

fn identifier(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-')
}

// Preserve case and punctuation. Only the marker is case-insensitive.
fn header(prompt: &str) -> Option<(&str, char)> {
    let mut found = None;
    let mut offset = 0;
    let mut searched_until = 0;
    for part in prompt.split_inclusive(|c: char| !identifier(c)) {
        let word = part.trim_end_matches(|c: char| !identifier(c));
        let end = offset + word.len();
        offset += part.len();
        if !matches!(word.chars().next(), Some('H' | 'h' | 'З' | 'з'))
            || !matches!(word.to_lowercase().as_str(), "header" | "заголовок")
            || !prompt[end..]
                .starts_with(|c: char| c.is_whitespace() || matches!(c, ':' | '=' | '–' | '—'))
        {
            continue;
        }
        // A suffix with no separators cannot contain a later header
        // on the same line. Avoid repeated scans of overlapping suffixes.
        if end < searched_until {
            continue;
        }
        let tail = prompt[end..].trim_start_matches(|c: char| {
            c.is_whitespace() || matches!(c, ':' | '=' | '-' | '–' | '—')
        });
        let raw = tail.split(['\r', '\n', '.', '!', '?']).next()?;
        searched_until = prompt.len() - tail.len() + raw.len();
        if raw.len() > 8192 {
            return None;
        }
        let mut line = raw.trim();
        // A pair enclosing the entire list is prose punctuation. Quotes
        // on individual CSV identifiers belong to the requested output.
        for (open, close) in [('`', '`'), ('«', '»'), ('“', '”'), ('"', '"'), ('\'', '\'')] {
            if let Some(inner) = line.strip_prefix(open).and_then(|s| s.strip_suffix(close))
                && !inner.contains(close)
            {
                line = inner.trim();
                break;
            }
        }
        let Some(sep) = line.chars().find(|c| SEPARATORS.contains(c)) else {
            continue;
        };
        let count = line.split(sep).count();
        if !(2..=256).contains(&count) || found.is_some() {
            return None;
        }
        for field in line.split(sep) {
            let field = field.trim();
            let name = field
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(field);
            if name.is_empty() || !name.chars().all(identifier) {
                return None;
            }
        }
        found = Some((line, sep));
    }
    found
}

fn key(word: &str, id: &str) -> bool {
    word == id
        || matches!(word, "id" | "ids" | "number" | "numbers" | "index" | "ид")
        || word.starts_with("номер")
}

fn start<'a>(clauses: &[Vec<&'a str>], id: &str) -> Option<(&'a str, u64)> {
    let mut range = None;
    for words in clauses {
        let mut linked = false;
        for (i, &word) in words.iter().enumerate() {
            linked |= key(word, id) || matches!(word, "range" | "диапазон" | "нумерация");
            if i > 0 && !linked {
                continue;
            }
            let (first, last) = match &words[i..] {
                ["from", a, "to" | "through", b, ..]
                | ["от", a, "до", b, ..]
                | ["с", a, "по", b, ..] => (*a, *b),
                _ if linked => {
                    let Some(pair) = word.split_once(['–', '—', '-']) else {
                        continue;
                    };
                    if !pair.0.starts_with(|c: char| c.is_ascii_digit()) {
                        continue;
                    }
                    pair
                }
                _ => continue,
            };
            if !first.bytes().all(|c| c.is_ascii_digit())
                || !last.bytes().all(|c| c.is_ascii_digit())
                || first.len() > 20
                || last.len() > 20
                || first.parse::<u64>().ok()? > last.parse::<u64>().ok()?
                || range.is_some()
            {
                return None;
            }
            range = Some((first, last.parse().ok()?));
        }
    }
    range
}

fn width(word: &str) -> Option<usize> {
    let n = match word {
        "two" | "двух" => 2,
        "three" | "трех" | "трёх" => 3,
        "four" | "четырёх" | "четырех" => 4,
        "five" | "пяти" => 5,
        "six" | "шести" => 6,
        "seven" | "семи" => 7,
        "eight" | "восьми" => 8,
        "nine" | "девяти" => 9,
        "ten" | "десяти" => 10,
        _ => word.parse().ok()?,
    };
    (1..=20).contains(&n).then_some(n)
}

// Recognize independent, explicit expressions in column order. An offset
// may be on either side of the addition. Literal prefixes keep their case.
fn expression(original: &[&str], words: &[&str], id: &str, first: &str) -> Option<String> {
    let value = first.parse::<u64>().ok()?;
    let plus = |w: &str| matches!(w, "+" | "plus" | "плюс");
    if let Some(i) = words
        .iter()
        .position(|w| *w == "prefix" || w.starts_with("префикс"))
    {
        let literal = original
            .get(i + 1)?
            .trim_matches(['"', '\'', '`', '«', '»']);
        let tail = words.get(i + 2..)?;
        if literal.is_empty()
            || !literal.chars().all(identifier)
            || !tail.iter().any(|w| key(w, id))
            || !tail.iter().any(|w| plus(w) || matches!(*w, "и" | "and"))
        {
            return None;
        }
        let mut padding = None;
        for pair in tail.windows(2) {
            if pair[1].starts_with("digit") || pair[1].starts_with("цифр") {
                if padding.is_some() {
                    return None;
                }
                padding = Some(width(pair[0])?);
            }
        }
        if padding.is_none()
            && tail
                .iter()
                .any(|w| w.contains("pad") || w.starts_with("нул"))
        {
            return None;
        }
        let n = padding.unwrap_or(first.len());
        return Some(format!("{literal}{value:0n$}"));
    }
    let mut signs = words.iter().enumerate().filter(|(_, w)| plus(w));
    let (i, _) = signs.next()?;
    if signs.next().is_some() {
        return None;
    }
    let a = *words.get(i.checked_sub(1)?)?;
    let b = *words.get(i + 1)?;
    let offset = if key(b, id) {
        a
    } else if key(a, id) {
        b
    } else {
        return None;
    };
    Some(value.checked_add(offset.parse::<u64>().ok()?)?.to_string())
}

fn initial_rows(
    prompt: &str,
    fields: &[&str],
    sep: char,
    newline: &str,
    wide: bool,
) -> Option<String> {
    let names: Vec<_> = fields
        .iter()
        .map(|s| s.trim_matches('"').to_lowercase())
        .collect();
    let id = &names[0];
    if !matches!(id.rsplit(['_', '-']).next()?, "id" | "ид") {
        return None;
    }
    let normalized = prompt
        .replace('+', " + ")
        .replace('=', " = ")
        .replace("..", "–");
    let lower = normalized.to_lowercase();
    fn clauses(text: &str) -> Vec<Vec<&str>> {
        text.split(['.', '\n', ';', '!', '?'])
            .map(|s| {
                s.split_whitespace()
                    .map(|w| w.trim_matches([',', ':', '(', ')', '`']))
                    .collect()
            })
            .collect()
    }
    let words = clauses(&lower);
    let (first, last) = start(&words, id)?;
    let originals = clauses(&normalized);
    let mut formulas = Vec::new();
    let mut row = format!("{first}{sep}");
    let mut next = 1;
    let mut values = Vec::new();
    for (original, clause) in originals.iter().zip(&words) {
        let Some(value) = expression(original, clause, id, first) else {
            continue;
        };
        // If column names are provided, require them to agree with the
        // description order. Never guess missing columns by shifting.
        if next >= names.len()
            || names
                .iter()
                .enumerate()
                .skip(1)
                .any(|(j, name)| j != next && clause.contains(&name.as_str()))
        {
            return Some(row);
        }
        formulas.push((original, clause));
        values.push(value);
        next += 1;
    }
    if next == names.len() {
        row.push_str(&values.join(&sep.to_string()));
        row.push_str(newline);
        if wide {
            // Fill the first packet across a row boundary. Re-evaluate
            // explicit formulas so numeric prefixes and non-round offsets
            // need no inference from a single example. Check every token.
            let mut index = first.parse::<u64>().ok()?;
            let width = first.len();
            let separator = sep.to_string();
            for _ in 0..7 {
                if index >= last || row.len() >= 16384 {
                    break;
                }
                index += 1;
                let key = format!("{index:0width$}");
                let Some(rest) = formulas
                    .iter()
                    .map(|(original, clause)| expression(original, clause, id, &key))
                    .collect::<Option<Vec<_>>>()
                else {
                    break;
                };
                row.push_str(&key);
                row.push(sep);
                row.push_str(&rest.join(&separator));
                row.push_str(newline);
            }
        }
    }
    Some(row)
}

pub(crate) fn initial(prompt: &str, output: &str, max_bytes: usize, wide: bool) -> Option<String> {
    if max_bytes == 0
        || output.is_empty()
        || output.len() > 16384
        || output.matches('\n').nth(if wide { 2 } else { 1 }).is_some()
        || prompt.len() > 32768
    {
        return None;
    }
    let (raw, sep) = header(prompt)?;
    let fields: Vec<_> = raw.split(sep).map(str::trim).collect();
    let line = output.split('\n').next()?.trim_end_matches('\r');
    let mut guess = if raw.starts_with(line) {
        raw.to_owned()
    } else {
        fields.join(&sep.to_string())
    };
    if !guess.starts_with(line) {
        return None;
    }
    let newline = if output.contains('\r') { "\r\n" } else { "\n" };
    guess.push_str(newline);
    if let Some(row) = initial_rows(prompt, &fields, sep, newline, wide) {
        guess.push_str(&row);
    }
    let tail = guess.strip_prefix(output)?;
    let size = tail.floor_char_boundary(max_bytes.min(512).min(tail.len()));
    (size > 0).then(|| tail[..size].to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bootstrap(prompt: &str, output: &str, max_bytes: usize) -> Option<String> {
        initial(prompt, output, max_bytes, false)
    }

    #[test]
    fn formulas_cover_numeric_prefixes_crossing_a_decimal_boundary() {
        let p = "Header id,tag,x. ID from 9 to 10. Tag = prefix K2 + id. X = id + 31.";
        assert_eq!(
            initial(p, "id,tag,x\n9,K29,40\n10,", 256, true).as_deref(),
            Some("K210,41\n")
        );
        assert_eq!(
            initial(
                "Header id,x. ID from 9 to 10. X=id+31.",
                "id,x\n9,4",
                256,
                true
            )
            .as_deref(),
            Some("0\n10,41\n")
        );
        let p = "Header id,x. ID from 3 to 18446744073709551615. X=id+18446744073709551612.";
        assert_eq!(
            initial(p, "id,x\n", 50, true).as_deref(),
            Some("3,18446744073709551615\n")
        );
        assert!(header(&"Header ".repeat(4000)).is_none());
    }

    #[test]
    fn explicit_headers_preserve_spelling_and_spacing() {
        for sep in SEPARATORS {
            let prompt = format!("ЗАГОЛОВОК: «Дата{sep}Индекс{sep}α2».");
            let tail = format!("та{sep}Индекс{sep}α2\n");
            assert_eq!(
                bootstrap(&prompt, "Да", 512).as_deref(),
                Some(tail.as_str())
            );
        }
        let prompt = "HeAdEr — `a, b, c`.";
        assert_eq!(bootstrap(prompt, "a,", 50).as_deref(), Some(" b, c\n"));
        assert_eq!(bootstrap(prompt, "a,b", 50).as_deref(), Some(",c\n"));
        assert_eq!(bootstrap(prompt, "a,b,c\r", 50).as_deref(), Some("\n"));
        assert_eq!(
            bootstrap("Header:\n\"left\"|\"right\"", "\"le", 50).as_deref(),
            Some("ft\"|\"right\"\n")
        );
    }

    #[test]
    fn only_explicit_key_ranges_start_the_next_line() {
        let prompt = "IDs from 007 to 012. Header: Task_ID,Title.";
        assert_eq!(
            bootstrap(prompt, "Task", 128).as_deref(),
            Some("_ID,Title\n007,")
        );
        assert_eq!(
            bootstrap(prompt, "Task_ID,Title\r\n00", 128).as_deref(),
            Some("7,")
        );
        for range in [
            "ID 42..48",
            "ID 42–48",
            "ID с 42 по 48",
            "ID from 42 through 48",
        ] {
            let p = format!("Header ID|Info. {range}.");
            assert_eq!(bootstrap(&p, "ID|Info\n", 128).as_deref(), Some("42|"));
        }
        for prompt in [
            "Header id,v. 40 rows.",
            "Header id,v. Height from 42 to 48.",
            "Header id,v. IDs from 42 to 48. IDs from 55 to 60.",
            "Header id,v. ID from 99 to 42.",
            "Header id,v. ID from 18446744073709551616 to 18446744073709551618.",
        ] {
            assert_eq!(bootstrap(prompt, "id,v", 128).as_deref(), Some("\n"));
        }
        assert_eq!(
            bootstrap("Header valid,v. IDs from 42 to 48.", "valid,v\n", 128),
            None
        );
    }

    #[test]
    fn descriptions_cover_every_field_and_accept_partial_first_rows() {
        let prompt = "Header: obj_id;code;weight. obj_id from 21 through 24. \
                      code = prefix 'Ab-' + obj_id padded to four digits. weight = obj_id + 31.";
        let answer = "obj_id;code;weight\n21;Ab-0021;52\n";
        for i in 1..answer.len() {
            assert_eq!(
                bootstrap(prompt, &answer[..i], 512).as_deref(),
                Some(&answer[i..])
            );
        }
        assert_eq!(bootstrap(prompt, answer, 512), None);
        let p = "Заголовок id|код|ранг. Нумерация от 15 до 23. \
                 Код из префикса Ш- и номера до пяти цифр. Ранг равен 74 плюс номер.";
        assert_eq!(
            bootstrap(p, "id|код|ранг\n15|Ш", 128).as_deref(),
            Some("-00015|89\n")
        );
    }

    #[test]
    fn incomplete_conflicting_and_overflowing_fields_stop_after_id() {
        let prompt = "Header id,x,y. ID from 7 to 9.";
        for fields in [
            "x = id + 12.",
            "y = id + 12. x = id + 32.",
            "x = id + 18446744073709551615. y = id + 32.",
            "x = prefix Q + id padded to 2048 digits. y = id + 32.",
        ] {
            let p = format!("{prompt} {fields}");
            assert_eq!(bootstrap(&p, "id,x,y\n", 128).as_deref(), Some("7,"));
        }
    }

    #[test]
    fn refuse_missing_or_ambiguous_headers_and_mismatched_answers() {
        for prompt in [
            "a,b",
            "Subheader: a,b.",
            "Header: a.",
            "Header: a,,b.",
            "Header: a,b|c.",
            "Header a,b. Header a,c.",
        ] {
            assert_eq!(bootstrap(prompt, "a", 128), None);
        }
        for text in ["", "x", "a,z", "a,b\n7", "a,b\n7,Z\n", "```csv\na"] {
            assert_eq!(bootstrap("Header a,b.", text, 128), None);
        }
    }

    #[test]
    fn byte_budget_preserves_utf8_and_bounds_work() {
        for n in [0, 1] {
            assert_eq!(bootstrap("Header X,Юля", "X,", n), None);
        }
        assert_eq!(bootstrap("Header X,Юля", "X,", 3).as_deref(), Some("Ю"));
        let prompt = format!("Header X,{}", "Ж".repeat(600));
        assert_eq!(bootstrap(&prompt, "X", usize::MAX).unwrap().len(), 511);
        assert!(bootstrap(&"a".repeat(32769), "a", 16).is_none());
    }
}
