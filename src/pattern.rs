//! Propose continuations of numbered lines in the current answer.
//! All proposed tokens still require verification by the target model.
use std::fmt::Write;
mod bootstrap;
pub(crate) fn bootstrap(prompt: &str, text: &str, max_bytes: usize) -> Option<String> {
    bootstrap::initial(prompt, text, max_bytes, true)
}

#[test]
fn bootstrap_fills_across_first_row_without_exceeding_budget() {
    let prompt = "Header id,tag,ref. IDs from 9 to 18. Tag = prefix P + id padded to three digits. Ref = id + 31.";
    let text = "id,tag,ref\n9,P009,4";
    let tail = bootstrap(prompt, text, 80).unwrap();
    assert!(tail.starts_with("0\n10,P010,41\n11,P011,42\n"));
    let second = "id,tag,ref\n9,P009,40\n10,P010,4";
    assert_eq!(bootstrap(prompt, second, 2).as_deref(), Some("1\n"));
    assert_eq!(bootstrap(prompt, "id,tag,ref\n9,P009,44\n10,", 2), None);
    assert_eq!(
        bootstrap(prompt, "id,tag,ref\n9,P009,40\n10,P010,41\n", 2),
        None
    );
    assert!(tail.len() <= 80);
    assert_eq!(bootstrap(prompt, text, 2).as_deref(), Some("0\n"));
    assert_eq!(bootstrap(prompt, "id,tag,ref\n9,Q", 80), None);
    assert_eq!(
        bootstrap("Header id,tag. IDs from 4 to 7.", "id", 80).as_deref(),
        Some(",tag\n4,")
    );
}

const LINE_BYTES: usize = 8192;
const OUTPUT_BYTES: usize = 64 * 1024;
const MAX_FIELDS: usize = 256;
const MAX_LINES: usize = 64;

struct Field<'a> {
    literal: &'a str,
    value: u64,
    delta: i128,
    width: usize,
}

// Decimal runs are ASCII, so both boundaries are also UTF-8 boundaries.
// CR, when present, belongs to the final literal of the line.
fn split<'a>(rest: &mut &'a str) -> (&'a str, &'a str) {
    let start = rest
        .find(|c: char| c.is_ascii_digit())
        .unwrap_or(rest.len());
    let (literal, tail) = rest.split_at(start);
    let len = tail.bytes().take_while(u8::is_ascii_digit).count();
    let (digits, next) = tail.split_at(len);
    *rest = next;
    (literal, digits)
}

fn padding(samples: [&str; 3]) -> Option<usize> {
    let width = samples
        .iter()
        .find(|s| s.len() > 1 && s.starts_with('0'))
        .map_or(0, |s| s.len());
    for s in samples {
        let natural = s.trim_start_matches('0').len().max(1);
        if s.len() != natural.max(width) {
            return None;
        }
    }
    Some(width)
}

pub(crate) fn extend(text: &str, max_bytes: usize) -> Option<String> {
    predict(text, max_bytes, false)
}

/// Two rows are useful when several independent fields move together.
/// No header or user prompt is parsed. A single changing field still
/// requires three observations to disambiguate the stride.
pub(crate) fn early(text: &str, max_bytes: usize) -> Option<String> {
    extend(text, max_bytes).or_else(|| predict(text, max_bytes, true))
}

/// Bootstrap a table only when the first data row repeats its numeric
/// identifier inside a label. Offset counters are proposals, too. The
/// verifier still chooses each token, including every delimiter and EOS.
pub(crate) fn seeded(text: &str, max_bytes: usize) -> Option<String> {
    early(text, max_bytes).or_else(|| seed(text, max_bytes))
}

fn seed(text: &str, max_bytes: usize) -> Option<String> {
    let mut lines = text.split('\n');
    let header = lines.next()?;
    let mut row = lines.next()?;
    let partial = lines.next()?;
    if lines.next().is_some()
        || max_bytes == 0
        || [header, row, partial].iter().any(|s| s.len() > LINE_BYTES)
    {
        return None;
    }
    let delimiter = [',', ';', '\t', '|']
        .into_iter()
        .find(|&d| header.contains(d))?;
    if header.contains('"')
        || row.contains('"')
        || header.matches(delimiter).count() != row.matches(delimiter).count()
    {
        return None;
    }
    let key = row.split_once(delimiter)?.0.parse::<u64>().ok()?;
    let mut echo = false;
    let mut fields = Vec::new();
    let suffix = loop {
        let (literal, digits) = split(&mut row);
        if digits.is_empty() {
            break literal;
        }
        if fields.len() == MAX_FIELDS {
            return None;
        }
        let value = digits.parse::<u64>().ok()?;
        echo |= value == key && literal.chars().any(char::is_alphabetic);
        // A typical independent offset is in whole hundreds or thousands.
        let delta = i128::from(value >= key && (value - key).is_multiple_of(100));
        fields.push(Field {
            literal,
            value,
            delta,
            width: padding([digits; 3])?,
        });
    };
    if !echo {
        return None;
    }
    render(fields, suffix, partial, max_bytes.min(OUTPUT_BYTES))
}

fn predict(text: &str, max_bytes: usize, pair: bool) -> Option<String> {
    let limit = max_bytes.min(OUTPUT_BYTES);
    if limit == 0 {
        return None;
    }
    let mut lines = text.rsplitn(5, '\n');
    let partial = lines.next()?;
    let mut c = lines.next()?;
    let mut b = lines.next()?;
    let mut a = if pair { b } else { lines.next()? };
    if [a, b, c, partial].iter().any(|s| s.len() > LINE_BYTES) {
        return None;
    }

    let mut fields = Vec::new();
    let suffix = loop {
        let (la, sa) = split(&mut a);
        let (lb, sb) = split(&mut b);
        let (lc, sc) = split(&mut c);
        if la != lb || lb != lc {
            return None;
        }
        if sa.is_empty() && sb.is_empty() && sc.is_empty() {
            break lc;
        }
        if fields.len() == MAX_FIELDS {
            return None;
        }
        let x = sa.parse::<u64>().ok()?;
        let y = sb.parse::<u64>().ok()?;
        let z = sc.parse::<u64>().ok()?;
        let delta = i128::from(z) - i128::from(y);
        if !pair && delta != i128::from(y) - i128::from(x) {
            return None;
        }
        fields.push(Field {
            literal: lc,
            value: z,
            delta,
            width: padding([sa, sb, sc])?,
        });
    };
    if fields.iter().all(|field| field.delta == 0) {
        return None;
    }
    if pair {
        let mut varying = fields.iter().filter(|f| f.delta != 0);
        let step = varying.next()?.delta;
        if step.abs() != 1 || varying.next()?.delta != step || varying.any(|f| f.delta != step) {
            return None;
        }
    }
    render(fields, suffix, partial, limit)
}

fn render(mut fields: Vec<Field<'_>>, suffix: &str, partial: &str, limit: usize) -> Option<String> {
    let mut line = String::new();
    let mut result = String::new();
    'rows: for index in 0..MAX_LINES {
        line.clear();
        for field in &mut fields {
            // Adding one u64-sized difference to a u64 fits in i128.
            let Ok(value) = u64::try_from(i128::from(field.value) + field.delta) else {
                break 'rows;
            };
            field.value = value;
            line.push_str(field.literal);
            write!(line, "{value:0width$}", width = field.width).ok()?;
        }
        line.push_str(suffix);
        line.push('\n');
        let next = if index == 0 {
            line.strip_prefix(partial)?
        } else {
            line.as_str()
        };
        let room = limit - result.len();
        if next.len() >= room {
            result.push_str(&next[..next.floor_char_boundary(room)]);
            break;
        }
        result.push_str(next);
    }
    (!result.is_empty()).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_extends_echoed_ids_and_keeps_delimiters() {
        let row = "key|name|slot|ram\r\n9|кран-009|309|64\r\n1";
        let next = "0|кран-010|310|64\r\n11|кран-011|311|64\r\n";
        assert_eq!(seeded(row, next.len()).as_deref(), Some(next));
        assert_eq!(seeded("id,tag\n99,v99\n", 9).as_deref(), Some("100,v100\n"));
        assert!(seeded("id,tag\n8,v008\n", 0).is_none());
        assert!(seeded("id,tag\n8,v008\n7", 32).is_none());
        assert!(seeded("id,tag\n8,5\n", 32).is_none());
        assert!(seeded("id,tag\n8,v008\n2,v002\n", 32).is_none());
        assert!(seeded("id,tag\n18446744073709551615,v18446744073709551615\n", 32).is_none());
    }

    #[test]
    fn early_requires_two_coordinated_counters() {
        assert_eq!(
            early("header\n02|unit-12\n03|unit-13\n0", 10).as_deref(),
            Some("4|unit-14\n")
        );
        assert_eq!(early("7:8\n6:7\n", 4).as_deref(), Some("5:6\n"));
        assert!(early("7:8\n6:9\n", 4).is_none());
        assert!(early("1,1\n2,1\n", 16).is_none());
        assert!(early("1,1\n3,3\n", 16).is_none());
        assert!(early("01,1\n02,2\n04", 16).is_none());
    }

    #[test]
    fn varying_and_constant_fields_preserve_layout() {
        let text = "head\nα008: 7/32\r\nα009: 5/32\r\nα010: 3/32\r\nα01";
        assert_eq!(extend(text, 1024).as_deref(), Some("1: 1/32\r\n"));
        assert_eq!(extend("7\n8\n9\n", 6).as_deref(), Some("10\n11\n"));
        assert_eq!(extend("11\n10\n09\n", 3).as_deref(), Some("08\n"));
        assert_eq!(extend("1\r\n2\r\n3\r\n4\r", 1).as_deref(), Some("\n"));
    }

    #[test]
    fn refuses_unstable_or_unconfirmed_patterns() {
        for s in [
            "1\n2\n",
            "a\na\na\n",
            "1\n1\n1\n",
            "1\n2\n4\n",
            "1\n2!\n3\n",
            "1\n2\r\n3\n",
            "01\n002\n003\n",
            "1 2\n2 3\n3\n",
            "x1\nx2\nx3\nx5",
            "x1\nx2\nx3\nx4 trailing",
            "2\n1\n0\n",
            "18446744073709551613\n18446744073709551614\n18446744073709551615\n",
            "18446744073709551614\n18446744073709551615\n18446744073709551616\n",
        ] {
            assert_eq!(extend(s, usize::MAX), None, "{s:?}");
        }
    }

    #[test]
    fn byte_budget_is_utf8_safe_and_output_is_bounded() {
        let text = "🦀1\n🦀2\n🦀3\n";
        assert!(extend(text, 0).is_none());
        assert!(extend(text, 3).is_none());
        assert_eq!(extend(text, 7).as_deref(), Some("🦀4\n"));
        assert_eq!(extend(text, usize::MAX).unwrap().lines().count(), 64);
        let prefix = "x".repeat(2000);
        let big = format!("{prefix}1\n{prefix}2\n{prefix}3\n");
        assert_eq!(extend(&big, usize::MAX).unwrap().len(), OUTPUT_BYTES);
        let long = "x".repeat(LINE_BYTES + 1);
        assert!(extend(&format!("1\n2\n3\n{long}"), 8).is_none());
    }
}
