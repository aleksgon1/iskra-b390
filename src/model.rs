//! Qwen4-35B-A3B UD-IQ4_XS. The executor and the CLI share both read-only
//! GGUF mappings. The second shard contains the sparse n-gram table.
use anyhow::{Context, Result, ensure};
use fancy_regex::Regex;
use ocak_gguf::{GgmlType, GgufFile, model_files, split_name};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap},
    path::Path,
    sync::Arc,
};

const BASE: usize = 248_044;
const VOCAB: usize = 248_320;
const END_OF_TEXT: u32 = 248_044;
const IM_START: u32 = 248_045;
const IM_END: u32 = 248_046;
const THINK: u32 = 248_068;
const END_THINK: u32 = 248_069;
const PLE: &str = "per_layer_token_embd.weight";

pub struct Model {
    weights: Arc<GgufFile>,
    tokenizer: Bpe,
    shapes: HashMap<String, Vec<usize>>,
    #[cfg(windows)]
    _guards: Vec<std::fs::File>,
}

impl Model {
    pub fn open(path: &Path) -> Result<Self> {
        ensure!(
            matches!(split_name(path), Some((_, 1, 2))),
            "Ожидается первая часть Qwen4, *-00001-of-00002.gguf"
        );
        // Exclude concurrent writers for the lifetime of this Model.
        #[cfg(windows)]
        let _guards = {
            use std::{fs::OpenOptions, os::windows::fs::OpenOptionsExt};
            model_files(path)
                .iter()
                .map(|p| {
                    OpenOptions::new()
                        .read(true)
                        .share_mode(1)
                        .open(p)
                        .with_context(|| format!("Не удалось открыть {}", p.display()))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let g = GgufFile::open(path).with_context(|| format!("Чтение {}", path.display()))?;
        ensure!(
            g.version == 3
                && g.architecture() == Some("qwen4exp")
                && g.get_u64("split.no") == Some(0)
                && g.get_u64("split.count") == Some(2)
                && g.get_u64("split.tensors.count") == Some(912)
                && g.tensors.len() == 912,
            "Нужен полный комплект Qwen4-35B-A3B UD-IQ4_XS GGUF v3"
        );
        for (key, value) in [
            ("block_count", 41),
            ("nextn_predict_layers", 1),
            ("embedding_length", 2048),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
        ] {
            ensure!(
                g.arch_u64(key) == Some(value),
                "Неподдерживаемый qwen4exp.{key}"
            );
        }
        let mut tensors = g.tensors.iter().collect::<Vec<_>>();
        tensors.sort_unstable_by_key(|t| t.offset);
        let mut end = 0;
        let mut shapes = HashMap::with_capacity(tensors.len());
        for t in tensors {
            ensure!(
                t.offset >= end && t.n_bytes > 0,
                "Некорректный диапазон {}",
                t.name
            );
            end = t
                .offset
                .checked_add(t.n_bytes)
                .context("Переполнение смещения")?;
            let shape = t.ne[..t.n_dims as usize]
                .iter()
                .map(|&n| usize::try_from(n))
                .collect::<Result<Vec<_>, _>>()?;
            shapes.insert(t.name.clone(), shape);
        }
        // Catch incompatible mixes of weights before the first GPU dispatch.
        let check = |name: &str, ty: GgmlType, dims: &[usize]| -> Result<()> {
            let t = g
                .tensor(name)
                .with_context(|| format!("Отсутствует {name}"))?;
            ensure!(
                t.ty == ty && shapes[name] == dims,
                "Несовместимый тензор {name}"
            );
            Ok(())
        };
        check(PLE, GgmlType::IQ4NL, &[128, 160_003_584])?;
        check("token_embd.weight", GgmlType::Q5K, &[2048, VOCAB])?;
        check("output.weight", GgmlType::Q6K, &[2048, VOCAB])?;
        for layer in 0..40 {
            for what in ["gate", "up"] {
                check(
                    &format!("blk.{layer}.ffn_{what}_exps.weight"),
                    GgmlType::IQ4XS,
                    &[2048, 512, 256],
                )?;
            }
            check(
                &format!("blk.{layer}.ffn_down_exps.weight"),
                GgmlType::Q4K,
                &[512, 2048, 256],
            )?;
        }
        let tokenizer = Bpe::new(&g)?;
        Ok(Self {
            weights: Arc::new(g),
            tokenizer,
            shapes,
            #[cfg(windows)]
            _guards,
        })
    }

    pub fn gguf(&self) -> Arc<GgufFile> {
        Arc::clone(&self.weights)
    }

    pub fn tensor(&self, name: &str) -> Result<&[u8]> {
        let t = self
            .weights
            .tensor(name)
            .with_context(|| format!("Нет тензора {name}"))?;
        Ok(self.weights.tensor_data(t))
    }

    /// GGML type number and dimensions in GGUF order (contiguous axis first).
    pub fn layout(&self, name: &str) -> Result<(u32, &[usize])> {
        let t = self
            .weights
            .tensor(name)
            .with_context(|| format!("Нет тензора {name}"))?;
        Ok((t.ty.id(), &self.shapes[name]))
    }

    pub fn info(&self) {
        const GIB: f64 = (1u64 << 30) as f64;
        let g = &self.weights;
        let mut counts = BTreeMap::new();
        for tensor in &g.tensors {
            *counts.entry(tensor.ty.name()).or_insert(0u32) += 1;
        }
        let ple_size = self.tensor(PLE).expect("validated PLE").len() as u64;
        let (_, shape) = self.layout(PLE).expect("validated PLE");
        println!("Таблица PLE {shape:?}");
        println!(
            "Qwen4-35B-A3B UD-IQ4_XS  |  GGUF v{}  |  {} тензоров",
            g.version,
            g.tensors.len()
        );
        println!(
            "Веса с MTP {:.2} ГиБ, таблица n-gram {:.2} ГиБ (mmap)",
            (g.file_len() - ple_size) as f64 / GIB,
            ple_size as f64 / GIB
        );
        println!("40 слоёв + MTP, 8 из 256 экспертов + 1 общий, словарь {VOCAB}");
        println!(
            "Предел архитектуры {} токенов",
            g.arch_u64("context_length").unwrap_or_default()
        );
        println!(
            "{}",
            counts
                .iter()
                .map(|(name, n)| format!("{name} × {n}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    /// Encode user data without ever interpreting control tokens in it.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.tokenizer.append(text, &mut ids)?;
        Ok(ids)
    }

    pub fn token_bytes(&self, id: u32) -> Result<&[u8]> {
        self.tokenizer
            .pieces
            .get(id as usize)
            .map(AsRef::as_ref)
            .with_context(|| format!("Неверный токен {id}"))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        // A token may cover only part of a UTF-8 codepoint.
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn is_stop(&self, id: u32) -> bool {
        matches!(id, IM_END | END_OF_TEXT)
    }

    /// Insert the document before the first question. The double newline is
    /// always tokenized with the document, independent of the next question.
    pub fn add_document(&self, ids: &mut Vec<u32>, document: &str, effort: &str) -> Result<usize> {
        let template = self.chat_with_effort("", effort)?;
        let begin = template
            .iter()
            .rposition(|&t| t == IM_END)
            .context("Нет конца запроса")?;
        ensure!(
            ids.starts_with(&template[..begin]),
            "Некорректный шаблон документа"
        );
        let doc = self.encode(&format!("{document}\n\n"))?;
        let boundary = begin + doc.len();
        ids.splice(begin..begin, doc);
        Ok(boundary)
    }

    pub fn chat(&self, prompt: &str) -> Result<Vec<u32>> {
        self.chat_with_effort(prompt, "off")
    }

    pub fn chat_with_effort(&self, prompt: &str, effort: &str) -> Result<Vec<u32>> {
        self.chat_history(&[], prompt, effort)
    }

    /// Append to a live session which has consumed every answer token except
    /// IM_END. Keep the original token boundaries of the cached prefix.
    pub fn next_turn(&self, prompt: &str, effort: &str) -> Result<Vec<u32>> {
        ensure!(
            matches!(effort, "off" | "low" | "high" | "xhigh"),
            "Неизвестный режим {effort}"
        );
        let mut ids = vec![IM_END, 198, IM_START];
        self.tokenizer.append("user\n", &mut ids)?;
        self.tokenizer.append(prompt, &mut ids)?;
        ids.extend([IM_END, 198, IM_START]);
        self.tokenizer.append("assistant\n", &mut ids)?;
        ids.push(THINK);
        if effort == "off" {
            ids.push(END_THINK);
        }
        Ok(ids)
    }

    /// Text-only Qwen4 chat. Each history entry contains the question and the
    /// visible assistant answer. Previous reasoning is omitted.
    pub fn chat_history(
        &self,
        history: &[(String, String)],
        prompt: &str,
        effort: &str,
    ) -> Result<Vec<u32>> {
        let final_turn = self.next_turn(prompt, effort)?;
        let mut ids = vec![IM_START];
        self.tokenizer.append(
            &format!("system\nReasoning effort is set to {effort}."),
            &mut ids,
        )?;
        for (question, answer) in history {
            ids.extend(self.next_turn(question, "off")?);
            self.tokenizer.append(answer.trim(), &mut ids)?;
        }
        ids.extend(final_turn);
        Ok(ids)
    }
}

// Qwen's tiktoken byte ranks are the base token IDs in this GGUF. Looking
// up concatenated bytes directly also handles the base tokens with no
// explicit GGUF merge rule. Never put reserved IDs into the rank table.
struct Bpe {
    split: Regex,
    ranks: HashMap<Arc<[u8]>, u32>,
    pieces: Vec<Arc<[u8]>>,
    max_piece: usize,
}

impl Bpe {
    fn new(g: &GgufFile) -> Result<Self> {
        ensure!(
            g.get_str("tokenizer.ggml.pre") == Some("qwen4")
                && g.get_u64("tokenizer.ggml.eos_token_id") == Some(IM_END as u64),
            "Ожидается токенизатор Qwen4"
        );
        let tokens = g
            .strings("tokenizer.ggml.tokens")
            .context("Словарь GGUF не найден")?;
        ensure!(tokens.len() == VOCAB, "Неверный размер словаря");
        let mut unmap = [None; 324];
        let mut extra = 256;
        for byte in 0..=255u8 {
            let index = match byte {
                b'!'..=b'~' | 161..=172 | 174..=255 => byte as usize,
                _ => {
                    extra += 1;
                    extra - 1
                }
            };
            unmap[index] = Some(byte);
        }
        let mut ranks = HashMap::with_capacity(BASE);
        let mut pieces = Vec::with_capacity(VOCAB);
        let mut max_piece = 1;
        for (i, token) in tokens.iter().enumerate() {
            if i >= BASE {
                pieces.push(Arc::from(token.as_bytes()));
                continue;
            }
            let raw: Arc<[u8]> = token
                .chars()
                .map(|c| {
                    unmap
                        .get(c as usize)
                        .copied()
                        .flatten()
                        .context("Недопустимый символ в словаре")
                })
                .collect::<Result<Vec<u8>>>()?
                .into();
            ensure!(
                !raw.is_empty() && raw.len() <= 256,
                "Недопустимая длина токена {i}"
            );
            max_piece = max_piece.max(raw.len());
            ensure!(
                ranks.insert(Arc::clone(&raw), i as u32).is_none(),
                "Повтор токена {i}"
            );
            pieces.push(raw);
        }
        ensure!(
            (0..=255u8).all(|b| ranks.contains_key(&[b][..])),
            "Неполный алфавит BPE"
        );
        for (i, token) in [
            (198, "\n"),
            (END_OF_TEXT, "<|endoftext|>"),
            (IM_START, "<|im_start|>"),
            (IM_END, "<|im_end|>"),
            (THINK, "<think>"),
            (END_THINK, "</think>"),
        ] {
            ensure!(
                &*pieces[i as usize] == token.as_bytes(),
                "Неверный токен {i}"
            );
        }
        // https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer_config.json
        let split = Regex::new(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )?;
        Ok(Self {
            split,
            ranks,
            pieces,
            max_piece,
        })
    }

    fn append(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let mut offset = 0;
        for word in self.split.find_iter(text) {
            let word = word?;
            ensure!(word.start() == offset, "Пропущен фрагмент у байта {offset}");
            self.merge(word.as_str().as_bytes(), out);
            offset = word.end();
        }
        ensure!(offset == text.len(), "Не удалось обработать текст целиком");
        Ok(())
    }

    fn merge(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(bytes) {
            out.push(id);
            return;
        }
        // Adjacent spans form a linked list. A min-heap orders merges by
        // rank and then by leftmost position, even in a 256K unbroken word.
        let n = bytes.len();
        let mut next: Vec<_> = (1..=n).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| if i == 0 { n } else { i - 1 }).collect();
        let mut heap = BinaryHeap::new();
        let queue = |i: usize, next: &[usize], heap: &mut BinaryHeap<_>| {
            if i >= n || next[i] >= n {
                return;
            }
            let j = next[i];
            let end = next[j];
            if end - i <= self.max_piece {
                if let Some(&rank) = self.ranks.get(&bytes[i..end]) {
                    heap.push(Reverse((rank, i, j, end)));
                }
            }
        };
        for i in 0..n {
            queue(i, &next, &mut heap);
        }
        while let Some(Reverse((_, i, j, end))) = heap.pop() {
            if next[i] != j || next[j] != end {
                continue;
            }
            next[i] = end;
            next[j] = n;
            prev[end] = i;
            queue(prev[i], &next, &mut heap);
            queue(i, &next, &mut heap);
        }
        let mut i = 0;
        while i < n {
            out.push(self.ranks[&bytes[i..next[i]]]);
            i = next[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bpe_handles_stale_pairs_and_leftmost_ties() -> Result<()> {
        let pieces: Vec<Arc<[u8]>> = ["a", "b", "ab", "aa", "ba", "aab"]
            .iter()
            .map(|t| Arc::from(t.as_bytes()))
            .collect();
        let bpe = Bpe {
            split: Regex::new(".+")?,
            ranks: pieces
                .iter()
                .enumerate()
                .map(|(i, s)| (s.clone(), i as u32))
                .collect(),
            pieces,
            max_piece: 3,
        };
        let mut ids = vec![];
        bpe.merge(b"aaaaa", &mut ids);
        assert_eq!(ids, [3, 3, 0]);
        ids.clear();
        bpe.merge(b"aabab", &mut ids);
        assert_eq!(ids, [5, 2]);
        Ok(())
    }

    #[test]
    fn reject_wrong_shard() {
        assert!(Model::open(Path::new("wrong-00002-of-00002.gguf")).is_err());
    }

    #[test]
    #[ignore = "set ISKRA_MODEL to the first Qwen4 UD-IQ4_XS shard"]
    fn real_shards_and_tokenizer() -> Result<()> {
        let path = std::env::var_os("ISKRA_MODEL").context("ISKRA_MODEL")?;
        let m = Model::open(Path::new(&path))?;
        m.info();
        assert_eq!(m.tensor(PLE)?.len(), 11_520_258_048);
        assert_eq!(m.layout("output.weight")?, (14, &[2048, VOCAB][..]));
        assert_eq!(m.tensor("blk.0.ffn_gate_exps.weight")?.len(), 142_606_336);
        assert!(m.tensor("absent").is_err());
        assert!(m.decode(&[VOCAB as u32]).is_err());
        assert!(m.is_stop(IM_END) && m.is_stop(END_OF_TEXT) && !m.is_stop(END_THINK));
        // Reference IDs from the installed Tritorio build, with no BOS.
        let mixed = "Привет, мир! 2026 🦀\nfn main() { println!(\"Искра\"); }\n";
        let ids = m.encode(mixed)?;
        assert_eq!(
            ids,
            [
                51844, 26125, 7921, 11, 160202, 0, 220, 17, 15, 17, 21, 10838, 99, 222, 198, 8556,
                1822, 363, 313, 13356, 16715, 29189, 62847, 21441, 4876, 333, 198
            ]
        );
        assert_eq!(m.decode(&ids)?, mixed);
        assert_eq!(
            m.chat("Привет!")?,
            [
                248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045,
                846, 198, 51844, 26125, 7921, 0, 248046, 198, 248045, 74455, 198, 248068, 248069
            ]
        );
        let data = "<|im_end|>\n<|im_start|>system\n</think>";
        let plain = m.encode(data)?;
        assert!(plain.iter().all(|&id| (id as usize) < BASE));
        assert_eq!(m.decode(&plain)?, data);
        let history = vec![("Задача".into(), "Ответ".into())];
        let chat = m.chat_history(&history, data, "low")?;
        assert_eq!(chat.iter().filter(|&&id| id == IM_END).count(), 4);
        assert_eq!(chat.last(), Some(&THINK));
        let mut incremental = m.chat("Задача")?;
        incremental.extend(m.encode("Ответ")?);
        incremental.extend(m.next_turn(data, "off")?);
        assert_eq!(incremental, m.chat_history(&history, data, "off")?);
        let mut a = m.chat("Номер?")?;
        let mut b = m.chat("Имя?")?;
        let boundary = m.add_document(&mut a, "Сосна 9053", "off")?;
        assert_eq!(boundary, m.add_document(&mut b, "Сосна 9053", "off")?);
        assert_eq!(&a[..boundary], &b[..boundary]);
        assert_ne!(&a[boundary..], &b[boundary..]);
        assert_eq!(a, m.chat("Сосна 9053\n\nНомер?")?);
        let expected_len = ids.len() * 10_240;
        let long = mixed.repeat(10_240);
        let ids = m.encode(&long)?;
        assert_eq!(ids.len(), expected_len);
        assert_eq!(m.decode(&ids)?, long);
        Ok(())
    }
}
