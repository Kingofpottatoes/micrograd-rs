use std::collections::{HashMap, HashSet};

pub struct CharTokenizer {
    vocabulary: Vec<char>,
    encoder: HashMap<char, usize>,
}
impl CharTokenizer {
    pub fn new(text: &str) -> CharTokenizer {
        let char_set = text.chars().collect::<HashSet<char>>();
        let mut vocabulary = char_set.into_iter().collect::<Vec<char>>();
        vocabulary.sort();
        let mut encoder = HashMap::new();
        for (i, &char) in vocabulary.iter().enumerate() {
            encoder.insert(char, i);
        }
        CharTokenizer {
            vocabulary,
            encoder,
        }
    }
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens = Vec::with_capacity(text.len());
        for c in text.chars() {
            tokens.push(self.encoder[&c]);
        }
        tokens
    }
    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut txt = "".to_string();
        for &token in tokens.iter() {
            txt.push(self.vocabulary[token])
        }
        txt
    }
}

pub struct BpeTokenizer {
    tokenizer: CharTokenizer,
    merges: Vec<(usize, usize)>,
    vocabulary: Vec<String>,
}
impl BpeTokenizer {
    pub fn count_pairs(tokens: &[usize]) -> HashMap<(usize, usize), usize> {
        let mut pair_counts = HashMap::new();
        for window in tokens.windows(2) {
            *pair_counts.entry((window[0], window[1])).or_insert(0) += 1;
        }
        pair_counts
    }
    pub fn merge(tokens: &[usize], pair: (usize, usize), new_id: usize) -> Vec<usize> {
        let mut i = 0;
        let mut new_tokens = Vec::new();
        while i < tokens.len() {
            if i + 1 < tokens.len() && (tokens[i], tokens[i + 1]) == pair {
                new_tokens.push(new_id);
                i += 2;
            } else {
                new_tokens.push(tokens[i]);
                i += 1;
            }
        }
        new_tokens
    }
    pub fn train(text: &str, n_merges: usize) -> BpeTokenizer {
        let tokenizer = CharTokenizer::new(text);
        let mut tokens = tokenizer.encode(text);
        let mut vocabulary = (0..tokenizer.vocab_size())
            .map(|id| tokenizer.decode(&[id]))
            .collect::<Vec<String>>();
        let mut merges = Vec::new();
        for _ in 0..n_merges {
            let pair_counts = BpeTokenizer::count_pairs(&tokens);
            if pair_counts.is_empty() {
                break;
            }
            let best_pair = pair_counts
                .iter()
                .max_by_key(|(pair, count)| (*count, *pair))
                .expect("cosmic_flip");
            let new_id = vocabulary.len();
            tokens = BpeTokenizer::merge(&tokens, *best_pair.0, new_id);
            merges.push(*best_pair.0);
            vocabulary.push(format!(
                "{}{}",
                vocabulary[best_pair.0.0], vocabulary[best_pair.0.1]
            ));
        }

        BpeTokenizer {
            tokenizer,
            merges,
            vocabulary,
        }
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens = self.tokenizer.encode(text);
        for (i, pair) in self.merges.iter().enumerate() {
            tokens = BpeTokenizer::merge(&tokens, *pair, self.tokenizer.vocab_size() + i);
        }
        tokens
    }
    pub fn decode(&self, tokens: &[usize]) -> String {
        let mut txt = "".to_string();
        for &token in tokens.iter() {
            txt.push_str(&self.vocabulary[token]);
        }
        txt
    }
    pub fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }
}
