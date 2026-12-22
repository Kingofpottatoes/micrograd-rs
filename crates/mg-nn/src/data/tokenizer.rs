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
