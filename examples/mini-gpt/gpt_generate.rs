mod gpt;

use gpt::Gpt;
use mg_nn::{Module, data::tokenizer::BpeTokenizer};
use mg_tensor::manual_seed;

use crate::gpt::generate;

fn main() {
    manual_seed(0);
    let txt = std::fs::read_to_string("data/shakespeare/input.txt")
        .expect("failed to load shakespear data");
    let tokenizer = BpeTokenizer::train(&txt, 500);
    let txt_tokens = tokenizer.encode(&txt);
    let split_data = (txt_tokens.len() as f32 * (9.0 / 10.0)) as usize;
    let (_, txt_eval_tokens) = txt_tokens.split_at(split_data);
    let vocab_size = tokenizer.vocab_size();
    let block_size = 32;
    let n_embd = 64;
    let n_head = 4;
    let n_layers = 4;
    let dropout = 0.2;
    let model = Gpt::new(vocab_size, block_size, n_embd, n_head, n_layers, dropout);
    model
        .load("models/midgpt.safetensors")
        .expect("unable to load the model");
    model.eval();
    let context = &txt_eval_tokens[..block_size];
    let generated_txt = generate(&model, context, 300, 0.8);
    println!("generated txt: \n {}", tokenizer.decode(&generated_txt))
}
