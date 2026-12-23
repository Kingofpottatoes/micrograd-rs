mod gpt;

use gpt::Gpt;
use mg_nn::{Module, data::tokenizer::BpeTokenizer};
use mg_tensor::manual_seed;

use crate::gpt::generate;

const TOKENIZER_PATH: &str = "models/bpe_shakespeare.txt";
const MODEL_PATH: &str = "models/minigpt_shakespeare.safetensors";

fn main() {
    manual_seed(0);
    let tokenizer = BpeTokenizer::load(TOKENIZER_PATH).expect("failed to load tokenizer");
    let vocab_size = tokenizer.vocab_size();
    let block_size = 32;
    let n_embd = 64;
    let n_head = 4;
    let n_layers = 4;
    let dropout = 0.2;
    let model = Gpt::new(vocab_size, block_size, n_embd, n_head, n_layers, dropout);
    model.load(MODEL_PATH).expect("unable to load the model");
    model.eval();
    let context = &tokenizer.encode(&std::env::args().nth(1).unwrap_or("ROMEO:".to_string()));
    let generated_txt = generate(&model, context, 300, 0.8, 0.8);
    println!("generated txt: \n {}", tokenizer.decode(&generated_txt))
}
