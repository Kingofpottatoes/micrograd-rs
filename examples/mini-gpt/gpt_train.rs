mod gpt;

use gpt::{Gpt, get_batch, tokens_to_var};
use mg_autograd::Var;
use mg_nn::{
    Module,
    data::{one_hot, tokenizer::BpeTokenizer},
    loss::cross_entropy_loss,
    metrics::evaluate_loss,
    optimizer::{Adam, Optimizer, cosine_lr},
};
use mg_tensor::manual_seed;

use crate::gpt::generate;
const DATA_PATH: &str = "data/shakespeare/input.txt";
const TOKENIZER_PATH: &str = "models/bpe_shakespeare.txt";
const MODEL_PATH: &str = "models/minigpt_shakespeare.safetensors";
fn main() {
    manual_seed(0);
    let txt = std::fs::read_to_string(DATA_PATH).expect("failed to load data");
    let start = std::time::Instant::now();
    let sample = txt.chars().take(2_000_000).collect::<String>();
    let tokenizer = BpeTokenizer::train_with_sample(&txt, &sample, 500);
    println!("tokenizer training:{:?}", start.elapsed());
    tokenizer
        .save(TOKENIZER_PATH)
        .expect("failed to save tokenizer");
    println!("vocabulary len : {}", tokenizer.vocab_size());
    let start = std::time::Instant::now();
    let txt_tokens = tokenizer.encode(&txt);
    println!("tokenizer encoding:{:?}", start.elapsed());
    println!(
        "vocab size: {}, token size: {}, compression rate :{}",
        txt.chars().count(),
        txt_tokens.len(),
        txt_tokens.len() as f32 / txt.chars().count() as f32
    );
    let split_data = (txt_tokens.len() as f32 * (9.0 / 10.0)) as usize;
    let (txt_train_tokens, txt_eval_tokens) = txt_tokens.split_at(split_data);
    println!(
        "train: {}, eval :{}",
        txt_train_tokens.len(),
        txt_eval_tokens.len()
    );
    let vocab_size = tokenizer.vocab_size();
    let block_size = 32;
    let batch_size = 32;
    let n_embd = 64;
    let n_head = 4;
    let n_layers = 4;
    let dropout = 0.2;
    let model = Gpt::new(vocab_size, block_size, n_embd, n_head, n_layers, dropout);
    let mut adam = Adam::new(model.parameters(), 0.003).weight_decay(0.1);
    let start = std::time::Instant::now();
    for i in 0..5000 {
        let (x, y) = get_batch(txt_train_tokens, block_size, batch_size);
        let y_one_hot = Var::new(one_hot(&y, vocab_size));
        let logits = model.forward(&tokens_to_var(&x, &[batch_size, block_size]));
        let loss = cross_entropy_loss(&logits, &y_one_hot);
        adam.zero_grad();
        loss.backward();
        adam.set_lr(cosine_lr(i, 200, 5000, 0.003, 0.0003));
        adam.step();
        if i % 100 == 0 {
            model.eval();
            let train_loss = evaluate_loss(20, || {
                let (x, y) = get_batch(txt_train_tokens, block_size, batch_size);
                let y_one_hot = Var::new(one_hot(&y, vocab_size));
                let logits = model.forward(&tokens_to_var(&x, &[batch_size, block_size]));
                cross_entropy_loss(&logits, &y_one_hot)
            });
            let eval_loss = evaluate_loss(20, || {
                let (x, y) = get_batch(txt_eval_tokens, block_size, batch_size);
                let y_one_hot = Var::new(one_hot(&y, vocab_size));
                let logits = model.forward(&tokens_to_var(&x, &[batch_size, block_size]));
                cross_entropy_loss(&logits, &y_one_hot)
            });
            println!("train loss: {train_loss:.4} eval loss {eval_loss:.4}",);
            model.train();
        }
    }
    model.eval();
    println!("model training {:?}", start.elapsed());
    model.save(MODEL_PATH).expect("failed to save the model");
    let context = txt_eval_tokens[..block_size].to_vec();
    let generated_txt = generate(&model, &context, 300, 0.8, 0.8);
    println!("generated txt: \n {}", tokenizer.decode(&generated_txt))
}
