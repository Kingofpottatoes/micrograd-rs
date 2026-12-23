mod gpt;

use gpt::{Gpt, get_batch, tokens_to_var};
use mg_autograd::Var;
use mg_nn::{
    Module,
    data::{one_hot, tokenizer::BpeTokenizer},
    loss::cross_entropy_loss,
    metrics::evaluate_loss,
    optimizer::{Adam, Optimizer},
};
use mg_tensor::manual_seed;

use crate::gpt::generate;
fn main() {
    manual_seed(0);
    let txt = std::fs::read_to_string("data/shakespeare/input.txt")
        .expect("failed to load shakespear data");
    let start = std::time::Instant::now();
    let tokenizer = BpeTokenizer::train(&txt, 500);
    println!("{:?}", start.elapsed());
    println!("vocabulary len : {}", tokenizer.vocab_size());
    let txt_tokens = tokenizer.encode(&txt);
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
    let mut adam = Adam::new(model.parameters(), 0.003);
    let start = std::time::Instant::now();
    for i in 0..5000 {
        let (x, y) = get_batch(txt_train_tokens, block_size, batch_size);
        let y_one_hot = Var::new(one_hot(&y, vocab_size));
        let logits = model.forward(&tokens_to_var(&x, &[batch_size, block_size]));
        let loss = cross_entropy_loss(&logits, &y_one_hot);
        adam.zero_grad();
        loss.backward();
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
    println!("{:?}", start.elapsed());
    model
        .save("midgpt_bpe.safetensors")
        .expect("failed to save the model");
    let context = txt_eval_tokens[..block_size].to_vec();
    let generated_txt = generate(&model, &context, 300, 0.5);
    println!("generated txt: \n {}", tokenizer.decode(&generated_txt))
}
