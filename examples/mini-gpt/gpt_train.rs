use mg_autograd::Var;
use mg_nn::{
    data::{one_hot, tokenizer::CharTokenizer},
    loss::cross_entropy_loss,
    optimizer::{Adam, Optimizer},
};
use mg_tensor::{Tensor, with_rng};
use rand::RngExt;

fn main() {
    let txt = std::fs::read_to_string("data/shakespeare/input.txt")
        .expect("failed to load shakespear data");
    let tokenizer = CharTokenizer::new(&txt);
    println!("vocabulary len : {}", tokenizer.vocab_size());
    let txt_tokens = tokenizer.encode(&txt);
    let split_data = (txt_tokens.len() as f32 * (9.0 / 10.0)) as usize;
    let (txt_train_tokens, txt_eval_tokens) = txt_tokens.split_at(split_data);
    println!(
        "train: {}, eval :{}",
        txt_train_tokens.len(),
        txt_eval_tokens.len()
    );
    let vocab_size = tokenizer.vocab_size();
    let block_size = 8;
    let batch_size = 32;
    let weights = Var::new(Tensor::fill([vocab_size, vocab_size], 0.0));
    let mut adam = Adam::new(vec![weights.clone()], 0.1);
    for i in 0..2000 {
        let (x, y) = get_batch(txt_train_tokens, block_size, batch_size);
        let x_one_hot = Var::new(one_hot(&x, vocab_size));
        let y_one_hot = Var::new(one_hot(&y, vocab_size));
        let logits = x_one_hot.matmul(&weights);
        let loss = cross_entropy_loss(&logits, &y_one_hot);
        adam.zero_grad();
        loss.backward();
        adam.step();
        if i % 100 == 0 {
            println!("loss: {}", loss.data().get([0, 0]))
        }
    }
    let mut current = tokenizer.encode("\n")[0];
    let mut generated_txt = Vec::new();
    let w = weights.data();
    for _ in 0..300 {
        let logits = (0..vocab_size)
            .map(|j| w.get([current, j]))
            .collect::<Vec<f32>>();
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let exp_logits_sum = logits.iter().map(|logit| (logit - max).exp()).sum::<f32>();
        let softmax = logits
            .iter()
            .map(|logit| (logit - max).exp() / exp_logits_sum)
            .collect::<Vec<f32>>();
        let next = sample(&softmax);
        generated_txt.push(next);
        current = next
    }
    println!("generated txt: \n {}", tokenizer.decode(&generated_txt))
}

fn get_batch(tokens: &[usize], block_size: usize, batch_size: usize) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch_size * block_size);
    let mut y = Vec::with_capacity(batch_size * block_size);
    for _ in 0..batch_size {
        let start = with_rng(|rng| rng.random_range(0..tokens.len() - block_size));
        x.extend_from_slice(&tokens[start..start + block_size]);
        y.extend_from_slice(&tokens[(start + 1)..(start + block_size + 1)]);
    }
    (x, y)
}
fn sample(probs: &[f32]) -> usize {
    let mut cumul = 0.0;
    let r = with_rng(|rng| rng.random_range(0.0..1.0));
    for (i, prob) in probs.iter().enumerate() {
        cumul += prob;
        if cumul >= r {
            return i;
        }
    }
    probs.len() - 1
}
