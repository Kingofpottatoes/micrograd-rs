use mg_autograd::{Var, no_grad};
use mg_nn::{
    LayerNorm, Linear, Module,
    attention::Block,
    data::{one_hot, tokenizer::CharTokenizer},
    loss::cross_entropy_loss,
    metrics::evaluate_loss,
    optimizer::{Adam, Optimizer},
    prefixed,
};
use mg_tensor::{Tensor, manual_seed, with_rng};
use rand::RngExt;
struct Gpt {
    tok_emb: Var,
    pos_emb: Var,
    blocks: Vec<Block>,
    lm_head: Linear,
    vocab_size: usize,
    block_size: usize,
    n_embd: usize,
    ln_f: LayerNorm,
}
impl Gpt {
    pub fn new(
        vocab_size: usize,
        block_size: usize,
        n_embd: usize,
        n_head: usize,
        n_layer: usize,
        dropout: f32,
    ) -> Gpt {
        let tok_emb = Var::new(Tensor::rand([vocab_size, n_embd]).scale(0.1));
        let pos_emb = Var::new(Tensor::rand([block_size, n_embd]).scale(0.1));
        let lm_head = Linear::new(n_embd, vocab_size);
        let mut blocks = Vec::new();
        for _ in 0..n_layer {
            blocks.push(Block::new(n_embd, n_head, dropout));
        }
        let ln_f = LayerNorm::new(n_embd);
        Gpt {
            tok_emb,
            pos_emb,
            blocks,
            lm_head,
            vocab_size,
            block_size,
            n_embd,
            ln_f,
        }
    }
}
impl Module for Gpt {
    fn forward(&self, x: &Var) -> Var {
        let batch_size = x.data().shape()[0];
        let ids = x
            .data()
            .data()
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<usize>>();
        let tok = self.tok_emb.embedding(&ids);
        let tok_3d = tok.reshape(&[batch_size, self.block_size, self.n_embd]);
        let mut h = tok_3d.add(&self.pos_emb);
        for block in self.blocks.iter() {
            h = block.forward(&h);
        }
        h = self.ln_f.forward(&h);
        let logits = self.lm_head.forward(&h);
        logits.reshape(&[batch_size * self.block_size, self.vocab_size])
    }
    fn parameters(&self) -> Vec<Var> {
        let mut params = vec![self.tok_emb.clone(), self.pos_emb.clone()];
        params.extend(self.lm_head.parameters());
        for block in self.blocks.iter() {
            params.extend(block.parameters());
        }
        params.extend(self.ln_f.parameters());
        params
    }
    fn train(&self) {
        for block in self.blocks.iter() {
            block.train();
        }
    }
    fn eval(&self) {
        for block in self.blocks.iter() {
            block.eval();
        }
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = vec![
            ("tok_emb".to_string(), self.tok_emb.clone()),
            ("pos_emb".to_string(), self.pos_emb.clone()),
        ];
        for (i, block) in self.blocks.iter().enumerate() {
            parameters.extend(prefixed(&format!("blocks.{i}"), block));
        }
        parameters.extend(prefixed("ln_f", &self.ln_f));
        parameters.extend(prefixed("lm_head", &self.lm_head));
        parameters
    }
}
fn main() {
    manual_seed(0);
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
    let block_size = 32;
    let batch_size = 32;
    let n_embd = 64;
    let n_head = 4;
    let n_layers = 4;
    let dropout = 0.2;
    let model = Gpt::new(vocab_size, block_size, n_embd, n_head, n_layers, dropout);
    let mut adam = Adam::new(model.parameters(), 0.003);
    let start = std::time::Instant::now();
    for i in 0..500 {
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
        .save("../../models/minigpt.safetensor")
        .expect("failed to save the model");
    let mut context = txt_eval_tokens[..block_size].to_vec();
    let mut generated_txt = Vec::new();
    for _ in 0..300 {
        let logits = no_grad(|| model.forward(&tokens_to_var(&context, &[1, block_size])));
        let logits = (0..vocab_size)
            .map(|j| logits.data().get([block_size - 1, j]))
            .collect::<Vec<f32>>();
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let exp_logits_sum = logits.iter().map(|logit| (logit - max).exp()).sum::<f32>();
        let softmax = logits
            .iter()
            .map(|logit| (logit - max).exp() / exp_logits_sum)
            .collect::<Vec<f32>>();
        let next = sample(&softmax);
        generated_txt.push(next);
        context.push(next);
        context.remove(0);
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
fn tokens_to_var(ids: &[usize], shape: &[usize]) -> Var {
    let data = ids.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    Var::new(Tensor::from_vec(data, shape))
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
