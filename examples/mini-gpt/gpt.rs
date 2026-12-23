use mg_autograd::{Var, no_grad};
use mg_nn::{LayerNorm, Linear, Module, attention::Block, prefixed};
use mg_tensor::{Tensor, with_rng};
use rand::RngExt;

pub struct Gpt {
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
        let tok_emb = Var::new(Tensor::randn([vocab_size, n_embd]).scale(0.02));
        let pos_emb = Var::new(Tensor::randn([block_size, n_embd]).scale(0.02));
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
    pub fn block_size(&self) -> usize {
        self.block_size
    }
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}
impl Module for Gpt {
    fn forward(&self, x: &Var) -> Var {
        let seq_len = x.data().shape()[1];
        assert!(
            seq_len <= self.block_size(),
            "sequence longer than block_size"
        );
        let batch_size = x.data().shape()[0];
        let ids = x
            .data()
            .data()
            .iter()
            .map(|&v| v as usize)
            .collect::<Vec<usize>>();
        let tok = self.tok_emb.embedding(&ids);
        let tok_3d = tok.reshape(&[batch_size, seq_len, self.n_embd]);
        let position_ids = (0..seq_len).collect::<Vec<usize>>();
        let pos = self.pos_emb.embedding(&position_ids);
        let mut h = tok_3d.add(&pos);
        for block in self.blocks.iter() {
            h = block.forward(&h);
        }
        h = self.ln_f.forward(&h);
        let logits = self.lm_head.forward(&h);
        logits.reshape(&[batch_size * seq_len, self.vocab_size])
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

#[allow(dead_code)]
pub fn get_batch(
    tokens: &[usize],
    block_size: usize,
    batch_size: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut x = Vec::with_capacity(batch_size * block_size);
    let mut y = Vec::with_capacity(batch_size * block_size);
    for _ in 0..batch_size {
        let start = with_rng(|rng| rng.random_range(0..tokens.len() - block_size));
        x.extend_from_slice(&tokens[start..start + block_size]);
        y.extend_from_slice(&tokens[(start + 1)..(start + block_size + 1)]);
    }
    (x, y)
}
pub fn tokens_to_var(ids: &[usize], shape: &[usize]) -> Var {
    let data = ids.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    Var::new(Tensor::from_vec(data, shape))
}
pub fn sample(probs: &[f32]) -> usize {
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
pub fn generate(
    model: &Gpt,
    start: &[usize],
    n_tokens: usize,
    temperature: f32,
    top_p: f32,
) -> Vec<usize> {
    assert!(!start.is_empty(), "model need context");
    assert!(temperature > 0.0, "temperature should be positive");
    assert!(
        top_p > 0.0 && top_p <= 1.0,
        "top p should be between 0 and 1"
    );
    let mut context = start[start.len().saturating_sub(model.block_size)..].to_vec();
    let mut generated_txt = Vec::new();
    for _ in 0..n_tokens {
        let logits = no_grad(|| model.forward(&tokens_to_var(&context, &[1, context.len()])));
        let logits = (0..model.vocab_size())
            .map(|j| logits.data().get([context.len() - 1, j]) / temperature)
            .collect::<Vec<f32>>();
        let max = logits.iter().copied().fold(f32::MIN, f32::max);
        let exp_logits_sum = logits.iter().map(|logit| (logit - max).exp()).sum::<f32>();
        let softmax = logits
            .iter()
            .map(|logit| (logit - max).exp() / exp_logits_sum)
            .collect::<Vec<f32>>();
        let mut sorted_ids = (0..model.vocab_size).collect::<Vec<usize>>();
        sorted_ids.sort_by(|&a, &b| softmax[b].total_cmp(&softmax[a]));
        let mut cumul_prob = 0.0;
        let mut n_kept = 0;
        for &id in sorted_ids.iter() {
            if cumul_prob >= top_p {
                break;
            }
            cumul_prob += softmax[id];
            n_kept += 1
        }
        let kept_ids = &sorted_ids[..n_kept];
        let kept_probs = kept_ids
            .iter()
            .map(|&v| softmax[v] / cumul_prob)
            .collect::<Vec<f32>>();
        let next = kept_ids[sample(&kept_probs)];
        generated_txt.push(next);
        context.push(next);
        if context.len() > model.block_size {
            context.remove(0);
        }
    }
    generated_txt
}
