use mg_autograd::Var;
use mg_tensor::Tensor;

use crate::{Dropout, LayerNorm, Linear, Module, Relu, Sequential, prefixed};

pub struct Head {
    query: Linear,
    key: Linear,
    value: Linear,
    head_size: usize,
}
impl Head {
    pub fn new(n_embd: usize, head_size: usize) -> Head {
        let query = Linear::new(n_embd, head_size);
        let key = Linear::new(n_embd, head_size);
        let value = Linear::new(n_embd, head_size);
        Head {
            query,
            key,
            value,
            head_size,
        }
    }
}

impl Module for Head {
    fn forward(&self, x: &Var) -> Var {
        let q = self.query.forward(x);
        let k = self.key.forward(x);
        let v = self.value.forward(x);
        let kt = k.permute(&[0, 2, 1]);
        let mut scores = q.matmul(&kt);
        let t = scores.data().shape()[2];
        scores = scores.scale(1.0 / (self.head_size as f32).sqrt());
        scores = scores.add(&Var::new(causal_mask(t)));
        scores = scores.softmax_rows();
        scores.matmul(&v)
    }
    fn parameters(&self) -> Vec<Var> {
        let mut parameter = Vec::new();
        parameter.extend(self.query.parameters());
        parameter.extend(self.key.parameters());
        parameter.extend(self.value.parameters());
        parameter
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = Vec::new();
        parameters.extend(prefixed("query", &self.query));
        parameters.extend(prefixed("key", &self.key));
        parameters.extend(prefixed("value", &self.value));
        parameters
    }
}

pub fn causal_mask(size: usize) -> Tensor {
    let mut t = Tensor::fill([size, size], 0.0);
    for i in 0..size {
        for j in 0..size {
            if j > i {
                t.set([i, j], f32::NEG_INFINITY);
            }
        }
    }
    t
}

pub struct MultiHead {
    heads: Vec<Head>,
    proj: Linear,
}
impl MultiHead {
    pub fn new(n_embd: usize, n_head: usize) -> MultiHead {
        assert_eq!(n_embd % n_head, 0, "n_embd should be divisible by n_head");
        let mut heads = Vec::with_capacity(n_head);
        let head_size = n_embd / n_head;
        for _ in 0..n_head {
            heads.push(Head::new(n_embd, head_size));
        }
        let proj = Linear::new(n_embd, n_embd);
        MultiHead { heads, proj }
    }
}
impl Module for MultiHead {
    fn forward(&self, x: &Var) -> Var {
        let outputs = self
            .heads
            .iter()
            .map(|h| h.forward(x))
            .collect::<Vec<Var>>();
        let refs = outputs.iter().collect::<Vec<&Var>>();
        self.proj.forward(&Var::concat(&refs))
    }
    fn parameters(&self) -> Vec<Var> {
        let mut params = Vec::new();
        for h in self.heads.iter() {
            params.extend_from_slice(&h.parameters());
        }
        params.extend(self.proj.parameters());
        params
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = Vec::new();
        for (i, head) in self.heads.iter().enumerate() {
            parameters.extend(prefixed(&i.to_string(), head));
        }
        parameters.extend(prefixed("proj", &self.proj));
        parameters
    }
}

pub struct Block {
    attention: MultiHead,
    ffwd: Sequential,
    attn_dropout: Dropout,
    ln1: LayerNorm,
    ln2: LayerNorm,
}

impl Block {
    pub fn new(n_embd: usize, n_head: usize, dropout: f32) -> Block {
        let attention = MultiHead::new(n_embd, n_head);
        let ffwd = Sequential::new(vec![
            Box::new(Linear::new(n_embd, 4 * n_embd)),
            Box::new(Relu),
            Box::new(Linear::new(4 * n_embd, n_embd)),
            Box::new(Dropout::new(dropout)),
        ]);
        let ln1 = LayerNorm::new(n_embd);
        let ln2 = LayerNorm::new(n_embd);
        let attn_dropout = Dropout::new(dropout);
        Block {
            attention,
            ffwd,
            attn_dropout,
            ln1,
            ln2,
        }
    }
}
impl Module for Block {
    fn forward(&self, x: &Var) -> Var {
        let att = self.attention.forward(&self.ln1.forward(x));
        let x1 = x.add(&self.attn_dropout.forward(&att));
        x1.add(&self.ffwd.forward(&self.ln2.forward(&x1)))
    }
    fn parameters(&self) -> Vec<Var> {
        let mut params = Vec::new();
        params.extend(self.attention.parameters());
        params.extend(self.ffwd.parameters());
        params.extend(self.ln1.parameters());
        params.extend(self.ln2.parameters());
        params
    }
    fn train(&self) {
        self.ffwd.train();
        self.attn_dropout.train();
    }
    fn eval(&self) {
        self.ffwd.eval();
        self.attn_dropout.eval();
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = Vec::new();
        parameters.extend(prefixed("attention", &self.attention));
        parameters.extend(prefixed("ffwd", &self.ffwd));
        parameters.extend(prefixed("ln1", &self.ln1));
        parameters.extend(prefixed("ln2", &self.ln2));
        parameters
    }
}
