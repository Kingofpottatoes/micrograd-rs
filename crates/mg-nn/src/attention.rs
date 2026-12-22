use mg_autograd::Var;
use mg_tensor::Tensor;

use crate::{Linear, Module};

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
