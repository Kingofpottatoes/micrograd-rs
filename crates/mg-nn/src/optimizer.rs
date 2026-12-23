use std::f32::consts::PI;

use mg_autograd::Var;
use mg_tensor::Tensor;

pub trait Optimizer {
    fn zero_grad(&self);
    fn step(&mut self);
}

pub struct Sgd {
    param_list: Vec<Var>,
    lr: f32,
}
impl Sgd {
    pub fn new(param_list: Vec<Var>, lr: f32) -> Sgd {
        Sgd { param_list, lr }
    }
}
impl Optimizer for Sgd {
    fn zero_grad(&self) {
        for p in self.param_list.iter() {
            p.set_grad(0.0);
        }
    }
    fn step(&mut self) {
        for p in self.param_list.iter() {
            let delta = p.grad().scale(self.lr);
            p.apply_delta(&delta);
        }
    }
}

pub struct Adam {
    param_list: Vec<Var>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    t: usize,
    weight_decay: f32,
}

impl Adam {
    pub fn new(param_list: Vec<Var>, lr: f32) -> Adam {
        let mut m = Vec::new();
        let mut v = Vec::new();
        for p in param_list.iter() {
            m.push(Tensor::fill(p.data().shape(), 0.0));
            v.push(Tensor::fill(p.data().shape(), 0.0));
        }
        Adam {
            param_list,
            m,
            v,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            weight_decay: 0.0,
        }
    }
    pub fn weight_decay(mut self, weight_decay: f32) -> Adam {
        self.weight_decay = weight_decay;
        self
    }
    pub fn lr(mut self, lr: f32) -> Adam {
        self.lr = lr;
        self
    }
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    pub fn beta1(mut self, beta1: f32) -> Adam {
        self.beta1 = beta1;
        self
    }
    pub fn beta2(mut self, beta2: f32) -> Adam {
        self.beta2 = beta2;
        self
    }
    pub fn eps(mut self, eps: f32) -> Adam {
        self.eps = eps;
        self
    }
}

impl Optimizer for Adam {
    fn zero_grad(&self) {
        for p in self.param_list.iter() {
            p.set_grad(0.0);
        }
    }
    fn step(&mut self) {
        self.t += 1;
        for i in 0..self.param_list.len() {
            {
                //auto drop of grad, to avoid apply delta borrow conflict
                let grad = self.param_list[i].grad();
                self.m[i] = (self.m[i].scale(self.beta1)).add(&grad.scale(1.0 - self.beta1));
                self.v[i] = (self.v[i].scale(self.beta2))
                    .add(&grad.mul_elem(&grad.scale(1.0 - self.beta2)));
            }
            let mu = self.m[i].scale(1.0 / (1.0 - self.beta1.powi(self.t as i32)));
            let vu = self.v[i].scale(1.0 / (1.0 - self.beta2.powi(self.t as i32)));
            let mut delta = mu.div_elem(&vu.map(|x| x.sqrt() + self.eps)).scale(self.lr);
            if self.weight_decay > 0.0 && self.param_list[i].data().ndim() >= 2 {
                delta = delta.add(&self.param_list[i].data().scale(self.lr * self.weight_decay))
            }
            self.param_list[i].apply_delta(&delta);
        }
    }
}

pub fn cosine_lr(
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    max_lr: f32,
    min_lr: f32,
) -> f32 {
    if step < warmup_steps {
        return max_lr * ((step + 1) / warmup_steps) as f32;
    }
    let progress = ((step - warmup_steps) / (total_steps - warmup_steps)) as f32;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (PI * progress).cos())
}
