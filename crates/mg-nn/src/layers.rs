use crate::io::safetensors;
use mg_autograd::Var;
use mg_tensor::Tensor;
use std::cell::Cell;

#[derive(Clone, Copy, Debug)]
pub enum Init {
    He,
    Xavier,
    Normal(f32),
}

impl Init {
    fn weights(&self, shape: [usize; 2], fan_in: usize, fan_out: usize) -> Tensor {
        match self {
            Init::He => Tensor::rand(shape).scale((6.0 / fan_in as f32).sqrt()),
            Init::Xavier => Tensor::rand(shape).scale((6.0 / (fan_in + fan_out) as f32).sqrt()),
            Init::Normal(std) => Tensor::randn(shape).scale(*std),
        }
    }
}
pub trait Module {
    fn forward(&self, x: &Var) -> Var;
    fn parameters(&self) -> Vec<Var>;
    fn named_parameters(&self) -> Vec<(String, Var)> {
        Vec::new()
    }
    fn save(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let params = self.named_parameters();
        let mut datas = Vec::new();
        for (_name, weights) in params.iter() {
            datas.push(weights.data());
        }
        let entries: Vec<(&str, &Tensor)> = params
            .iter()
            .zip(datas.iter())
            .map(|((name, _), r)| (name.as_str(), &**r))
            .collect();
        safetensors::save(path, &entries)
    }
    fn load(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let mut tensors = safetensors::load(path)?;
        for (name, param) in self.named_parameters() {
            let t = tensors
                .remove(&name)
                .ok_or(format!("missing parameter {}", name))?;
            if t.shape() != param.data().shape() {
                return Err(format!(
                    "mismatching shape : {} : {:?},{:?}",
                    name,
                    t.shape(),
                    param.data().shape()
                )
                .into());
            }
            param.set_data(t);
        }
        if !tensors.is_empty() {
            return Err("unable to read those tensors".into());
        }
        Ok(())
    }
    fn train(&self) {}
    fn eval(&self) {}
}

pub fn prefixed(prefix: &str, module: &dyn Module) -> Vec<(String, Var)> {
    module
        .named_parameters()
        .into_iter()
        .map(|(name, param)| (format!("{prefix}.{name}"), param))
        .collect()
}

pub struct Linear {
    w: Var,
    b: Var,
}

impl Linear {
    pub fn new(n_inputs: usize, n_outputs: usize) -> Linear {
        Linear::with_init(n_inputs, n_outputs, Init::He)
    }
    pub fn with_init(n_inputs: usize, n_outputs: usize, init: Init) -> Linear {
        let w = Var::new(init.weights([n_inputs, n_outputs], n_inputs, n_outputs));
        let b = Var::new(Tensor::fill(vec![1, n_outputs], 0.0));
        Linear { w, b }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> Var {
        x.matmul(&self.w).add(&self.b)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![self.w.clone(), self.b.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.w.clone()),
            ("bias".to_string(), self.b.clone()),
        ]
    }
}

pub struct Tanh;
impl Module for Tanh {
    fn forward(&self, x: &Var) -> Var {
        x.tanh()
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}
pub struct Sigmoid;
impl Module for Sigmoid {
    fn forward(&self, x: &Var) -> Var {
        x.sigmoid()
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}
pub struct Relu;
impl Module for Relu {
    fn forward(&self, x: &Var) -> Var {
        x.relu()
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}
pub struct LeakyRelu {
    pub slope: f32,
}
impl LeakyRelu {
    pub fn new(slope: f32) -> LeakyRelu {
        LeakyRelu { slope }
    }
}
impl Module for LeakyRelu {
    fn forward(&self, x: &Var) -> Var {
        x.leaky_relu(self.slope)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}

pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
}

impl Sequential {
    pub fn new(layers: Vec<Box<dyn Module>>) -> Sequential {
        Sequential { layers }
    }
}

impl Module for Sequential {
    fn forward(&self, x: &Var) -> Var {
        let mut out = x.clone();
        for layer in self.layers.iter() {
            out = layer.forward(&out);
        }
        out
    }
    fn parameters(&self) -> Vec<Var> {
        let mut params = Vec::new();
        for layer in self.layers.iter() {
            params.extend(layer.parameters());
        }
        params
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, param) in layer.named_parameters() {
                params.push((format!("{}.{}", i, name), param));
            }
        }
        params
    }
    fn train(&self) {
        for layer in self.layers.iter() {
            layer.train();
        }
    }
    fn eval(&self) {
        for layer in self.layers.iter() {
            layer.eval();
        }
    }
}

pub struct Conv2d {
    w: Var,       //should be in [C_in*k**2,C_out]
    b: Var,       //should be in [1,C_out]
    k: usize,     //kernel size
    c_out: usize, //number of filters
    stride: usize,
    padding: usize,
}
impl Conv2d {
    pub fn stride(mut self, stride: usize) -> Conv2d {
        self.stride = stride;
        self
    }
    pub fn padding(mut self, padding: usize) -> Conv2d {
        self.padding = padding;
        self
    }
    pub fn new(c_in: usize, c_out: usize, k: usize) -> Conv2d {
        Conv2d::with_init(c_in, c_out, k, Init::He)
    }
    pub fn with_init(c_in: usize, c_out: usize, k: usize, init: Init) -> Conv2d {
        let fan_in = c_in * k * k;
        let fan_out = c_out * k * k;
        let w = Var::new(init.weights([c_in * k * k, c_out], fan_in, fan_out));
        let b = Var::new(Tensor::fill([1, c_out], 0.0));
        Conv2d {
            w,
            b,
            k,
            c_out,
            stride: 1,
            padding: 0,
        }
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Var) -> Var {
        let padded = if self.padding > 0 {
            &x.pad2d(self.padding)
        } else {
            x
        };
        let [n, _, height, width] = x.data().shape()[..] else {
            panic!("Conv2D: expected [N, C, H, W], got …")
        };
        let out_h = ((height + 2 * self.padding) - self.k) / self.stride + 1;
        let out_w = ((width + 2 * self.padding) - self.k) / self.stride + 1;
        padded
            .im2col(self.k, self.stride)
            .matmul(&self.w)
            .add(&self.b)
            .reshape(&[n, out_h, out_w, self.c_out])
            .permute(&[0, 3, 1, 2])
    }
    fn parameters(&self) -> Vec<Var> {
        vec![self.w.clone(), self.b.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("weight".to_string(), self.w.clone()),
            ("bias".to_string(), self.b.clone()),
        ]
    }
}

pub struct Flatten;

impl Module for Flatten {
    fn forward(&self, x: &Var) -> Var {
        let n = x.data().shape()[0];
        let rest = x.data().shape()[1..].iter().product::<usize>();
        x.reshape(&[n, rest])
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}

pub struct MaxPool2d {
    p: usize,
}
impl MaxPool2d {
    pub fn new(p: usize) -> MaxPool2d {
        MaxPool2d { p }
    }
}

impl Module for MaxPool2d {
    fn forward(&self, x: &Var) -> Var {
        x.max_pool2d(self.p)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}

pub struct AvgPool2d {
    p: usize,
}
impl AvgPool2d {
    pub fn new(p: usize) -> AvgPool2d {
        AvgPool2d { p }
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Var) -> Var {
        x.avg_pool2d(self.p)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
}

pub struct Dropout {
    p: f32,
    training: Cell<bool>,
}
impl Dropout {
    pub fn new(p: f32) -> Dropout {
        Dropout {
            p,
            training: Cell::new(true),
        }
    }
}

impl Module for Dropout {
    fn forward(&self, x: &Var) -> Var {
        if self.training.get() {
            return x.dropout(self.p);
        }
        x.clone()
    }
    fn parameters(&self) -> Vec<Var> {
        vec![]
    }
    fn train(&self) {
        self.training.set(true)
    }
    fn eval(&self) {
        self.training.set(false)
    }
}

pub struct BatchNorm2d {
    pub gamma: Var,
    pub beta: Var,
    pub eps: f32,
    pub running_mean: Var,
    pub running_var: Var,
    pub momentum: f32,
    pub training: Cell<bool>,
}
impl BatchNorm2d {
    pub fn new(c: usize) -> BatchNorm2d {
        BatchNorm2d {
            gamma: Var::new(Tensor::fill([1, c, 1, 1], 1.0)),
            beta: Var::new(Tensor::fill([1, c, 1, 1], 0.0)),
            eps: 1e-5,
            running_mean: Var::new(Tensor::fill([1, c, 1, 1], 0.0)),
            running_var: Var::new(Tensor::fill([1, c, 1, 1], 1.0)),
            momentum: 0.1,
            training: Cell::new(true),
        }
    }
}
impl Module for BatchNorm2d {
    fn forward(&self, x: &Var) -> Var {
        let (mean, var) = if self.training.get() {
            let mean = x.mean_axis(0).mean_axis(2).mean_axis(3);
            let centered = x.sub(&mean);
            let var = centered.pow(2.0).mean_axis(0).mean_axis(2).mean_axis(3);
            let new_running_mean = self
                .running_mean
                .data()
                .scale(1.0 - self.momentum)
                .add(&mean.data().scale(self.momentum));
            self.running_mean.set_data(new_running_mean);
            let new_running_var = self
                .running_var
                .data()
                .scale(1.0 - self.momentum)
                .add(&var.data().scale(self.momentum));
            self.running_var.set_data(new_running_var);
            (mean, var)
        } else {
            (
                Var::new(self.running_mean.data().clone()),
                Var::new(self.running_var.data().clone()),
            ) //create a new var to avoid grad if tere ever is a backward in eval mode
        };
        let centered = x.sub(&mean);
        let inv_std = var
            .add(&Var::new(Tensor::fill(var.data().shape(), self.eps)))
            .pow(-0.5);
        inv_std
            .mul_elem(&centered)
            .mul_elem(&self.gamma)
            .add(&self.beta)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("gamma".to_string(), self.gamma.clone()),
            ("beta".to_string(), self.beta.clone()),
            ("running_mean".to_string(), self.running_mean.clone()),
            ("running_var".to_string(), self.running_var.clone()),
        ]
    }
    fn eval(&self) {
        self.training.set(false);
    }
    fn train(&self) {
        self.training.set(true);
    }
}

pub struct LayerNorm {
    gamma: Var,
    beta: Var,
}

impl LayerNorm {
    pub fn new(n_embd: usize) -> LayerNorm {
        let gamma = Var::new(Tensor::fill([n_embd], 1.0));
        let beta = Var::new(Tensor::fill([n_embd], 0.0));
        LayerNorm { gamma, beta }
    }
}
impl Module for LayerNorm {
    fn forward(&self, x: &Var) -> Var {
        let last = x.data().shape().len() - 1;
        let mean = x.mean_axis(last);
        let centered = x.sub(&mean);
        let var = centered.mul_elem(&centered).mean_axis(last);
        let ratio = var.add(&Var::new(Tensor::fill([1], 1e-5))).pow(-0.5);
        let normalized = centered.mul_elem(&ratio);
        normalized.mul_elem(&self.gamma).add(&self.beta)
    }
    fn parameters(&self) -> Vec<Var> {
        vec![self.gamma.clone(), self.beta.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("gamma".to_string(), self.gamma.clone()),
            ("beta".to_string(), self.beta.clone()),
        ]
    }
}
