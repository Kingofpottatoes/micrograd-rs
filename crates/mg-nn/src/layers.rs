use crate::io::safetensors;
use mg_autograd::Var;
use mg_tensor::Tensor;
use std::cell::Cell;

#[derive(Clone, Copy, Debug)]
pub enum Init {
    He,
    Xavier,
}

impl Init {
    fn limit(&self, n_in: usize, n_out: usize) -> f32 {
        match self {
            Init::He => (6.0 / n_in as f32).sqrt(),
            Init::Xavier => (6.0 / (n_in + n_out) as f32).sqrt(),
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

pub struct Linear {
    w: Var,
    b: Var,
}

impl Linear {
    pub fn new(n_inputs: usize, n_outputs: usize) -> Linear {
        Linear::with_init(n_inputs, n_outputs, Init::He)
    }
    pub fn with_init(n_inputs: usize, n_outputs: usize, init: Init) -> Linear {
        let limit = init.limit(n_inputs, n_outputs);
        let w = Var::new(Tensor::rand(vec![n_inputs, n_outputs]).scale(limit));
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
}
impl Conv2d {
    pub fn stride(mut self, stride: usize) -> Conv2d {
        self.stride = stride;
        self
    }
    pub fn new(c_in: usize, c_out: usize, k: usize) -> Conv2d {
        Conv2d::with_init(c_in, c_out, k, Init::He)
    }
    pub fn with_init(c_in: usize, c_out: usize, k: usize, init: Init) -> Conv2d {
        let fan_in = c_in * k * k;
        let fan_out = c_out * k * k;
        let limits = init.limit(fan_in, fan_out);
        let w = Var::new(Tensor::rand([c_in * k * k, c_out]).scale(limits));
        let b = Var::new(Tensor::fill([1, c_out], 0.0));
        Conv2d {
            w,
            b,
            k,
            c_out,
            stride: 1,
        }
    }
}

impl Module for Conv2d {
    fn forward(&self, x: &Var) -> Var {
        let [n, _, height, width] = x.data().shape()[..] else {
            panic!("Conv2D: expected [N, C, H, W], got …")
        };
        let out_h = (height - self.k) / self.stride + 1;
        let out_w = (width - self.k) / self.stride + 1;
        x.im2col(self.k, self.stride)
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
