use mg_tensor::Tensor;
use mg_autograd::Var;
use crate::io::safetensors;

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
}

pub struct Linear {
    w: Var,
    b: Var,
}

impl Linear {
    pub fn new(n_inputs: usize, n_outputs: usize) -> Linear {
        let limit = (6.0 / n_inputs as f32).sqrt();
        let w = Var::new(Tensor::rand(vec![n_inputs, n_outputs]).scale(limit));
        let b = Var::new(Tensor::fill(vec![1, n_outputs], 0.0));
        Linear { w, b }
    }
}

impl Module for Linear {
    fn forward(&self, x: &Var) -> Var {
        x.matmul(&self.w).add_row(&self.b)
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
}
