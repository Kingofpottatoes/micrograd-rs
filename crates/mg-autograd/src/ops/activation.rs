use crate::ops::Op;
use mg_tensor::Tensor;

pub struct Tanh;
impl Op for Tanh {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| x.tanh())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&output.map(|y| 1.0 - y * y))]
    }
}
pub struct Sin;
impl Op for Sin {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| x.sin())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&inputs[0].map(|x| x.cos()))]
    }
}

pub struct Sigmoid;
impl Op for Sigmoid {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| 1.0 / (1.0 + (-x).exp()))
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&output.map(|y| y * (1.0 - y)))]
    }
}

pub struct Relu;
impl Op for Relu {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| x.max(0.0))
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&output.map(|y| if y > 0.0 { 1.0 } else { 0.0 }))]
    }
}
pub struct LeakyRelu {
    pub slope: f32,
}
impl Op for LeakyRelu {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| if x > 0.0 { x } else { x * self.slope })
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&output.map(|y| if y > 0.0 { 1.0 } else { self.slope }))]
    }
}

pub struct Softmax;

impl Op for Softmax {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].softmax_rows()
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let grad_out = grad_out.contiguous();
        let output = output.contiguous();
        let size = *output.shape().last().unwrap();
        let mut grad_in = Vec::with_capacity(output.data().len());
        for (g, s) in grad_out.data().chunks(size).zip(output.data().chunks(size)) {
            let dot = g.iter().zip(s.iter()).map(|(gi, si)| gi * si).sum::<f32>();
            grad_in.extend(g.iter().zip(s.iter()).map(|(gj, sj)| sj * (gj - dot)));
        }
        let grad = Tensor::from_vec(grad_in, output.shape().to_vec());
        vec![grad]
    }
}
