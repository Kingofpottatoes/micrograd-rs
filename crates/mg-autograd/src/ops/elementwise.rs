use crate::ops::Op;
use mg_tensor::Tensor;

pub struct Add;
impl Op for Add {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].add(inputs[1])
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        vec![
            grad_out.sum_to_shape(inputs[0].shape()),
            grad_out.sum_to_shape(inputs[1].shape()),
        ]
    }
}

pub struct Sub;

impl Op for Sub {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].add(&inputs[1].scale(-1.0))
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        vec![
            grad_out.sum_to_shape(inputs[0].shape()),
            grad_out.scale(-1.0).sum_to_shape(inputs[1].shape()),
        ]
    }
}

pub struct MulElem;

impl Op for MulElem {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].mul_elem(inputs[1])
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        vec![
            grad_out.mul_elem(inputs[1]).sum_to_shape(inputs[0].shape()),
            grad_out.mul_elem(inputs[0]).sum_to_shape(inputs[1].shape()),
        ]
    }
}

pub struct Scale(pub f32);

impl Op for Scale {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].scale(self.0)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.scale(self.0)]
    }
}

pub struct Log;

impl Op for Log {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| x.ln())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.div_elem(inputs[0])]
    }
}
pub struct Pow {
    pub exponent: f32,
}

impl Op for Pow {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].map(|x| x.powf(self.exponent))
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&inputs[0].map(|v| self.exponent * v.powf(self.exponent - 1.0)))]
    }
}

pub struct Dropout {
    pub mask: Tensor,
}

impl Op for Dropout {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].mul_elem(&self.mask)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        vec![grad_out.mul_elem(&self.mask)]
    }
}
