use crate::ops::Op;
use mg_tensor::Tensor;

pub struct MatMul;

impl Op for MatMul {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].matmul(inputs[1])
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        let da = (grad_out.matmul(&inputs[1].transpose())).sum_to_shape(inputs[0].shape());
        let db = (inputs[0].transpose().matmul(grad_out)).sum_to_shape(inputs[1].shape());
        vec![da, db]
    }
}

pub struct Permute {
    pub axis: Vec<usize>,
}
impl Op for Permute {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        assert_eq!(data.len(), 1);
        data[0].permute(&self.axis)
    }
    fn backward(&self, _inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        let mut inv = vec![0; self.axis.len()];
        for (i, &a) in self.axis.iter().enumerate() {
            inv[a] = i;
        }
        vec![grad_out.permute(&inv)]
    }
}

pub struct Im2Col {
    pub k: usize,
    pub stride: usize,
}
impl Op for Im2Col {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        assert_eq!(data.len(), 1);
        data[0].im2col(self.k, self.stride)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        vec![grad_out.col2im(inputs[0].shape(), self.k, self.stride)]
    }
}

pub struct Reshape {
    pub shape: Vec<usize>,
}

impl Op for Reshape {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        data[0].clone().reshape(self.shape.clone())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        vec![grad_out.clone().reshape(inputs[0].shape())]
    }
}

pub struct MaxPool2d {
    pub p: usize,
}
impl Op for MaxPool2d {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        assert_eq!(data.len(), 1);
        data[0].max_pool2d_with_indices(self.p).0
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let (_, indices) = inputs[0].max_pool2d_with_indices(self.p);
        let mut grad = vec![0.0; inputs[0].data().len()];
        for (i, &winner) in indices.iter().enumerate() {
            grad[winner] += grad_out.data()[i];
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}
