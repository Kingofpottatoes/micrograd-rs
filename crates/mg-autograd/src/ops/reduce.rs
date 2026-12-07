use crate::ops::Op;
use mg_tensor::Tensor;

pub struct Sum;

impl Op for Sum {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        Tensor::fill([1, 1], inputs[0].sum())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let g = grad_out.get([0, 0]);
        vec![Tensor::fill(inputs[0].shape(), g)]
    }
}

pub struct Mean;

impl Op for Mean {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        Tensor::fill([1, 1], inputs[0].sum() / (inputs[0].data().len()) as f32)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let n = (inputs[0].data().len()) as f32;
        let g = grad_out.get([0, 0]);
        let contribution = Tensor::fill(inputs[0].shape(), g / n);
        vec![contribution]
    }
}

pub struct SumAxis {
    pub axis: usize,
}
impl Op for SumAxis {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        inputs[0].sum_axis(self.axis)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let outer = inputs[0].shape()[0..self.axis].iter().product::<usize>();
        let size = inputs[0].shape()[self.axis];
        let inner = inputs[0].shape()[self.axis + 1..].iter().product::<usize>();
        let n = inputs[0].shape().iter().product::<usize>();
        let mut grad = vec![0.0; n];
        let grad_out_data = grad_out.data();
        for o in 0..outer {
            for i in 0..inner {
                for k in 0..size {
                    grad[(o * size + k) * inner + i] = grad_out_data[o * inner + i]
                }
            }
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}
