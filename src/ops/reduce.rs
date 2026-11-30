use crate::{ops::Op, tensor::Tensor};

pub struct Sum;

impl Op for Sum {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        Tensor::fill(vec![1, 1], inputs[0].sum())
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let g = grad_out.get(vec![0, 0]);
        vec![Tensor::fill(inputs[0].shape(), g)]
    }
}

pub struct Mean;

impl Op for Mean {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        Tensor::fill(
            vec![1, 1],
            inputs[0].sum() / (inputs[0].rows() as f32 * inputs[0].cols() as f32),
        )
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let n = (inputs[0].data().len()) as f32;
        let g = grad_out.get(vec![0, 0]);
        let contribution = Tensor::fill(inputs[0].shape(), g / n);
        vec![contribution]
    }
}
