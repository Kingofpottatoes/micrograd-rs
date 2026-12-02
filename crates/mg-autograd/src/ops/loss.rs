use crate::ops::Op;
use mg_tensor::Tensor;

pub struct CrossEntropy;

impl Op for CrossEntropy {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        let n = (inputs[0].data().len() / *inputs[0].shape().last().unwrap()) as f32;
        let sum = inputs[1].mul_elem(&inputs[0].log_softmax_rows()).sum();
        let loss = -sum / n;
        Tensor::fill([1, 1], loss)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        let g = grad_out.get([0, 0]);
        let n = (inputs[0].data().len() / *inputs[0].shape().last().unwrap()) as f32;
        let probs = inputs[0].softmax_rows();
        let grad_logits = probs.add(&inputs[1].scale(-1.0)).scale(g / n);
        let grad_target = inputs[0].log_softmax_rows().scale(-g / n);
        vec![grad_logits, grad_target]
    }
}
