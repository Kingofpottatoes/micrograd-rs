use crate::{ops::Op};
use mg_tensor::Tensor;

pub struct MatMul;

impl Op for MatMul {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].matmul(inputs[1])
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        let da = grad_out.matmul(&inputs[1].transpose());
        let db = inputs[0].transpose().matmul(grad_out);
        vec![da, db]
    }
}

pub struct AddRow;

impl Op for AddRow {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 2);
        inputs[0].add_row(inputs[1])
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 2);
        vec![grad_out.clone(), grad_out.sum_rows()]
    }
}
