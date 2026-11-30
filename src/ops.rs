use crate::tensor::Tensor;

pub mod activation;
pub mod elementwise;
pub mod loss;
pub mod mat;
pub mod reduce;

pub trait Op {
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor>;
    fn forward(&self, data: &[&Tensor]) -> Tensor;
}
