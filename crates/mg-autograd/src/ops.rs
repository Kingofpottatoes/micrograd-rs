use mg_tensor::Tensor;

pub mod activation;
pub mod elementwise;
pub mod loss;
pub mod mat;
pub mod reduce;

pub trait Op {
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, output: &Tensor) -> Vec<Tensor>;
    fn forward(&self, inputs: &[&Tensor]) -> Tensor;
    fn name(&self) -> &'static str {
        let op_full_name = std::any::type_name::<Self>();
        op_full_name.rsplit("::").next().unwrap_or(op_full_name)
    }
}
