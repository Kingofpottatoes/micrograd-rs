use mg_tensor::Tensor;

pub fn extract_window(data: &Tensor, strides: usize) -> Tensor {
    data.im2col(32, strides)
}
