use crate::Module;
use mg_autograd::{Var, no_grad};
use mg_tensor::Tensor;

pub fn extract_windows(data: &Tensor, size: usize, stride: usize) -> (Tensor, usize, usize) {
    assert!(
        data.shape()[0] == 1 && data.shape()[1] == 1,
        "extract_windows: expected [1, 1, H, W], got {:?}",
        data.shape()
    );
    let t = data.im2col(size, stride);
    let shape = t.shape();
    let n_window = shape[0];
    let rows = (data.shape()[2] - size) / stride + 1;
    let cols = (data.shape()[3] - size) / stride + 1;
    (t.reshape([n_window, 1, size, size]), rows, cols)
}
pub fn scan(
    model: &dyn Module,
    image: &Tensor,
    size: usize,
    stride: usize,
    class: usize,
) -> Tensor {
    let (windows, rows, cols) = extract_windows(image, size, stride);
    let n_windows = windows.shape()[0];
    let mut scores = Vec::new();
    for start in (0..n_windows).step_by(1000) {
        let end = (start + 1000).min(n_windows);
        let batch_idx: Vec<usize> = (start..end).collect();
        let batch = windows.select_rows(&batch_idx);
        let output = no_grad(|| model.forward(&Var::new(batch)));
        let probs = output.data().softmax_rows();
        for r in 0..(end - start) {
            scores.push(probs.get([r, class]));
        }
    }
    Tensor::from_vec(scores, [rows, cols])
}
