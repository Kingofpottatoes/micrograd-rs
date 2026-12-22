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
        let grad_out_data = grad_out.data();
        for (i, &winner) in indices.iter().enumerate() {
            grad[winner] += grad_out_data[i];
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}

pub struct AvgPool2d {
    pub p: usize,
}
impl Op for AvgPool2d {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        assert_eq!(data.len(), 1);
        data[0].avg_pool2d(self.p)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let mut grad = vec![0.0; inputs[0].data().len()];
        let [n, c, h, w] = inputs[0].shape()[..] else {
            panic!(
                "avg_pool2d: expected [N, C, H, W], got {:?}",
                inputs[0].shape()
            );
        };
        let out_h = h / self.p;
        let out_w = w / self.p;
        let grad_out_data = grad_out.data();
        for image in 0..n {
            for channel in 0..c {
                for out_row in 0..out_h {
                    for out_col in 0..out_w {
                        for dr in 0..self.p {
                            for dc in 0..self.p {
                                let row = out_row * self.p + dr;
                                let col = out_col * self.p + dc;
                                let flattened_index = ((image * c + channel) * h + row) * w + col;
                                let out_index =
                                    ((image * c + channel) * out_h + out_row) * out_w + out_col;
                                grad[flattened_index] +=
                                    grad_out_data[out_index] / (self.p * self.p) as f32
                            }
                        }
                    }
                }
            }
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}

pub struct Pad2d {
    pub p: usize,
}
impl Op for Pad2d {
    fn forward(&self, data: &[&Tensor]) -> Tensor {
        assert_eq!(data.len(), 1);
        data[0].pad2d(self.p)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        assert_eq!(inputs.len(), 1);
        let [n, c, h, w] = inputs[0].shape()[..] else {
            panic!("pad2d: expected [N, C, H, W], got {:?}", inputs[0].shape());
        };
        let mut grad = vec![0.0; inputs[0].data().len()];
        let grad_out_data = grad_out.data();
        for image in 0..n {
            for channel in 0..c {
                for row in 0..h {
                    for col in 0..w {
                        let input = ((image * c + channel) * h + row) * w + col;
                        let output = ((image * c + channel) * (h + 2 * self.p) + row + self.p)
                            * (w + 2 * self.p)
                            + col
                            + self.p;
                        grad[input] = grad_out_data[output];
                    }
                }
            }
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}

pub struct Concat;

impl Op for Concat {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert!(!inputs.is_empty());
        let contiguous_inputs = inputs
            .iter()
            .map(|&t| t.contiguous())
            .collect::<Vec<Tensor>>();
        let widths = inputs
            .iter()
            .map(|&t| *t.shape().last().unwrap())
            .collect::<Vec<usize>>();
        let n_rows = contiguous_inputs[0].data().len() / widths[0];
        let mut output = Vec::new();
        for r in 0..n_rows {
            for (t, &w) in contiguous_inputs.iter().zip(widths.iter()) {
                output.extend_from_slice(&t.data()[r * w..(r + 1) * w]);
            }
        }
        let mut shape = inputs[0].shape().to_vec();
        *shape.last_mut().unwrap() = widths.iter().sum();
        Tensor::from_vec(output, shape)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        let grad_out = grad_out.contiguous();
        let widths = inputs
            .iter()
            .map(|&t| *t.shape().last().unwrap())
            .collect::<Vec<usize>>();
        let widths_sum = widths.iter().sum::<usize>();
        let n_rows = grad_out.data().len() / widths_sum;
        let mut offset = 0;
        let mut grad = Vec::new();
        for (&input, &w) in inputs.iter().zip(widths.iter()) {
            let mut input_grad = Vec::new();
            for r in 0..n_rows {
                input_grad.extend_from_slice(
                    &grad_out.data()[(r * widths_sum + offset)..(r * widths_sum + offset + w)],
                );
            }
            grad.push(Tensor::from_vec(input_grad, input.shape()));
            offset += w;
        }
        grad
    }
}

pub struct Embedding {
    pub ids: Vec<usize>,
}

impl Op for Embedding {
    fn forward(&self, inputs: &[&Tensor]) -> Tensor {
        assert_eq!(inputs.len(), 1);
        Tensor::select_rows(inputs[0], &self.ids)
    }
    fn backward(&self, inputs: &[&Tensor], grad_out: &Tensor, _output: &Tensor) -> Vec<Tensor> {
        let mut grad = vec![0.0; inputs[0].shape().iter().product()];
        let grad_out = grad_out.contiguous();
        let width = inputs[0].shape()[1];
        for (i, &token) in self.ids.iter().enumerate() {
            for j in 0..width {
                grad[token * width + j] += grad_out.data()[i * width + j];
            }
        }
        vec![Tensor::from_vec(grad, inputs[0].shape())]
    }
}
