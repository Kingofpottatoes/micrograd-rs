//! Mathematics computation of N-dim f32 Tensors.
//!
//! This crate is the lowest level of the library, pure math.
//!
//! # How it works
//!
//! A [`Tensor`] is composed of:
//!
//! - its **data**, a flat `Vec<f32>`, in row-major order
//! - its **shape** to reconstruct how data is organized
//!
//! No gradients here, see `mg-autograd` for that

use rand::{RngExt, SeedableRng, rngs::StdRng};
use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static GLOBAL_RNG: RefCell<StdRng> =  RefCell::new(StdRng::from_rng(&mut rand::rng())) ;
}
pub fn manual_seed(seed: u64) {
    let rng = StdRng::seed_from_u64(seed);
    GLOBAL_RNG.set(rng);
}
pub fn with_rng<R>(f: impl FnOnce(&mut StdRng) -> R) -> R {
    GLOBAL_RNG.with_borrow_mut(f)
}
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Rc<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

impl Tensor {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn strides(&self, dim: usize) -> usize {
        self.strides[dim]
    }
    pub fn contiguous_stride(shape: &[usize]) -> Vec<usize> {
        let strides: Vec<usize> = (0..shape.len())
            .map(|d| shape[d + 1..].iter().product())
            .collect();
        strides
    }
    pub fn is_contiguous(&self) -> bool {
        self.strides == Tensor::contiguous_stride(&self.shape)
    }
    pub fn contiguous(&self) -> Tensor {
        if self.is_contiguous() {
            return self.clone();
        }
        let n = self.shape.iter().product::<usize>();
        let mut out = Vec::with_capacity(n);
        let mut coords = vec![0; self.ndim()];
        let mut idx = 0;
        for _ in 0..n {
            out.push(self.data[idx]);
            for d in (0..self.ndim()).rev() {
                coords[d] += 1;
                idx += self.strides[d];
                if coords[d] < self.shape[d] {
                    break;
                }
                coords[d] = 0;
                idx -= self.strides[d] * self.shape[d];
            }
        }
        Tensor::from_vec(out, self.shape.clone())
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn reshape(self, new_shape: impl Into<Vec<usize>>) -> Tensor {
        let new_shape = new_shape.into();
        assert_eq!(
            self.shape.iter().product::<usize>(),
            new_shape.iter().product::<usize>(),
            "reshape: cannot reshape {:?} into {:?}",
            self.shape,
            new_shape
        );
        let strides = Tensor::contiguous_stride(&new_shape);
        if self.is_contiguous() {
            Tensor {
                data: self.data,
                shape: new_shape,
                strides,
            }
        } else {
            //watch how thats beautiful :D
            //(not like the 6 nested for loops)
            self.contiguous().reshape(new_shape)
        }
    }
    pub fn fill(shape: impl Into<Vec<usize>>, value: f32) -> Tensor {
        let shape = shape.into();
        Tensor::from_vec(vec![value; shape.iter().product()], shape)
    }
    pub fn from_vec(data: Vec<f32>, shape: impl Into<Vec<usize>>) -> Tensor {
        let shape = shape.into();
        assert_eq!(
            data.len(),
            shape.iter().product::<usize>(),
            "from_vec: {} values cannot fill shape {:?}",
            data.len(),
            shape
        );
        let strides = Tensor::contiguous_stride(&shape);
        Tensor {
            data: Rc::new(data),
            shape,
            strides,
        }
    }
    pub fn identity(size: usize) -> Tensor {
        let mut identity_vec = Vec::new();
        for i in 0..size {
            for j in 0..size {
                if i == j {
                    identity_vec.push(1.0);
                } else {
                    identity_vec.push(0.0);
                }
            }
        }
        Tensor::from_vec(identity_vec, vec![size, size])
    }
    pub fn rand(shape: impl Into<Vec<usize>>) -> Tensor {
        let shape = shape.into();
        let data = with_rng(|rng| {
            let mut data = Vec::new();
            for _ in 0..shape.iter().product() {
                data.push(rng.random_range(-1.0..1.0));
            }
            data
        });
        Tensor::from_vec(data, shape)
    }
    pub fn flat_index(&self, indices: impl AsRef<[usize]>) -> usize {
        let indices = indices.as_ref();
        let mut flattened_indice = 0;
        assert_eq!(
            indices.len(),
            self.ndim(),
            "expected {} indices for shape {:?}, got {}",
            self.ndim(),
            self.shape,
            indices.len()
        );
        for (dim, (&idx, &size)) in indices.iter().zip(self.shape.iter()).enumerate() {
            assert!(idx < size, "index out of bound on dim : {dim}");
            flattened_indice += idx * self.strides(dim);
        }
        flattened_indice
    }
    pub fn get(&self, indices: impl AsRef<[usize]>) -> f32 {
        let indices = indices.as_ref();
        let flattened_indice = self.flat_index(indices);
        self.data[flattened_indice]
    }
    pub fn set(&mut self, indices: impl AsRef<[usize]>, value: f32) {
        let indices = indices.as_ref();
        let flattened_indice = self.flat_index(indices);
        let data = Rc::make_mut(&mut self.data);
        data[flattened_indice] = value;
    }
    pub fn data(&self) -> &[f32] {
        assert!(self.is_contiguous(), "data: pls call contiguous() first");
        &self.data
    }
    pub fn rows(&self) -> usize {
        assert!(self.ndim() >= 1, "0D tensor ? what are you doing ?");
        self.shape[0]
    }
    pub fn cols(&self) -> usize {
        assert!(self.ndim() >= 2, "cols: is 2d helpers {:?}", self.shape);
        self.shape[1]
    }
    pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Vec<usize> {
        let mut shape = Vec::new();
        for i in 0..a.len().max(b.len()) {
            let size_a = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
            let size_b = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
            if size_a != size_b && size_a != 1 && size_b != 1 {
                panic!("broadcast: shapes {:?} and {:?} are incompatible", a, b);
            } else {
                shape.push(size_a.max(size_b));
            }
        }
        shape.reverse();
        shape
    }
    pub fn broadcast_strides(shape: &[usize], output_shape: &[usize]) -> Vec<usize> {
        let mut strides = Vec::new();
        let offset = output_shape.len() - shape.len();
        for d in 0..output_shape.len() {
            if d < offset || shape[d - offset] == 1 {
                strides.push(0);
            } else {
                strides.push(shape[d - offset + 1..].iter().product::<usize>());
            }
        }
        strides
    }
    pub fn zip_broadcast(&self, other: &Tensor, f: impl Fn(f32, f32) -> f32) -> Tensor {
        let output_shape = Tensor::broadcast_shape(&self.shape, &other.shape);
        let n = output_shape.iter().product::<usize>();
        let mut data = Vec::with_capacity(n);
        let this = self.contiguous();
        let that = other.contiguous();
        if self.shape == other.shape {
            for value in this
                .data
                .iter()
                .zip(that.data.iter())
                .map(|(&x, &y)| f(x, y))
            {
                data.push(value);
            }
            return Tensor::from_vec(data, output_shape);
        }
        if self.ndim() == 2
            && other.ndim() == 2
            && other.shape[0] == 1
            && self.shape[1] == other.shape[1]
            && self.shape[1] > 0
        {
            for line in this.data.chunks(self.shape[1]) {
                for value in line.iter().zip(that.data.iter()).map(|(&x, &y)| f(x, y)) {
                    data.push(value);
                }
            }
            return Tensor::from_vec(data, output_shape);
        }
        let strides_a = Tensor::broadcast_strides(&self.shape, &output_shape);
        let strides_b = Tensor::broadcast_strides(&other.shape, &output_shape);
        let normal_strides: Vec<usize> = (0..output_shape.len())
            .map(|d| output_shape[d + 1..].iter().product())
            .collect();
        for k in 0..n {
            let mut ia = 0;
            let mut ib = 0;
            for d in 0..output_shape.len() {
                let coord = (k / normal_strides[d]) % output_shape[d];
                ia += coord * strides_a[d];
                ib += coord * strides_b[d];
            }
            data.push(f(this.data[ia], that.data[ib]));
        }
        Tensor::from_vec(data, output_shape)
    }
    pub fn sum_to_shape(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        let mut result = self.clone();
        let offset = self.ndim() - shape.len();
        for d in 0..self.ndim() {
            if d < offset || (shape[d - offset] == 1 && self.shape[d] != 1) {
                result = result.sum_axis(d)
            }
        }
        result.reshape(shape)
    }
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert!(
            self.ndim() >= 2 && other.ndim() >= 2,
            "matmul shape mismatch, should have at least 2 dimensions: {:?} x {:?}",
            self.shape,
            other.shape
        );
        let this = self.contiguous();
        let that = other.contiguous();
        let size_a = self.shape.len();
        let size_b = other.shape.len();
        let m = self.shape[size_a - 2];
        //common dimension
        let k = self.shape[size_a - 1];
        let k2 = other.shape[size_b - 2];
        let n = other.shape[size_b - 1];
        let batch_a = self.shape[..size_a - 2].to_vec();
        let batch_b = other.shape[..size_b - 2].to_vec();
        assert_eq!(
            k, k2,
            "matmul shape mismatch: {:?} x {:?}",
            self.shape, other.shape
        );
        let mut out_batch = Tensor::broadcast_shape(&batch_a, &batch_b);
        let n_batch = out_batch.iter().product::<usize>();
        let strides_a = Tensor::broadcast_strides(&batch_a, &out_batch);
        let strides_b = Tensor::broadcast_strides(&batch_b, &out_batch);
        let out_strides: Vec<usize> = (0..out_batch.len())
            .map(|d| out_batch[d + 1..].iter().product())
            .collect();
        let block_a = m * k;
        let block_b = k * n;
        let block_c = m * n;
        //result storage:
        let mut c_data: Vec<f32> = vec![0.0; n_batch * block_c];
        for lot in 0..n_batch {
            let mut lot_a = 0;
            let mut lot_b = 0;
            for d in 0..out_batch.len() {
                let coord = (lot / out_strides[d]) % out_batch[d];
                lot_a += coord * strides_a[d];
                lot_b += coord * strides_b[d];
            }
            let start_a = lot_a * block_a;
            let start_b = lot_b * block_b;
            let start_c = lot * block_c;
            for i in 0..m {
                for kk in 0..k {
                    let value = this.data[start_a + i * k + kk];
                    for (c, b) in c_data[(start_c + i * n)..(start_c + (i + 1) * n)]
                        .iter_mut()
                        .zip(that.data[(start_b + kk * n)..(start_b + (kk + 1) * n)].iter())
                    {
                        *c += value * b;
                    }
                }
            }
        }
        out_batch.extend([m, n]);
        Tensor::from_vec(c_data, out_batch)
    }
    pub fn transpose(&self) -> Tensor {
        let size = self.shape.len();
        let mut axes: Vec<usize> = (0..size).collect();
        assert!(size >= 2, "transpose: need at least 2D");
        let tmp = size - 2;
        axes[size - 2] = size - 1;
        axes[size - 1] = tmp;
        self.permute(&axes)
    }
    pub fn permute(&self, axes: &[usize]) -> Tensor {
        assert_eq!(
            axes.len(),
            self.ndim(),
            "axes are not in the same Dim than self. {:?},{:?}",
            axes,
            self.shape
        );
        let mut sorted = axes.to_vec();
        sorted.sort();
        assert_eq!(
            sorted,
            (0..self.ndim()).collect::<Vec<usize>>(),
            "axes have equivalent values/ out of bound value. {:?},{:?}",
            axes,
            self.shape
        );
        let input_strides: Vec<usize> = (0..axes.len())
            .map(|d| self.shape[d + 1..].iter().product::<usize>())
            .collect();
        let output_shape: Vec<usize> = (0..axes.len()).map(|i| self.shape[axes[i]]).collect();
        let output_strides: Vec<usize> = (0..axes.len())
            .map(|d| output_shape[d + 1..].iter().product::<usize>())
            .collect();
        let read_strides: Vec<usize> = (0..axes.len()).map(|i| input_strides[axes[i]]).collect();
        let n = output_shape.iter().product::<usize>();
        let mut data = Vec::with_capacity(n);
        for k in 0..n {
            let mut idx = 0;
            for d in 0..output_shape.len() {
                let coord = (k / output_strides[d]) % output_shape[d];
                idx += coord * read_strides[d]
            }
            data.push(self.data[idx]);
        }
        Tensor::from_vec(data, output_shape)
    }
    pub fn sum_axis(&self, axis: usize) -> Tensor {
        assert!(
            axis < self.ndim(),
            "sum_axis: axis {} out of range for shape {:?}",
            axis,
            self.shape
        );
        let this = self.contiguous();
        let outer = self.shape[0..axis].iter().product::<usize>();
        let size = self.shape[axis];
        let inner = self.shape[axis + 1..].iter().product::<usize>();
        let n = outer * inner;
        let mut out = vec![0.0; n];
        for o in 0..outer {
            for i in 0..inner {
                for k in 0..size {
                    out[o * inner + i] += this.data[(o * size + k) * inner + i]
                }
            }
        }
        let mut shape = self.shape.clone();
        shape[axis] = 1;
        Tensor::from_vec(out, shape)
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        let mut data = Vec::new();
        let this = self.contiguous();
        for value in this.data.iter() {
            data.push(f(*value));
        }
        Tensor::from_vec(data, self.shape.clone())
    }
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.zip_broadcast(other, |x, y| x + y)
    }
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.zip_broadcast(other, |x, y| x - y)
    }
    pub fn sum(&self) -> f32 {
        let mut sum = 0.0;
        let this = self.contiguous();
        for value in this.data.iter() {
            sum += value;
        }
        sum
    }
    pub fn mul_elem(&self, other: &Tensor) -> Tensor {
        self.zip_broadcast(other, |x, y| x * y)
    }
    pub fn div_elem(&self, other: &Tensor) -> Tensor {
        self.zip_broadcast(other, |x, y| x / y)
    }
    pub fn scale(&self, v: f32) -> Tensor {
        let mut data = Vec::new();
        let this = self.contiguous();
        for value in this.data.iter() {
            data.push(value * v);
        }
        Tensor::from_vec(data, self.shape.clone())
    }
    pub fn im2col(&self, k: usize, stride: usize) -> Tensor {
        assert!(stride >= 1, "im2col: stride must be at least one");
        let [n, c, h, w] = self.shape[..] else {
            panic!("im2col: expected [N, C, H, W], got {:?}", self.shape);
        };
        let this = self.contiguous();
        assert!(
            k <= h && k <= w,
            "im2col: kernel {} bigger than image {}x{}",
            k,
            h,
            w
        );
        let out_h = (h - k) / stride + 1;
        let out_w = (w - k) / stride + 1;
        let mut data = Vec::with_capacity(n * out_h * out_w * c * k * k);
        //-------/!\ lot of for loop /!\-------
        // group 1: one row of the output matrix per kernel position
        for image in 0..n {
            for out_row in 0..out_h {
                for out_col in 0..out_w {
                    // group 2: read every pixel under the kernel
                    for channel in 0..c {
                        for k_row in 0..k {
                            for k_col in 0..k {
                                let flattened_index =
                                    ((image * c + channel) * h + (out_row * stride + k_row)) * w
                                        + (out_col * stride + k_col);
                                data.push(this.data[flattened_index]);
                            }
                        }
                    }
                }
            }
        }
        //------- you can reopen your eyes now -------
        Tensor::from_vec(data, [n * out_h * out_w, c * k * k])
    }
    pub fn col2im(&self, image_shape: &[usize], k: usize, stride: usize) -> Tensor {
        assert!(stride >= 1, "col2im: stride must be at least one");
        let [n, c, h, w] = image_shape[..] else {
            panic!("col2im: expected [N, C, H, W], got {:?}", image_shape);
        };
        let this = self.contiguous();
        assert!(
            k <= h && k <= w,
            "col2im: kernel {} bigger than image {}x{}",
            k,
            h,
            w
        );
        let out_h = (h - k) / stride + 1;
        let out_w = (w - k) / stride + 1;
        assert_eq!(
            self.shape,
            [n * out_h * out_w, c * k * k],
            "col2im: expected shape [n·out_h·out_w, c·k·k] got {:?}",
            self.shape
        );
        let mut grad = vec![0.0; n * c * h * w];
        //-------/!\ lot of for loop NO NOT AGAIN/!\-------
        // group 1: one row of the output matrix per kernel position
        let mut i = 0;
        for image in 0..n {
            for out_row in 0..out_h {
                for out_col in 0..out_w {
                    // group 2: read every pixel under the kernel
                    for channel in 0..c {
                        for k_row in 0..k {
                            for k_col in 0..k {
                                let flattened_index =
                                    ((image * c + channel) * h + (out_row * stride + k_row)) * w
                                        + (out_col * stride + k_col);
                                grad[flattened_index] += this.data[i];
                                i += 1;
                            }
                        }
                    }
                }
            }
        }
        //------- you can reopen your eyes now (thats a promise, its the last one)-------
        Tensor::from_vec(grad, image_shape)
    }
    pub fn max_pool2d_with_indices(&self, p: usize) -> (Tensor, Vec<usize>) {
        let [n, c, h, w] = self.shape[..] else {
            panic!("max_pool2d: expected [N, C, H, W], got {:?}", self.shape);
        };
        let this = self.contiguous();
        assert!(
            p >= 1 && p <= h && p <= w,
            "max_pool2d: wrong value for p :{}",
            p
        );
        let out_h = h / p;
        let out_w = w / p;
        let mut data = Vec::new();
        let mut indices = Vec::new();
        for image in 0..n {
            for channel in 0..c {
                for out_row in 0..out_h {
                    for out_col in 0..out_w {
                        let mut best_value = f32::NEG_INFINITY;
                        let mut best_index = 0;
                        for dr in 0..p {
                            for dc in 0..p {
                                let row = out_row * p + dr;
                                let col = out_col * p + dc;
                                let flattened_index = ((image * c + channel) * h + row) * w + col;
                                if this.data[flattened_index] > best_value {
                                    best_value = this.data[flattened_index];
                                    best_index = flattened_index;
                                }
                            }
                        }
                        data.push(best_value);
                        indices.push(best_index);
                    }
                }
            }
        }
        (Tensor::from_vec(data, [n, c, out_h, out_w]), indices)
    }
    pub fn avg_pool2d(&self, p: usize) -> Tensor {
        let [n, c, h, w] = self.shape[..] else {
            panic!("avg_pool2d: expected [N, C, H, W], got {:?}", self.shape);
        };
        let this = self.contiguous();
        assert!(
            p >= 1 && p <= h && p <= w,
            "avg_pool2d: wrong value for p :{}",
            p
        );
        let out_h = h / p;
        let out_w = w / p;
        let mut data = Vec::new();
        for image in 0..n {
            for channel in 0..c {
                for out_row in 0..out_h {
                    for out_col in 0..out_w {
                        let mut sum = 0.0;
                        for dr in 0..p {
                            for dc in 0..p {
                                let row = out_row * p + dr;
                                let col = out_col * p + dc;
                                let flattened_index = ((image * c + channel) * h + row) * w + col;
                                sum += this.data[flattened_index]
                            }
                        }
                        data.push(sum / (p * p) as f32);
                    }
                }
            }
        }
        Tensor::from_vec(data, [n, c, out_h, out_w])
    }
    pub fn pad2d(&self, p: usize) -> Tensor {
        let [n, c, h, w] = self.shape[..] else {
            panic!("pad2d: expected [N, C, H, W], got {:?}", self.shape);
        };
        let this = self.contiguous();
        let mut data = vec![0.0; n * c * (h + 2 * p) * (w + 2 * p)];
        for image in 0..n {
            for channel in 0..c {
                for row in 0..h {
                    for col in 0..w {
                        let input = ((image * c + channel) * h + row) * w + col;
                        let ouput =
                            ((image * c + channel) * (h + 2 * p) + row + p) * (w + 2 * p) + col + p;
                        data[ouput] = this.data[input]
                    }
                }
            }
        }
        Tensor::from_vec(data, [n, c, (h + 2 * p), (w + 2 * p)])
    }
    pub fn softmax_rows(&self) -> Tensor {
        let mut out = self.contiguous();
        let out_data = Rc::make_mut(&mut out.data);
        for row in out_data.chunks_mut(*self.shape.last().unwrap()) {
            let mut max = f32::NEG_INFINITY;
            for &x in row.iter() {
                if x >= max {
                    max = x;
                }
            }
            let mut sum = 0.0;
            for x in row.iter_mut() {
                *x = (*x - max).exp();
                sum += *x;
            }
            for x in row.iter_mut() {
                *x /= sum;
            }
        }

        out
    }
    pub fn log_softmax_rows(&self) -> Tensor {
        let mut out = self.contiguous();
        let out_data = Rc::make_mut(&mut out.data);
        for row in out_data.chunks_mut(*self.shape.last().unwrap()) {
            let mut max = f32::NEG_INFINITY;
            for &x in row.iter() {
                if x >= max {
                    max = x;
                }
            }
            let mut sum = 0.0;
            for x in row.iter_mut() {
                *x -= max;
                sum += (*x).exp();
            }
            sum = sum.ln();
            for x in row.iter_mut() {
                *x -= sum;
            }
        }

        out
    }
    pub fn argmax_rows(&self) -> Vec<usize> {
        let mut maximums = Vec::new();
        let this = self.contiguous();
        for row in this.data.chunks(*self.shape.last().unwrap()) {
            let mut jmax = 0;
            for (j, &x) in row.iter().enumerate() {
                if x > row[jmax] {
                    jmax = j;
                }
            }
            maximums.push(jmax);
        }
        maximums
    }
    pub fn select_rows(&self, indices: &[usize]) -> Tensor {
        let rows = indices.len();
        let mut data = Vec::new();
        let this = self.contiguous();
        for &i in indices.iter() {
            assert!(
                i < self.rows(),
                "Index out of range:{i} in {} rows",
                self.rows()
            );
            data.extend_from_slice(&this.data[(i * this.strides(0))..((i + 1) * this.strides(0))]);
        }
        let mut new_shape = self.shape.clone();
        new_shape[0] = rows;
        Tensor::from_vec(data, new_shape)
    }
}
