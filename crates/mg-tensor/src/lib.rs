//! Mathematics computation of N-dim f32 Tensors.
//! 
//! This crate is the lowest level of the library, pure math.
//! 
//! # How it works
//! 
//! A [`Tensor`] is composed of:
//! 
//! - its **data**, a flat Vec<f32>, in row-major order
//! - its **shape** to reconstruct how data is organized
//! 
//! No gradients here see [`mg_autograd`] for that
//! 
//! Many operation are still stuck in 2D only for now


use rand::RngExt;

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn strides(&self, dim: usize) -> usize {
        let mut next_dims_size = 1;
        for dim_size in (dim + 1)..(self.shape.len()) {
            next_dims_size *= self.shape[dim_size];
        }
        next_dims_size
    }
    pub fn shape(&self) -> Vec<usize> {
        self.shape.clone()
    }
    pub fn reshape(self, new_shape: Vec<usize>) -> Tensor {
        assert_eq!(
            self.shape.iter().product::<usize>(),
            new_shape.iter().product::<usize>()
        );
        Tensor {
            data: self.data,
            shape: new_shape,
        }
    }
    pub fn fill(shape: Vec<usize>, value: f32) -> Tensor {
        Tensor {
            data: vec![value; shape.iter().product()],
            shape: shape,
        }
    }
    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
        assert_eq!(data.len(), shape.iter().product::<usize>());
        Tensor { data, shape }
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
    pub fn rand(shape: Vec<usize>) -> Tensor {
        let mut data = Vec::new();
        let mut rng = rand::rng();
        for _ in 0..shape.iter().product() {
            data.push(rng.random_range(-1.0..1.0));
        }
        Tensor::from_vec(data, shape)
    }
    pub fn flat_index(&self, indices: Vec<usize>) -> usize {
        let mut flattened_indice = 0;
        for dim in 0..(self.shape.len()) {
            assert!(
                indices[dim] < self.shape[dim],
                "index out of bound on dim : {dim}"
            );
            let next_dims_size = self.strides(dim);
            flattened_indice += indices[dim] * next_dims_size;
        }
        flattened_indice
    }
    pub fn get(&self, indices: Vec<usize>) -> f32 {
        let flattened_indice = self.flat_index(indices);
        self.data[flattened_indice]
    }
    pub fn set(&mut self, indices: Vec<usize>, value: f32) {
        let flattened_indice = self.flat_index(indices);
        self.data[flattened_indice] = value;
    }
    pub fn data(&self) -> &[f32] {
        &self.data
    }
    pub fn rows(&self) -> usize {
        self.shape[0]
    }
    pub fn cols(&self) -> usize {
        self.shape[1]
    }
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2);
        assert_eq!(other.ndim(), 2);
        assert_eq!(
            self.cols(),
            other.rows(),
            "matmul shape mismatch: {:?} x {:?}",
            self.shape,
            other.shape
        );
        let mut data = Vec::new();
        for i in 0..self.rows() {
            for j in 0..other.cols() {
                let mut sum: f32 = 0.0;
                for k in 0..self.cols() {
                    sum += self.data[k + self.cols() * i] * other.data[k * other.cols() + j];
                }
                data.push(sum);
            }
        }
        Tensor {
            data,
            shape: vec![self.rows(), other.cols()],
        }
    }
    pub fn transpose(&self) -> Tensor {
        assert_eq!(self.ndim(), 2);
        let mut trans = Tensor::fill(vec![self.cols(), self.rows()], 0.0);
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                trans.set(vec![j, i], self.get(vec![i, j]));
            }
        }
        trans
    }
    pub fn add_row(&self, row: &Tensor) -> Tensor {
        assert_eq!(self.ndim(), 2);
        assert_eq!(row.rows(), 1);
        assert_eq!(row.cols(), self.cols());
        let mut data = Vec::new();
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                data.push(self.data[i * self.cols() + j] + row.data[j]);
            }
        }
        Tensor {
            data,
            shape: vec![self.rows(), self.cols()],
        }
    }
    pub fn sum_rows(&self) -> Tensor {
        assert_eq!(self.ndim(), 2);
        let mut data = vec![0.0; self.cols()];
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                data[j] += self.data[i * self.cols() + j];
            }
        }
        Tensor {
            data,
            shape: vec![1, self.cols()],
        }
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        let mut data = Vec::new();
        for value in self.data.iter() {
            data.push(f(*value));
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let mut data = Vec::new();
        for i in 0..self.data.len() {
            data.push(self.data[i] + other.data[i]);
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn sub(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let mut data = Vec::new();
        for i in 0..self.data.len() {
            data.push(self.data[i] - other.data[i]);
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn sum(&self) -> f32 {
        let mut sum = 0.0;
        for value in self.data.iter() {
            sum += value;
        }
        sum
    }
    pub fn mul_elem(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let mut data = Vec::new();
        for i in 0..self.data.len() {
            data.push(self.data[i] * other.data[i]);
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn div_elem(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape, other.shape);
        let mut data = Vec::new();
        for i in 0..self.data.len() {
            data.push(self.data[i] / other.data[i]);
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn scale(&self, v: f32) -> Tensor {
        let mut data = Vec::new();
        for i in 0..self.data.len() {
            data.push(self.data[i] * v);
        }
        Tensor {
            data,
            shape: self.shape.clone(),
        }
    }
    pub fn softmax_rows(&self) -> Tensor {
        let mut out = self.clone();
        for row in out.data.chunks_mut(*self.shape.last().unwrap()) {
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
                *x = *x / sum;
            }
        }

        out
    }
    pub fn log_softmax_rows(&self) -> Tensor {
        let mut out = self.clone();
        for row in out.data.chunks_mut(*self.shape.last().unwrap()) {
            let mut max = f32::NEG_INFINITY;
            for &x in row.iter() {
                if x >= max {
                    max = x;
                }
            }
            let mut sum = 0.0;
            for x in row.iter_mut() {
                *x = *x - max;
                sum += (*x).exp();
            }
            sum = sum.ln();
            for x in row.iter_mut() {
                *x = *x - sum;
            }
        }

        out
    }
    pub fn argmax_rows(&self) -> Vec<usize> {
        let mut maximums = Vec::new();
        for row in self.data.chunks(*self.shape.last().unwrap()) {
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
        for &i in indices.iter() {
            assert!(i < self.rows(), "Index out of range");
            data.extend_from_slice(&self.data[(i * self.strides(0))..((i + 1) * self.strides(0))]);
        }
        let mut new_shape = self.shape.clone();
        new_shape[0] = rows;
        Tensor::from_vec(data, new_shape)
    }
}
