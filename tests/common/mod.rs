#![allow(dead_code)]

use micrograd_rs::autograd::Var;
use micrograd_rs::tensor::Tensor;

pub fn approx_eq(a: &Tensor, b: &Tensor) -> bool {
    let tolerance = 1e-4;
    if a.rows() != b.rows() {
        return false;
    }
    if a.cols() != b.cols() {
        return false;
    }

    a.data()
        .iter()
        .zip(b.data().iter())
        .all(|(a, b)| (*a - *b).abs() <= tolerance)
}

pub fn get_biggest_difference(a: Tensor, b: Tensor) -> f32 {
    assert_eq!(a.rows(), b.rows());
    assert_eq!(a.cols(), b.cols());
    let mut max = (a.get(vec![0, 0]) - b.get(vec![0, 0])).abs();
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            let difference = (a.get(vec![i, j]) - b.get(vec![i, j])).abs();
            if difference.is_nan() {
                return f32::INFINITY;
            }
            if difference >= max {
                max = difference;
            }
        }
    }
    max
}
pub fn check_grad(f: impl Fn(&Var) -> Var, x: &Tensor) -> f32 {
    let eps = 1e-2;
    let v = Var::new(x.clone());
    f(&v).backward();
    let analytic = v.grad().clone();
    let mut calculed_grad = Tensor::fill(vec![v.data().rows(), v.data().cols()], 0.0);
    for i in 0..x.rows() {
        for j in 0..x.cols() {
            let mut x_plus = x.clone();
            x_plus.set(vec![i, j], x.get(vec![i, j]) + eps);
            let mut x_minus = x.clone();
            x_minus.set(vec![i, j], x.get(vec![i, j]) - eps);
            let loss_plus = f(&Var::new(x_plus)).data().get(vec![0, 0]);
            let loss_minus = f(&Var::new(x_minus)).data().get(vec![0, 0]);
            calculed_grad.set(vec![i, j], (loss_plus - loss_minus) / (2.0 * eps));
        }
    }
    get_biggest_difference(analytic, calculed_grad)
}

pub fn random_one_hot(rows: usize, cols: usize) -> Tensor {
    let mut t = Tensor::fill(vec![rows, cols], 0.0);
    for i in 0..rows {
        t.set(vec![i, rand::random_range(0..cols)], 1.0);
    }
    t
}
