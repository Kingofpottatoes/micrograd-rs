mod common;

use common::check_grad;
use mg_nn::BatchNorm2d;
use mg_nn::Module;
use mg_tensor::manual_seed;
use micrograd_rs::autograd::Var;
use micrograd_rs::autograd::no_grad;
use micrograd_rs::tensor::Tensor;
use rand::seq::SliceRandom;

#[test]
fn tanh_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.tanh().mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}
#[test]
fn sin_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.sin().mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}
#[test]
fn softmax_grad() {
    let t = Tensor::rand(vec![2, 3, 4]);
    let w = Var::new(Tensor::rand(vec![2, 3, 4]));
    let error = check_grad(|v| v.softmax_rows().mul_elem(&w).sum(), &t);
    assert!(error < 1e-2, "max error: {} (shape={:?})", error, t.shape());
}
#[test]
fn softmax_rows_sum_is_one() {
    let t = Tensor::rand(vec![2, 3, 4]);
    let axis = t.shape().len() - 1;
    let sums = Var::new(t).softmax_rows().data().sum_axis(axis);
    for sum in sums.data().iter() {
        assert!((sum - 1.0).abs() < 1e-5)
    }
}
#[test]
fn tanh_n_d_grad() {
    let t = Tensor::rand(vec![2, 3, 4]);
    let w = Var::new(Tensor::rand(vec![2, 3, 4]));
    let error = check_grad(|v| v.tanh().mul_elem(&w).sum(), &t);
    assert!(error < 1e-2, "max error: {} (shape={:?})", error, t.shape());
}

#[test]
fn sigmoid_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.sigmoid().mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn sum_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let error = check_grad(|v| v.sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn matmul_first_entry_grad() {
    let rows = rand::random_range(1..10);
    let common_size = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let a = Tensor::rand(vec![rows, common_size]);
    let b = Var::new(Tensor::rand(vec![common_size, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.matmul(&b).mul_elem(&w).sum(), &a);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={}, common_size={})",
        error,
        rows,
        cols,
        common_size
    );
}

#[test]
fn matmul_second_entry_grad() {
    let rows = rand::random_range(1..10);
    let common_size = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let b = Tensor::rand(vec![common_size, cols]);
    let a = Var::new(Tensor::rand(vec![rows, common_size]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|b| a.matmul(b).mul_elem(&w).sum(), &b);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={}, common_size={})",
        error,
        rows,
        cols,
        common_size
    );
}

#[test]
fn add_row_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let x = Tensor::rand(vec![rows, cols]);
    let bias = Var::new(Tensor::rand(vec![1, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.add(&bias).mul_elem(&w).sum(), &x);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn add_row_bias_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let x = Tensor::rand(vec![1, cols]);
    let x_cap = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|b| x_cap.add(b).mul_elem(&w).sum(), &x);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn sub_first_entry_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let b = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|a| a.sub(&b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn sub_second_entry_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let a = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|b| a.sub(b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn add_first_entry_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let b = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|a| a.add(&b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn add_second_entry_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let a = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|b| a.add(b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn scale_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let k: f32 = rand::random_range(-2.0..2.0);
    let t = Tensor::rand(vec![rows, cols]);
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.scale(k).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn mean_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let error = check_grad(|v| v.mean(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn sum_axis_grad() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let axis = rand::random_range(0..ndim);
    let mut out_shape: Vec<usize> = shape.clone();
    out_shape[axis] = 1;
    let w = Var::new(Tensor::rand(out_shape));
    let error = check_grad(|p| p.sum_axis(axis).mul_elem(&w).sum(), &t);
    assert!(error < 1e-2, "max error: {} shape={:?}", error, shape,);
}

#[test]
fn mean_axis_grad() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let axis = rand::random_range(0..ndim);
    let mut out_shape: Vec<usize> = shape.clone();
    out_shape[axis] = 1;
    let w = Var::new(Tensor::rand(out_shape));
    let error = check_grad(|p| p.mean_axis(axis).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} shape={:?}, axis={}",
        error,
        shape,
        axis
    );
}
#[test]
fn log_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]).map(|x| x.abs() + 0.5); //only positive value to avoid Nan
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.log().mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn relu_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]).map(|x| if x.abs() < 0.1 { 0.5 } else { x }); //move velue close to zero to avoid a +eps who switch signs
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.relu().mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}
#[test]
fn mul_elem_first_entry_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let b = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|a| a.mul_elem(&b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn mul_elem_second_entry() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let a = Var::new(Tensor::rand(vec![rows, cols]));
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|b| a.mul_elem(b).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

#[test]
fn is_gradient_cumultative() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let error = check_grad(|v| v.mul_elem(v).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}

//THIS SECTION IS AI GENERATED

// (big_shape, small_shape): small is broadcast onto big
const CASES: [(&[usize], &[usize]); 6] = [
    (&[2, 3], &[1, 3]),    // bias added to every row
    (&[2, 3], &[3]),       // missing axis on the left
    (&[2, 1], &[1, 3]),    // both inputs get stretched
    (&[4, 2, 3], &[2, 1]), // missing axis + stretched axis
    (&[2, 3, 4], &[4]),    // one value per channel (like a conv bias)
    (&[2, 3], &[2, 3]),    // same shapes, no broadcasting
];

/// Checks the gradient of `op` with broadcasting, for both inputs.
/// The output is multiplied by random weights before the final sum,
/// otherwise grad_out would be all ones and index mistakes would go unnoticed.
fn check_broadcast_grad(op: fn(&Var, &Var) -> Var) {
    for (big_shape, small_shape) in CASES {
        let x = Tensor::rand(big_shape);
        let b = Tensor::rand(small_shape);
        let out_shape = Tensor::broadcast_shape(big_shape, small_shape);
        let w = Var::new(Tensor::rand(out_shape));

        // gradient w.r.t. the big input, small one fixed
        let b_var = Var::new(b.clone());
        let error = check_grad(|p| op(p, &b_var).mul_elem(&w).sum(), &x);
        assert!(
            error < 1e-2,
            "grad of big input: error {} for {:?} with {:?}",
            error,
            big_shape,
            small_shape
        );

        // gradient w.r.t. the small (broadcast) input, big one fixed
        let x_var = Var::new(x.clone());
        let error = check_grad(|p| op(&x_var, p).mul_elem(&w).sum(), &b);
        assert!(
            error < 1e-2,
            "grad of broadcast input: error {} for {:?} with {:?}",
            error,
            big_shape,
            small_shape
        );
    }
}

#[test]
fn add_broadcast_grad() {
    check_broadcast_grad(|a, b| a.add(b));
}

#[test]
fn sub_broadcast_grad() {
    check_broadcast_grad(|a, b| a.sub(b));
}

#[test]
fn mul_elem_broadcast_grad() {
    check_broadcast_grad(|a, b| a.mul_elem(b));
}

#[test]
fn sum_to_shape_cases() {
    // a [2, 3] gradient of ones brought back to each input shape:
    // every value = how many output cells it was used in
    let grad = Tensor::fill([2, 3], 1.0);
    assert_eq!(grad.sum_to_shape(&[1, 3]), Tensor::fill([1, 3], 2.0));
    assert_eq!(grad.sum_to_shape(&[3]), Tensor::fill([3], 2.0));
    assert_eq!(grad.sum_to_shape(&[2, 1]), Tensor::fill([2, 1], 3.0));
    assert_eq!(grad.sum_to_shape(&[1]), Tensor::fill([1], 6.0));
    assert_eq!(grad.sum_to_shape(&[2, 3]), grad);
}
//END OF AI GENERATED SECTION
#[test]
fn permute_grad() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape);
    let mut axes: Vec<usize> = (0..ndim).collect();
    axes.shuffle(&mut rand::rng());
    let w = Var::new(Tensor::rand(
        (0..axes.len())
            .map(|i| t.shape()[axes[i]])
            .collect::<Vec<usize>>(),
    ));
    let error = check_grad(|p| p.permute(&axes).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} shape={:?}, axes ={:?}",
        error,
        t.shape(),
        axes
    );
}
#[test]
fn detach_does_stop_backward() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let x = Var::new(t);
    x.detach().scale(3.0).sum().backward();
    assert_eq!(*x.grad(), Tensor::fill(shape, 0.0));
}
#[test]
fn detach_keeps_value() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let x = Var::new(t);
    assert_eq!(*x.detach().data(), *x.data());
}
#[test]
fn no_grad_stop_backward() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let x = Var::new(t);
    let loss = no_grad(|| x.scale(3.0).sum());
    loss.backward();
    assert_eq!(*x.grad(), Tensor::fill(shape, 0.0))
}
#[test]
fn no_grad_doesnt_change_values() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let x = Var::new(t);
    assert_eq!(
        *x.scale(3.0).sum().data(),
        *no_grad(|| x.scale(3.0).sum()).data()
    )
}
#[test]
fn no_grad_restores_graph_after() {
    let ndim = rand::random_range(1..5);
    let shape: Vec<usize> = (0..ndim).map(|_| rand::random_range(1..5)).collect();
    let t = Tensor::rand(shape.clone());
    let x = Var::new(t);
    no_grad(|| x.scale(3.0).sum()); //check
    let loss = x.scale(3.0).sum();
    loss.backward();
    assert_eq!(*x.grad(), Tensor::fill(shape, 3.0))
}

#[test]
fn col2im_counts_patches() {
    // a gradient of ones: every pixel receives the number of patches it appears in
    // (corners: 1 patch, edges: 2, center: 4)
    let grad_out = Tensor::fill([4, 9], 1.0);
    #[rustfmt::skip]
    let expected = Tensor::from_vec(
        vec![
            1.0, 2.0, 2.0, 1.0,
            2.0, 4.0, 4.0, 2.0,
            2.0, 4.0, 4.0, 2.0,
            1.0, 2.0, 2.0, 1.0,
        ],
        [1, 1, 4, 4],
    );
    assert_eq!(grad_out.col2im(&[1, 1, 4, 4], 3, 1), expected);
}

#[test]
fn col2im_keeps_total_sum() {
    let n = rand::random_range(1..4);
    let c = rand::random_range(1..4);
    let height = rand::random_range(3..8);
    let width = rand::random_range(3..8);
    let k = rand::random_range(1..4);
    let rows = n * (height - k + 1) * (width - k + 1);
    let grad_out = Tensor::rand([rows, c * k * k]);
    let grad_in = grad_out.col2im(&[n, c, height, width], k, 1);
    assert_eq!(grad_in.shape(), [n, c, height, width]);
    assert!(
        (grad_in.sum() - grad_out.sum()).abs() < 1e-3,
        "{} vs {}",
        grad_in.sum(),
        grad_out.sum()
    );
}
#[test]
#[should_panic(expected = "col2im")]
fn col2im_wrong_grad_shape_panics() {
    // [1, 1, 4, 4] with k = 3 expects a [4, 9] gradient
    Tensor::fill([4, 8], 1.0).col2im(&[1, 1, 4, 4], 3, 1);
}
#[test]
fn im2col_grad() {
    let n = rand::random_range(1..3);
    let c = rand::random_range(1..3);
    let height = rand::random_range(3..6);
    let width = rand::random_range(3..6);
    let k = rand::random_range(1..4);
    let stride = rand::random_range(1..3);
    let t = Tensor::rand([n, c, height, width]);

    let out_shape = [
        n * ((height - k) / stride + 1) * ((width - k) / stride + 1),
        c * k * k,
    ];
    let w = Var::new(Tensor::rand(out_shape));

    let error = check_grad(|p| p.im2col(k, stride).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "grad of broadcast input: error {} for {:?} with {:?}",
        error,
        t,
        w.data()
    );
}

#[test]
fn conv_with_im2col_grad() {
    let height = rand::random_range(3..6);
    let width = rand::random_range(3..6);
    let k = rand::random_range(1..4);
    let c_in = rand::random_range(1..3);
    let c_out = rand::random_range(1..4);
    let image = Var::new(Tensor::rand([1, c_in, height, width]));
    let kernels = Tensor::rand([c_in * k * k, c_out]);
    let rows = (height - k + 1) * (width - k + 1);
    let w = Var::new(Tensor::rand([rows, c_out]));
    let error = check_grad(
        |p| image.im2col(k, 1).matmul(p).mul_elem(&w).sum(),
        &kernels,
    );
    assert!(
        error < 1e-2,
        "grad of broadcast input: error {} for {:?} kernel: {:?} with {:?}",
        error,
        image.data(),
        kernels,
        w.data()
    );
}
#[test]
fn max_pool2d_grad_check() {
    let p = rand::random_range(1..4);
    let n = rand::random_range(1..4);
    let c = rand::random_range(1..4);
    let height = rand::random_range(p..8);
    let width = rand::random_range(p..8);
    let w = Var::new(Tensor::rand([n, c, height / p, width / p]));

    let total = n * c * height * width;
    let mut values: Vec<f32> = (0..total).map(|v| v as f32 * 0.1).collect();
    values.shuffle(&mut rand::rng());
    let t = Tensor::from_vec(values, [n, c, height, width]);

    let error = check_grad(|x| x.max_pool2d(p).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (shape:{:?},p:{p})",
        error,
        t.shape()
    );
}
#[test]
fn dropout_check_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand([rows, cols]);
    let w = Var::new(Tensor::rand([rows, cols]));
    let error = check_grad(
        |v| {
            manual_seed(0);
            v.dropout(0.3).mul_elem(&w).sum()
        },
        &t,
    );
    assert!(
        error < 1e-2,
        "dropout grad: max error {} (rows={}, cols={})",
        error,
        rows,
        cols
    );
}
#[test]
fn batch_norm2d_grad() {
    let layer = BatchNorm2d::new(3);
    let input = Tensor::rand([2, 3, 4, 4]);
    let w = Var::new(Tensor::rand([2, 3, 4, 4]));
    let error = check_grad(|v| layer.forward(v).mul_elem(&w).sum(), &input);
    assert!(error < 1e-2, "batch_norm2d grad: max error {}", error,);
}
#[test]
fn pad2d_grad() {
    let n = rand::random_range(1..3);
    let c = rand::random_range(1..3);
    let h = rand::random_range(1..5);
    let w = rand::random_range(1..5);
    let p = rand::random_range(1..3);
    let t = Tensor::rand([n, c, h, w]);
    let weight = Var::new(Tensor::rand([n, c, h + 2 * p, w + 2 * p]));
    let error = check_grad(|v| v.pad2d(p).mul_elem(&weight).sum(), &t);
    assert!(error < 1e-2, "pad2d grad: max error {}", error,);
}
#[test]
fn pow_int_grad() {
    let e: f32 = rand::random_range(1..5) as f32;
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand([rows, cols]);
    let w = Var::new(Tensor::rand([rows, cols]));
    let error = check_grad(|v| v.pow(e).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "pow grad: max error {} (rows={}, cols={}) e:{}",
        error,
        rows,
        cols,
        e
    );
}
#[test]
fn pow_frac_grad() {
    let e: f32 = rand::random_range(-1.0..1.0) as f32;
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand([rows, cols]).add(&Tensor::fill([rows, cols], 2.0));
    let w = Var::new(Tensor::rand([rows, cols]));
    let error = check_grad(|v| v.pow(e).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "pow grad: max error {} (rows={}, cols={}) e:{}",
        error,
        rows,
        cols,
        e
    );
}
#[test]
fn leaky_relu_grad() {
    let slope = rand::random_range(0.01..0.5);
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]).map(|x| if x.abs() < 0.1 { 0.5 } else { x }); //move velue close to zero to avoid a +eps who switch signs
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(|v| v.leaky_relu(slope).mul_elem(&w).sum(), &t);
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={} slope: {})",
        error,
        rows,
        cols,
        slope
    );
}
#[test]
fn avg_pool2d_grad() {
    let n = rand::random_range(1..3);
    let c = rand::random_range(1..3);
    let p = rand::random_range(1..3);
    let h = rand::random_range(p..5);
    let w = rand::random_range(p..5);
    let t = Tensor::rand([n, c, h, w]);
    let weight = Var::new(Tensor::rand([n, c, h / p, w / p]));
    let error = check_grad(|v| v.avg_pool2d(p).mul_elem(&weight).sum(), &t);
    assert!(
        error < 1e-2,
        "avgpool2d grad: max error {},n,c,p,h,w : {} {} {} {} {} ",
        error,
        n,
        c,
        p,
        h,
        w
    );
}
#[test]
fn reshape_grad() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let t = Tensor::rand(vec![rows, cols]);
    let w = Var::new(Tensor::rand(vec![rows, cols]));
    let error = check_grad(
        |v| v.permute(&[1, 0]).reshape(&[rows, cols]).mul_elem(&w).sum(),
        &t,
    );
    assert!(
        error < 1e-2,
        "max error: {} (rows={}, cols={})",
        error,
        rows,
        cols,
    );
}
#[test]
fn one_cycle() {
    let n = rand::random_range(1..6); //number of example
    let k = rand::random_range(1..6); //number of inputs
    let h = rand::random_range(1..6); //number of hiden neurons
    let o = rand::random_range(1..6); //number of outputs

    let x = Var::new(Tensor::rand(vec![n, k])); //all exemple inputs
    let b1 = Var::new(Tensor::rand(vec![1, h])); //hidden neurons bias
    let w2 = Var::new(Tensor::rand(vec![h, o])); //weight of output layer
    let b2 = Var::new(Tensor::rand(vec![1, o])); //bias of output layer
    let target = Var::new(Tensor::rand(vec![n, o])); //attended output

    let w1_values = Tensor::rand(vec![k, h]);

    let error = check_grad(
        |w1| {
            let hidden = x.matmul(w1).add(&b1).tanh();
            let out = hidden.matmul(&w2).add(&b2).sigmoid();
            let diff = out.sub(&target);
            diff.mul_elem(&diff).sum() // returned value: the loss
        },
        &w1_values,
    );
    assert!(
        error < 1e-2,
        "max error: {} (n={}, k={}, h={}, o={})",
        error,
        n,
        k,
        h,
        o
    );
}

#[test]
fn concat_forward() {
    let a = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [2, 2]));
    let b = Var::new(Tensor::from_vec(vec![5.0, 6.0], [2, 1]));
    let out = Var::concat(&[&a, &b]);
    assert_eq!(out.data().shape(), [2, 3]);
    assert_eq!(out.data().data(), [1.0, 2.0, 5.0, 3.0, 4.0, 6.0])
}
#[test]
fn concat_grad() {
    let t = Tensor::rand([2, 2]);
    let c = Var::new(Tensor::rand([2, 1]));
    let w = Var::new(Tensor::rand([2, 3]));
    let error = check_grad(|v| Var::concat(&[v, &c]).mul_elem(&w).sum(), &t);
    assert!(error < 1e-2, "max error: {}", error);
}

#[test]
fn embedding_grad() {
    let ids = [2, 0, 2];
    let t = Tensor::rand([3, 2]);
    let w = Var::new(Tensor::rand([3, 2]));
    let error = check_grad(|v| v.embedding(&ids).mul_elem(&w).sum(), &t);
    assert!(error < 1e-2, "max error: {}", error);
}
