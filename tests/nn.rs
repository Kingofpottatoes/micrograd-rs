mod common;

use common::check_grad;
use mg_nn::LayerNorm;
use mg_nn::data::augment::{flip_horizontal, flip_vertical};
use micrograd_rs::loss::mse_loss;
use micrograd_rs::{
    autograd::Var,
    nn::{Conv2d, Flatten, Linear, MaxPool2d, Module, Relu, Sequential, Sigmoid, Tanh},
    tensor::Tensor,
};

#[test]
fn linear_output_size_check() {
    let n = rand::random_range(1..10);
    let k = rand::random_range(1..10);
    let m = rand::random_range(1..10);
    let layer = Linear::new(k, m);
    let var = Var::new(Tensor::rand(vec![n, k]));
    let out = layer.forward(&var);
    assert_eq!(out.data().rows(), n);
    assert_eq!(out.data().cols(), m);
}
#[test]
fn linear_params_size_check() {
    let k = rand::random_range(1..10);
    let m = rand::random_range(1..10);
    let layer = Linear::new(k, m);
    let params = layer.parameters();
    assert_eq!(params.len(), 2);
    assert_eq!(params[0].data().rows(), k);
    assert_eq!(params[0].data().cols(), m);
    assert_eq!(params[1].data().rows(), 1);
    assert_eq!(params[1].data().cols(), m);
}
//AI GENERATED TEST START
#[test]
fn conv2d_vertical_edge_hand_computed() {
    // 4x4 image: dark on the left, bright on the right
    let image = Var::new(Tensor::from_vec(
        [0.0, 0.0, 9.0, 9.0].repeat(4),
        [1, 1, 4, 4],
    ));
    // 1 input channel, 1 filter, 3x3 kernel
    let conv = Conv2d::new(1, 1, 3).stride(1);
    // vertical edge kernel (-1 0 1 on each row), flattened to [C_in*K*K, C_out] = [9, 1]
    conv.parameters()[0].set_data(Tensor::from_vec([-1.0, 0.0, 1.0].repeat(3), [9, 1]));
    // (-1*0 + 0*0 + 1*9) * 3 rows = 27 at every position, bias is 0
    let out = conv.forward(&image);
    assert_eq!(*out.data(), Tensor::fill([1, 1, 2, 2], 27.0));
}

#[test]
fn conv2d_two_filters_with_bias_hand_computed() {
    let image = Var::new(Tensor::from_vec(
        [0.0, 0.0, 9.0, 9.0].repeat(4),
        [1, 1, 4, 4],
    ));
    // 1 input channel, 2 filters, 3x3 kernel
    let conv = Conv2d::new(1, 2, 3).stride(1);
    // weight [9, 2]: column 0 = vertical edge kernel, column 1 = all ones
    #[rustfmt::skip]
    let weight = Tensor::from_vec(
        vec![
            -1.0, 1.0,
             0.0, 1.0,
             1.0, 1.0,
            -1.0, 1.0,
             0.0, 1.0,
             1.0, 1.0,
            -1.0, 1.0,
             0.0, 1.0,
             1.0, 1.0,
        ],
        [9, 2],
    );
    conv.parameters()[0].set_data(weight);
    // bias: 0 for filter 0, 1 for filter 1
    conv.parameters()[1].set_data(Tensor::from_vec(vec![0.0, 1.0], [1, 2]));
    // filter 0: 27 everywhere
    // filter 1: sum of the patch + 1
    //   left positions  (cols 0..2): (0 + 0 + 9) * 3 + 1 = 28
    //   right positions (cols 1..3): (0 + 9 + 9) * 3 + 1 = 55
    // output is [N, C_out, H', W'], so the 4 values of filter 0 come first
    #[rustfmt::skip]
    let expected = Tensor::from_vec(
        vec![
            27.0, 27.0,
            27.0, 27.0,

            28.0, 55.0,
            28.0, 55.0,
        ],
        [1, 2, 2, 2],
    );
    let out = conv.forward(&image);
    assert_eq!(*out.data(), expected);
}

#[test]
fn conv2d_1x1_mixes_channels_hand_computed() {
    // batch of 2 images, 2 channels each, 2x2 pixels: [N=2, C=2, H=2, W=2]
    #[rustfmt::skip]
    let images = Var::new(Tensor::from_vec(
        vec![
            // image 0, channel 0
            1.0, 2.0,
            3.0, 4.0,
            // image 0, channel 1
            5.0, 6.0,
            7.0, 8.0,
            // image 1, channel 0
            0.0, 0.0,
            0.0, 0.0,
            // image 1, channel 1
            1.0, 1.0,
            1.0, 1.0,
        ],
        [2, 2, 2, 2],
    ));
    // 1x1 kernel: each output pixel = 1 * channel 0 + 10 * channel 1
    let conv = Conv2d::new(2, 1, 1).stride(1);
    conv.parameters()[0].set_data(Tensor::from_vec(vec![1.0, 10.0], [2, 1]));
    // image 0: 1 + 50 = 51, 2 + 60 = 62, 3 + 70 = 73, 4 + 80 = 84
    // image 1: 0 + 10 = 10 everywhere
    #[rustfmt::skip]
    let expected = Tensor::from_vec(
        vec![
            51.0, 62.0,
            73.0, 84.0,

            10.0, 10.0,
            10.0, 10.0,
        ],
        [2, 1, 2, 2],
    );
    let out = conv.forward(&images);
    assert_eq!(*out.data(), expected);
}
#[test]
fn flatten_hand_computed() {
    // batch of 2 images, 2 channels, 2x2 pixels, values 0..15 in memory order
    let x = Var::new(Tensor::from_vec(
        (0..16).map(|v| v as f32).collect(),
        [2, 2, 2, 2],
    ));
    // each image becomes one row of 2 * 2 * 2 = 8 values, same order in memory
    #[rustfmt::skip]
    let expected = Tensor::from_vec(
        vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,       // image 0
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, // image 1
        ],
        [2, 8],
    );
    assert_eq!(*Flatten.forward(&x).data(), expected);
}
#[test]
fn max_pool2d_layer_hand_computed() {
    // same 4x4 example as the tensor test, through the layer and a backward pass
    #[rustfmt::skip]
    let x = Var::new(Tensor::from_vec(
        vec![
            1.0, 3.0,  2.0, 0.0,
            5.0, 2.0,  1.0, 4.0,

            0.0, 7.0,  9.0, 3.0,
            1.0, 2.0,  6.0, 8.0,
        ],
        [1, 1, 4, 4],
    ));
    let pool = MaxPool2d::new(2);
    let out = pool.forward(&x);
    assert_eq!(
        *out.data(),
        Tensor::from_vec(vec![5.0, 4.0, 7.0, 9.0], [1, 1, 2, 2])
    );

    // weight each output so every winner gets a different gradient: a = 1, b = 2, c = 3, d = 4
    let w = Var::new(Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], [1, 1, 2, 2]));
    out.mul_elem(&w).sum().backward();
    // only the winners (5, 4, 7, 9) receive a gradient, the losers stay at 0
    #[rustfmt::skip]
    let expected_grad = Tensor::from_vec(
        vec![
            0.0, 0.0,  0.0, 0.0,
            1.0, 0.0,  0.0, 2.0,

            0.0, 3.0,  4.0, 0.0,
            0.0, 0.0,  0.0, 0.0,
        ],
        [1, 1, 4, 4],
    );
    assert_eq!(*x.grad(), expected_grad);
}
//AI GENERATED TEST END
#[test]
fn xavier_weights_are_within_limits() {
    let k = rand::random_range(1..10);
    let m = rand::random_range(1..10);
    let limit = (6.0 / (k + m) as f32).sqrt();
    let layer = Linear::with_init(k, m, mg_nn::Init::Xavier);
    let params = layer.parameters();
    for value in params[0].data().data() {
        assert!((value.abs() <= limit), "xavier is out of limit");
    }
}
#[test]
fn he_weights_are_within_limits() {
    let k = rand::random_range(1..10);
    let m = rand::random_range(1..10);
    let limit = (6.0 / k as f32).sqrt();
    let layer = Linear::with_init(k, m, mg_nn::Init::He);
    let params = layer.parameters();
    for value in params[0].data().data() {
        assert!((value.abs() <= limit), "he is out of limit");
    }
}
#[test]
fn bias_is_zero() {
    let k = rand::random_range(1..10);
    let m = rand::random_range(1..10);
    let layer = Linear::with_init(k, m, mg_nn::Init::He);
    let layer2 = Linear::with_init(k, m, mg_nn::Init::Xavier);
    let params = layer.parameters();
    let params2 = layer2.parameters();
    assert_eq!(params[1].data().clone(), Tensor::fill(vec![1, m], 0.0));
    assert_eq!(params2[1].data().clone(), Tensor::fill(vec![1, m], 0.0));
}

#[test]
fn he_weights_are_using_the_whole_limits() {
    let limit = (6.0 / 100_f32).sqrt();
    let layer = Linear::with_init(100, 100, mg_nn::Init::He);
    let params = layer.parameters();
    let max = params[0]
        .data()
        .data()
        .iter()
        .map(|x| x.abs())
        .fold(0.0, f32::max);
    assert!(
        (max - (limit * 0.7) > 0.0),
        "He probably dosnt use the whole range of data max = {}, limit = {}",
        max,
        limit
    )
}
#[test]
fn xavier_weights_are_using_the_whole_limits() {
    let limit = (6.0 / (100 + 100) as f32).sqrt();
    let layer = Linear::with_init(100, 100, mg_nn::Init::Xavier);
    let params = layer.parameters();
    let max = params[0]
        .data()
        .data()
        .iter()
        .map(|x| x.abs())
        .fold(0.0, f32::max);
    assert!(
        (max - (limit * 0.7) > 0.0),
        "xavier probably dosnt use the whole range of data max = {}, limit = {}",
        max,
        limit
    )
}

#[test]
fn linear_new_use_he() {
    let xavier_limit = (6.0 / 200_f32).sqrt();
    let layer = Linear::new(100, 100);
    let params = layer.parameters();
    let max = params[0]
        .data()
        .data()
        .iter()
        .map(|x| x.abs())
        .fold(0.0, f32::max);
    assert!(
        (max > xavier_limit),
        "new probably dosnt use He max = {}, limit = {}",
        max,
        xavier_limit
    )
}
#[test]
fn tanh_matches_var_op() {
    let n = rand::random_range(1..10);
    let k = rand::random_range(1..10);
    let layer = Tanh;
    let var = Var::new(Tensor::rand(vec![n, k]));
    let out = layer.forward(&var);
    let out2 = var.tanh();
    assert_eq!(*out.data(), *out2.data());
}
#[test]
fn tanh_params_size_check() {
    let layer = Tanh;
    let params = layer.parameters();
    assert!(params.is_empty());
}
#[test]
fn sigmoid_matches_var_op() {
    let n = rand::random_range(1..10);
    let k = rand::random_range(1..10);
    let layer = Sigmoid;
    let var = Var::new(Tensor::rand(vec![n, k]));
    let out = layer.forward(&var);
    let out2 = var.sigmoid();
    assert_eq!(*out.data(), *out2.data());
}
#[test]
fn sigmoid_params_size_check() {
    let layer = Sigmoid;
    let params = layer.parameters();
    assert!(params.is_empty());
}
#[test]
fn relu_matches_var_op() {
    let n = rand::random_range(1..10);
    let k = rand::random_range(1..10);
    let layer = Relu;
    let var = Var::new(Tensor::rand(vec![n, k]));
    let out = layer.forward(&var);
    let out2 = var.relu();
    assert_eq!(*out.data(), *out2.data());
}
#[test]
fn relu_params_size_check() {
    let layer = Relu;
    let params = layer.parameters();
    assert!(params.is_empty());
}

#[test]
fn sequential_check() {
    let n = rand::random_range(1..10);
    let a = rand::random_range(1..10);
    let b = rand::random_range(1..10);
    let c = rand::random_range(1..10);

    let var = Var::new(Tensor::rand(vec![n, a]));
    let model = Sequential::new(vec![
        Box::new(Linear::new(a, b)),
        Box::new(Tanh),
        Box::new(Linear::new(b, c)),
    ]);
    let params = model.parameters();
    let output = model.forward(&var);
    assert_eq!(params.len(), 4);
    assert_eq!(output.data().rows(), n);
    assert_eq!(output.data().cols(), c);
}

#[test]
fn sequential_learns_xor() {
    let n_step = 3000;
    let lr = 2.0;
    //training set
    let xor_vec = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let target_vec = vec![0.0, 1.0, 1.0, 0.0];
    let xor = Var::new(Tensor::from_vec(xor_vec, vec![4, 2]));
    let target = Var::new(Tensor::from_vec(target_vec, vec![4, 1]));
    //2 layers
    let model = Sequential::new(vec![
        Box::new(Linear::new(2, 8)),
        Box::new(Tanh),
        Box::new(Linear::new(8, 1)),
        Box::new(Sigmoid),
    ]);
    let params = model.parameters();
    //training loop
    for i in 0..n_step {
        let output = model.forward(&xor);
        let loss = mse_loss(&output, &target);
        //reset grad
        for p in params.iter() {
            p.set_grad(0.0);
        }
        //backward
        loss.backward();
        for p in params.iter() {
            let delta = p.grad().scale(lr);
            p.apply_delta(&delta);
        }
        if i % 300 == 0 {
            println!("{i}: loss:{}", loss.data().get(vec![0, 0]));
        }
    }
    let output = model.forward(&xor);
    let loss = mse_loss(&output, &target);
    let final_loss = loss.data().get(vec![0, 0]);
    assert!(final_loss < 0.05, "final loss too high: {}", final_loss);
    for i in 0..4 {
        println!("{}", output.data().get(vec![i, 0]))
    }
}

#[test]
fn named_parameters_of_sequential_are_good_to_save_as_dot_safetensor_format() {
    let model = Sequential::new(vec![
        Box::new(Linear::new(4, 3)),
        Box::new(Relu),
        Box::new(Linear::new(3, 2)),
    ]);
    let params = model.named_parameters();
    let names = params.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>();
    assert_eq!(names, vec!["0.weight", "0.bias", "2.weight", "2.bias"]);
    assert_eq!(params[0].1.data().shape(), [4, 3]);
}

#[test]
fn save_then_load_give_the_same_outputs() {
    let a = Sequential::new(vec![
        Box::new(Linear::new(4, 3)),
        Box::new(Relu),
        Box::new(Linear::new(3, 2)),
    ]);
    let path = std::env::temp_dir().join("a.safetensors");
    let path = path.to_str().unwrap();
    a.save(path).unwrap();
    let b = Sequential::new(vec![
        Box::new(Linear::new(4, 3)),
        Box::new(Relu),
        Box::new(Linear::new(3, 2)),
    ]);
    b.load(path).unwrap();
    let x = Var::new(Tensor::rand(vec![5, 4]));
    assert_eq!(*a.forward(&x).data(), *b.forward(&x).data())
}

#[test]
fn load_in_a_different_architecture_fail() {
    let a = Sequential::new(vec![
        Box::new(Linear::new(4, 5)),
        Box::new(Relu),
        Box::new(Linear::new(5, 2)),
    ]);
    let path = std::env::temp_dir().join("b.safetensors");
    let path = path.to_str().unwrap();
    a.save(path).unwrap();
    let b = Sequential::new(vec![
        Box::new(Linear::new(4, 3)),
        Box::new(Relu),
        Box::new(Linear::new(3, 2)),
    ]);
    assert!(b.load(path).is_err());
}
#[test]
fn flip_horizontal_2_times_give_image() {
    let n = rand::random_range(1..3);
    let c = rand::random_range(1..3);
    let h = rand::random_range(1..5);
    let w = rand::random_range(1..5);
    let t = Tensor::rand([n, c, h, w]);
    let r = flip_horizontal(&flip_horizontal(&t, 1.0), 1.0);
    assert_eq!(r, t);
}
#[test]
fn flip_vertical_2_times_give_image() {
    let n = rand::random_range(1..3);
    let c = rand::random_range(1..3);
    let h = rand::random_range(1..5);
    let w = rand::random_range(1..5);
    let t = Tensor::rand([n, c, h, w]);
    let r = flip_vertical(&flip_vertical(&t, 1.0), 1.0);
    assert_eq!(r, t);
}
#[test]
fn norm_check() {
    let var = Var::new(Tensor::rand([2, 3, 8]));
    let layernorm = LayerNorm::new(8);
    let out = layernorm.forward(&var);
    for row in out.data().data().chunks(8) {
        let mean = row.iter().sum::<f32>() / row.len() as f32;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / row.len() as f32;
        assert!(mean.abs() < 1e-3);
        assert!((variance - 1.0).abs() < 1e-3);
    }
}
#[test]
fn norm_grad() {
    let t = Tensor::rand([2, 3, 8]);
    let w = Var::new(Tensor::rand([2, 3, 8]));
    let layernorm = LayerNorm::new(8);
    let error = check_grad(|v| layernorm.forward(v).mul_elem(&w).sum(), &t);
    assert!(error < 1e-2);
}
