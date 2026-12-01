use micrograd_rs::loss::mse_loss;
use micrograd_rs::{
    autograd::Var,
    nn::{Linear, Module, Relu, Sequential, Sigmoid, Tanh},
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
    let limit = (6.0 / 100 as f32).sqrt();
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
    let xavier_limit = (6.0 / 200 as f32).sqrt();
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
