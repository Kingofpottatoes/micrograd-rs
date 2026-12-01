use micrograd_rs::autograd::Var;
use micrograd_rs::visualizer::plot_weights;
use micrograd_rs::{
    data::mnist::{load_images, load_labels},
    nn::{Linear, Module, Relu, Sequential},
};

fn main() {
    let start = std::time::Instant::now();
    let test_images = load_images("data/mnist/t10k-images-idx3-ubyte");
    let test_labels = load_labels("data/mnist/t10k-labels-idx1-ubyte");
    let model = Sequential::new(vec![
        Box::new(Linear::new(784, 128)),
        Box::new(Relu),
        Box::new(Linear::new(128, 10)),
    ]);
    model.load("models/mnist.safetensors").unwrap();
    let output = model.forward(&Var::new(test_images));
    let pred = output.data().argmax_rows();
    println!("{:?}", start.elapsed());
    let truth = test_labels;
    let corrects = pred
        .iter()
        .zip(truth.iter())
        .filter(|(a, b)| a == b)
        .count();
    let accuracy = corrects as f32 / (truth.len()) as f32;
    println!("accuracy: {accuracy}");
    plot_weights(
        &model.parameters()[0].data(),
        128,
        "plot_results/weights.png",
    )
    .unwrap();
}
