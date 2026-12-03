mod common;
use micrograd_rs::data::mnist::{load_images, load_labels};

use crate::common::build_model;
use mg_autograd::no_grad;
use micrograd_rs::prelude::*;

fn main() {
    let start = std::time::Instant::now();
    let test_images = load_images("data/mnist/t10k-images-idx3-ubyte");
    let test_labels = load_labels("data/mnist/t10k-labels-idx1-ubyte");
    let model = build_model();
    model.load("models/mnist.safetensors").unwrap();
    let output = no_grad(|| model.forward(&Var::new(test_images)));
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
}
