use micrograd_rs::nn::Sequential;
use micrograd_rs::nn::{LeakyRelu, Linear};
use micrograd_rs::prelude::*;
use micrograd_rs::visualizer::to_dot;

fn main() {
    std::fs::create_dir_all("plot_results").unwrap();
    let model = Sequential::new(vec![
        Box::new(Linear::new(4, 16)),
        Box::new(LeakyRelu::new(1e-1)),
        Box::new(Linear::new(16, 1)),
    ]);
    let input = Var::new(Tensor::rand([1, 4]));
    let output = model.forward(&input);
    let graph = to_dot(&output);
    std::fs::write("plot_results/graph.dot", graph).unwrap();
}
