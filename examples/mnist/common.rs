use micrograd_rs::nn::Sequential;
use micrograd_rs::nn::{LeakyRelu, Linear};

pub fn build_model() -> Sequential {
    Sequential::new(vec![
        Box::new(Linear::new(784, 1024)),
        Box::new(LeakyRelu::new(1e-1)),
        Box::new(Linear::new(1024, 10)),
    ])
}
