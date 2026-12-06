
use micrograd_rs::nn::Sequential;
use micrograd_rs::nn::{Linear,LeakyRelu};

pub fn build_model() -> Sequential {
    Sequential::new(vec![
        Box::new(Linear::new(784, 128)),
        Box::new(LeakyRelu::new(1e-1)),
        Box::new(Linear::new(128, 10)),
    ])
}
