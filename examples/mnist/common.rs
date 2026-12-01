use micrograd_rs::nn::Sequential;
use micrograd_rs::nn::{Linear, Relu};

pub fn build_model() -> Sequential {
    Sequential::new(vec![
        Box::new(Linear::new(784, 128)),
        Box::new(Relu),
        Box::new(Linear::new(128, 10)),
    ])
}
