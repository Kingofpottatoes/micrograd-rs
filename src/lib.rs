pub use mg_autograd as autograd;
pub use mg_autograd::ops;
pub use mg_nn as nn;
pub use mg_nn::{data, io, loss, optimizer};
pub mod scalar;
pub use mg_tensor as tensor;
#[cfg(feature = "viz")]
pub use mg_viz as visualizer;
pub mod prelude {
    pub use crate::autograd::Var;
    pub use crate::loss::{bce_loss, cross_entropy_loss, mse_loss};
    pub use crate::nn::{Init, Linear, Module, Relu, Sequential, Sigmoid, Tanh};
    pub use crate::optimizer::{Adam, Optimizer, Sgd};
    pub use crate::tensor::Tensor;
}
