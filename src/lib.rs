//! A small deep learning library written from scratch in Rust.
//!
//! `micrograd-rs` started as a Rust project to understand both AI and low-level languages better.
//! I plan to keep improving it and update it often.
//!
//! This crate is a facade: it re-exports the workspace crates under one name.
//!
//! | Module | Crate | Contents |
//! |---|---|---|
//! | [`tensor`] | `mg-tensor` | N-dimensional `f32` tensors |
//! | [`autograd`], [`ops`] | `mg-autograd` | `Var`, the `Op` trait, gradients |
//! | [`nn`], [`loss`], [`optimizer`], [`data`], [`io`] | `mg-nn` | layers, losses, SGD/Adam, data loading, save/load |
//! | `evo`| `mg-evo` | NEAT (with gradient fine-tuning), GA, OpenAI-ES |
//! | `visualizer` | `mg-viz` | plots (feature `viz`) |
//!
//! Most programs only need the [`prelude`]:
//!
//! ```
//! use micrograd_rs::prelude::*;
//! ```
//! # Example
//!
//! Train a small network on XOR:
//!
//! ```
//! use micrograd_rs::prelude::*;
//!
//!
//! let n_step = 3000;
//! let lr = 2.0;
//! //training set
//! let xor_vec = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
//! let target_vec = vec![0.0, 1.0, 1.0, 0.0];
//! let xor = Var::new(Tensor::from_vec(xor_vec, vec![4, 2]));
//! let target = Var::new(Tensor::from_vec(target_vec, vec![4, 1]));
//! //2 layers
//! let model = Sequential::new(vec![
//!     Box::new(Linear::with_init(2, 4, Init::Xavier)),
//!     Box::new(Tanh),
//!     Box::new(Linear::with_init(4, 1, Init::Xavier)),
//!     Box::new(Sigmoid),
//! ]);
//! let mut sgd = Sgd::new(model.parameters(), lr);
//! let first_loss = bce_loss(&model.forward(&xor), &target).data().get(vec![0, 0]);
//! //training loop
//! for i in 0..n_step {
//!     let output = model.forward(&xor);
//!     let loss = bce_loss(&output, &target);
//!     //reset grad
//!     sgd.zero_grad();
//!     //backward
//!     loss.backward();
//!     sgd.step();
//!     if i % 300 == 0 {
//!         println!("{i}: loss:{}", loss.data().get([0, 0]));
//!     }
//! }
//! let output = model.forward(&xor);
//! let loss = bce_loss(&output, &target).data().get([0, 0]);
//! assert!(loss < first_loss);
//! println!("loss:{}", loss);
//! for i in 0..4 {
//!     println!("{}", output.data().get(vec![i, 0]))
//! }
//!
//!
//! ```
//!
//! More complete programs (MNIST training and evaluation, decision boundaries)
//! are in the `examples/` folder of the repository.

pub use mg_autograd as autograd;
pub use mg_autograd::ops;
pub use mg_evo as evo;
pub use mg_nn as nn;
pub use mg_nn::{data, io, loss, metrics, optimizer, vision};
pub mod scalar;
pub use mg_tensor as tensor;
#[cfg(feature = "viz")]
pub use mg_viz as visualizer;
pub mod prelude {
    pub use crate::autograd::Var;
    pub use crate::autograd::no_grad;
    pub use crate::loss::{bce_loss, cross_entropy_loss, mse_loss};
    pub use crate::nn::{
        AvgPool2d, BatchNorm2d, Conv2d, Dropout, Flatten, Init, LeakyRelu, Linear, MaxPool2d,
        Module, Relu, Sequential, Sigmoid, Tanh,
    };
    pub use crate::optimizer::{Adam, Optimizer, Sgd};
    pub use crate::tensor::Tensor;
}
