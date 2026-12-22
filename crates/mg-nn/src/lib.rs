//! Neural network building blocks: layers, losses, optimizers, data and model saving.
//!
//! This crate contains all the useful things to build a model, from layers creation to loss and data management
//!
//!
//!
//! # Modules
//!
//! - [`io`]: all operation to save or load a model in .safetensor (compatible with PyTorch / Hugging Face)
//! - [`data`]: specific data loading for mnist, batching and one_hot
//! - [`loss`]: all loss computation function
//! - [`Module`]: common trait of layers
//! - [Linear], [Sequential], [Relu], [Tanh], [Sigmoid], [Init], all currently implemented layers
//! - [`optimizer`]: how parameters are updated from their gradients (SGD, Adam)
//!
pub mod attention;
pub mod data;
pub mod io;
mod layers;
pub mod loss;
pub mod metrics;
pub mod optimizer;
pub mod vision;
pub use layers::*;
