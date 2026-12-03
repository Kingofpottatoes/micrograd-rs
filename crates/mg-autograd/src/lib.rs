//! Reverse-mode automatic differentiation on [`mg_tensor::Tensor`].
//!
//! This crate turns Tensor computations into a graph that can compute its own gradients.
//! Every high level abstraction is based on [`Var`].
//!
//! # How it works
//!
//! A [`Var`] wraps a tensor and remembers how it was created:
//!
//! - its **data** (the forward value),
//! - its **grad** (filled by [`Var::backward`]),
//! - the [`Op`](ops::Op) that produced it, and the input `Var`s (its children).
//!
//! Gradients are accumulated, you should reset gradients between training steps.
//!
//! # Writing your own operation
//!
//! Operations are open: implement the [`Op`](ops::Op) trait and plug it into the
//! graph with [`Var::apply`]. An op only works on plain tensors: it computes its
//! output in `forward`, and returns one gradient per input in `backward`.
//!
//! # Modules
//!
//! - [`ops`]: the [`Op`](ops::Op) trait and the built-in operations
//!   (element-wise, matrix, activations, reductions, cross-entropy).
//! - [`Var`]: the graph node.

pub mod ops;
mod var;
pub use var::Var;
pub use var::no_grad;
