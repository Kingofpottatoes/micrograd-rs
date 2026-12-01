pub use mg_autograd as autograd;
pub use mg_autograd::ops;
pub use mg_nn as nn;
pub use mg_nn::{data, io, loss, optimizer};
pub mod scalar;
pub use mg_tensor as tensor;
#[cfg(feature = "viz")]
pub use mg_viz as visualizer;
