//! # NEAT implementation
//!
//! # How it works
//!
//! NEAT allows the candidate to mutate its weight, but also its architecture, allowing complex architecture.
//! NEAT start with the most basic architecture, inputs linked to output, then add more and more complexity
//!
//! A genome is one candidate network, it contains
//!
//! - nodes (the list of node of the graph)
//! - connections (the list of ConnGene)
//!
//!
//! Node contains
//!
//! - id
//! - kind (input, output, bias, hidden)
//! - activation (the activation function, tanh, sin etc)
//!
//! [`genome::ConnGene`] contains
//!
//! - from (starting node)
//! - to (ending node)
//! - weight (connection weight)
//! - enabled (is the connection enabled or not)
//! - innovation (the innovation number, unique and common for every (from,to) tuple for crossover and compatibility distance)
//!
//!
//! # Examples
//!
//! Evolve networks on XOR for a few generations:
//!
//! ```
//! use mg_evo::neat::{config::NeatConfig, population::NeatPopulation};
//!
//! let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
//! let truths = [0.0, 1.0, 1.0, 0.0];
//!
//! let mut pop = NeatPopulation::new(50, 2, 1, NeatConfig::default());
//! for _ in 0..3 {
//!     // fitness must be >= 0: outputs are in ]-1, 1[, so the error is at most 16
//!     let fitness = pop.evaluate(|genome| {
//!         let error: f32 = inputs
//!             .iter()
//!             .zip(truths.iter())
//!             .map(|(x, t)| (genome.forward(x)[0] - t).powi(2))
//!             .sum();
//!         16.0 - error
//!     });
//!     pop.next_generation(&fitness);
//! }
//! assert_eq!(pop.genomes().len(), 50);
//! ```

pub mod config;
pub mod genome;
pub mod population;
pub mod species;
pub mod trainable;
