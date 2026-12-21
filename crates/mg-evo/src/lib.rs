//! Neuroevolution and NEAT implementation.
//!
//! This crate uses neuroevolution, by using a fitness function to evaluate genomes instead of gradient
//!
//! # Modules
//!
//! - [`neat`]: the NEAT implementation with species and crossover
//! - [`es`]: the OpenAI-ES implementation
//! - [`ga`]: Genetic algorithm implementation

pub mod es;
pub mod ga;
pub mod neat;
