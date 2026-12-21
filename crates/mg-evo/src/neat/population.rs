use crate::neat::{
    config::NeatConfig,
    genome::{NeatGenome, crossover, reset_innovations},
    species::{Species, offspring_counts, speciate},
};
use mg_tensor::with_rng;
use rand::RngExt;
use rayon::prelude::*;

pub struct NeatPopulation {
    genomes: Vec<NeatGenome>,
    species: Vec<Species>,
    threshold: f32,
    config: NeatConfig,
}

impl NeatPopulation {
    pub fn new(
        n_pop: usize,
        n_inputs: usize,
        n_outputs: usize,
        config: NeatConfig,
    ) -> NeatPopulation {
        config.validate();
        let mut genomes = Vec::with_capacity(n_pop);
        for _ in 0..n_pop {
            genomes.push(NeatGenome::new(n_inputs, n_outputs));
        }
        let species = Vec::new();
        NeatPopulation {
            genomes,
            species,
            threshold: config.threshold_init,
            config,
        }
    }
    pub fn genomes(&self) -> &[NeatGenome] {
        &self.genomes
    }
    pub fn genomes_mut(&mut self) -> &mut [NeatGenome] {
        &mut self.genomes
    }
    pub fn species(&self) -> &[Species] {
        &self.species
    }
    pub fn species_count(&self) -> usize {
        self.species.len()
    }
    ///fitness value must be positive or null, Nan value are treated as 0
    pub fn next_generation(&mut self, fitness: &[f32]) {
        assert_eq!(
            fitness.len(),
            self.genomes.len(),
            "next generation: fitness len dosnt match genomes len"
        );
        let fitness: Vec<f32> = fitness
            .iter()
            .map(|&f| if f.is_nan() { 0.0 } else { f })
            .collect();
        reset_innovations();
        speciate(
            &self.genomes,
            &mut self.species,
            self.threshold,
            self.config.c1,
            self.config.c2,
            self.config.c3,
        );
        let counts = offspring_counts(&self.species, &fitness);
        let mut children = Vec::with_capacity(counts.iter().sum::<usize>());
        if self.species.len() < self.config.target_species {
            self.threshold -= self.config.threshold_step;
        }
        if self.species.len() > self.config.target_species {
            self.threshold += self.config.threshold_step;
        }
        self.threshold = self.threshold.max(self.config.threshold_min);
        for (specie, &count) in self.species.iter().zip(counts.iter()) {
            if count == 0 {
                continue;
            }
            let mut members = specie.members().to_vec();
            members.sort_by(|&a, &b| fitness[b].partial_cmp(&fitness[a]).unwrap());
            children.push(self.genomes[members[0]].clone());
            let parents_i = ((members.len() as f32 * self.config.survival_ratio)
                .ceil()
                .max(1.0) as usize)
                .min(members.len());
            for _ in 0..count - 1 {
                let (p1, p2, do_crossover, add_node, add_connection) = with_rng(|rng| {
                    (
                        rng.random_range(0..parents_i),
                        rng.random_range(0..parents_i),
                        rng.random_bool(self.config.crossover_prob as f64),
                        rng.random_bool(self.config.add_node_prob as f64),
                        rng.random_bool(self.config.add_connection_prob as f64),
                    )
                });
                let mut child = if do_crossover {
                    if fitness[members[p1]] > fitness[members[p2]] {
                        crossover(&self.genomes[members[p1]], &self.genomes[members[p2]])
                    } else {
                        crossover(&self.genomes[members[p2]], &self.genomes[members[p1]])
                    }
                } else {
                    self.genomes[members[p1]].clone()
                };
                if add_node {
                    child.add_node_mutation();
                }
                if add_connection {
                    child.add_connection_mutation();
                }
                child.mutate_activation(self.config.activation_mutation_rate);
                child.mutate_weights(self.config.weight_mutation_rate, self.config.weight_sigma);
                children.push(child);
            }
        }
        self.genomes = children;
    }
    ///you should NEVER mutate genome in the closure, because innovation numbers and RNG are per thread so this would create duplicate innovation numbers and break reproducibility
    pub fn evaluate<T: Send>(&self, fitness_fn: impl Fn(&NeatGenome) -> T + Sync) -> Vec<T> {
        self.genomes.par_iter().map(&fitness_fn).collect()
    }
}
