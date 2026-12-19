use mg_tensor::with_rng;
use rand::RngExt;

use crate::neat::{
    genome::{NeatGenome, crossover, reset_innovations},
    species::{Species, offspring_counts, speciate},
};

const THRESHOLD_STEP: f32 = 0.3;

pub struct NeatPopulation {
    genomes: Vec<NeatGenome>,
    species: Vec<Species>,
    threshold: f32,
    target_species: usize,
}

impl NeatPopulation {
    pub fn new(
        n_pop: usize,
        n_inputs: usize,
        n_outputs: usize,
        target_species: usize,
    ) -> NeatPopulation {
        let mut genomes = Vec::with_capacity(n_pop);
        for _ in 0..n_pop {
            genomes.push(NeatGenome::new(n_inputs, n_outputs));
        }
        let species = Vec::new();
        NeatPopulation {
            genomes,
            species,
            threshold: 3.0,
            target_species,
        }
    }
    pub fn genomes(&self) -> &[NeatGenome] {
        &self.genomes
    }
    pub fn species(&self) -> &[Species] {
        &self.species
    }
    pub fn species_count(&self) -> usize {
        self.species.len()
    }
    pub fn next_generation(&mut self, fitness: &[f32]) {
        assert_eq!(
            fitness.len(),
            self.genomes.len(),
            "next generation: fitness len dosnt match genomes len"
        );
        reset_innovations();
        speciate(
            &self.genomes,
            &mut self.species,
            self.threshold,
            1.0,
            1.0,
            0.4,
        );
        let counts = offspring_counts(&self.species, fitness);
        let mut children = Vec::with_capacity(counts.iter().sum::<usize>());
        if self.species.len() < self.target_species {
            self.threshold -= THRESHOLD_STEP;
        }
        if self.species.len() > self.target_species {
            self.threshold += THRESHOLD_STEP;
        }
        self.threshold = self.threshold.max(THRESHOLD_STEP);
        for (specie, &count) in self.species.iter().zip(counts.iter()) {
            if count == 0 {
                continue;
            }
            let mut members = specie.members().to_vec();
            members.sort_by(|&a, &b| fitness[b].partial_cmp(&fitness[a]).unwrap());
            children.push(self.genomes[members[0]].clone());
            let parents_i = members.len().div_ceil(2);
            for _ in 0..count - 1 {
                let (p1, p2, do_crossover, add_node, add_connection) = with_rng(|rng| {
                    (
                        rng.random_range(0..parents_i),
                        rng.random_range(0..parents_i),
                        rng.random_bool(0.75),
                        rng.random_bool(0.03),
                        rng.random_bool(0.05),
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
                child.mutate_activation(0.1);
                child.mutate_weights(0.8, 0.5);
                children.push(child);
            }
        }
        self.genomes = children;
    }
}
