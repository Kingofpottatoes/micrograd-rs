use crate::genome::Genome;
use mg_tensor::with_rng;
use rand::RngExt;

pub struct Population {
    genomes: Vec<Genome>,
}

impl Population {
    pub fn rand(size: usize, layers: &[usize]) -> Population {
        let mut genomes = Vec::with_capacity(size);
        for _ in 0..size {
            genomes.push(Genome::rand(layers));
        }
        Population { genomes }
    }
    pub fn genomes(&self) -> &[Genome] {
        &self.genomes
    }
    pub fn next_generation(
        &self,
        fitness: &[f32],
        elite: usize,
        rate: f32,
        strength: f32,
    ) -> Population {
        assert_eq!(fitness.len(), self.genomes.len());
        let n = fitness.len();
        assert!(
            (0.0..=1.0).contains(&rate),
            "elite need to be between 1 and n"
        );
        let mut indices: Vec<usize> = (0..n).collect();
        let mut genomes = Vec::with_capacity(n);
        indices.sort_by(|&a, &b| fitness[b].partial_cmp(&fitness[a]).unwrap());
        for i in 0..elite {
            genomes.push(self.genomes[indices[i]].clone());
        }
        while genomes.len() < n {
            let k = with_rng(|rng| rng.random_range(0..elite));
            genomes.push(self.genomes[indices[k]].mutate(rate, strength));
        }
        Population { genomes }
    }
}
