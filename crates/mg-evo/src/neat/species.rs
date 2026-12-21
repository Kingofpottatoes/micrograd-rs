use mg_tensor::with_rng;
use rand::RngExt;

use crate::neat::genome::NeatGenome;
use std::collections::HashMap;

pub fn compatibility_distance(a: &NeatGenome, b: &NeatGenome, c1: f32, c2: f32, c3: f32) -> f32 {
    let mut innovation_table_a = HashMap::new();
    let mut innovation_table_b = HashMap::new();
    for conn in a.connections().iter() {
        innovation_table_a.insert(conn.innovation(), conn);
    }
    for conn in b.connections().iter() {
        innovation_table_b.insert(conn.innovation(), conn);
    }
    if a.connections.is_empty() && b.connections.is_empty() {
        return 0.0;
    }
    let a_max_innovation = a.connections().iter().map(|a| a.innovation()).max();
    let b_max_innovation = b.connections().iter().map(|a| a.innovation()).max();
    let mut excess = 0;
    let mut disjoint = 0;
    let mut matching = 0;
    let mut weight_diff_sum = 0.0;
    for conn in a.connections() {
        if let Some(&cb) = innovation_table_b.get(&conn.innovation()) {
            matching += 1;
            weight_diff_sum += (conn.weight() - cb.weight()).abs();
        } else if b_max_innovation.is_none_or(|b_max| conn.innovation > b_max) {
            excess += 1;
        } else {
            disjoint += 1;
        }
    }
    for conn in b.connections() {
        if !innovation_table_a.contains_key(&conn.innovation()) {
            if a_max_innovation.is_none_or(|a_max| conn.innovation > a_max) {
                excess += 1;
            } else {
                disjoint += 1;
            }
        }
    }
    let n = (a.connections().len().max(b.connections().len()) as f32).max(1.0);
    let w = if matching != 0 {
        weight_diff_sum / matching as f32
    } else {
        0.0
    };
    (c1 * excess as f32) / n + (c2 * disjoint as f32) / n + c3 * w
}

#[derive(Debug, Clone)]
pub struct Species {
    representative: NeatGenome,
    members: Vec<usize>,
}

impl Species {
    pub fn members(&self) -> &[usize] {
        &self.members
    }
}
pub fn speciate(
    genomes: &[NeatGenome],
    species: &mut Vec<Species>,
    threshold: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) {
    for specie in species.iter_mut() {
        specie.members.clear();
    }
    for (i, genome) in genomes.iter().enumerate() {
        let mut placed = false;
        for specie in species.iter_mut() {
            if compatibility_distance(genome, &specie.representative, c1, c2, c3) < threshold {
                specie.members.push(i);
                placed = true;
                break;
            }
        }
        if !placed {
            species.push(Species {
                representative: genome.clone(),
                members: vec![i],
            });
        }
    }
    species.retain(|specie| !specie.members.is_empty());
    with_rng(|rng| {
        for specie in species.iter_mut() {
            let k = rng.random_range(0..specie.members.len());
            specie.representative = genomes[specie.members[k]].clone();
        }
    });
}

pub fn offspring_counts(species: &[Species], fitness: &[f32]) -> Vec<usize> {
    if species.is_empty() {
        return Vec::new();
    }
    let mut means = Vec::new();
    let mut species_pop_size = Vec::new();
    let mut pop_size = 0;
    for specie in species.iter() {
        let mut fitness_mean = 0.0;
        for &i in specie.members.iter() {
            fitness_mean += fitness[i];
        }
        fitness_mean /= specie.members.len() as f32;
        pop_size += specie.members.len();
        means.push(fitness_mean);
    }
    let mut total = means.iter().sum::<f32>();
    if total == 0.0 {
        means = vec![1.0; means.len()];
        total = means.len() as f32;
    }
    for mean in means.iter() {
        species_pop_size.push(((mean / total) * pop_size as f32).round() as usize);
    }
    let specie_pop_size_sum = species_pop_size.iter().sum::<usize>();
    let mut best_index = 0;
    let mut best_mean = means[best_index];
    for (i, mean) in means.iter().enumerate() {
        if *mean > best_mean {
            best_index = i;
            best_mean = *mean
        }
    }
    if specie_pop_size_sum < pop_size {
        species_pop_size[best_index] += pop_size - specie_pop_size_sum;
    } else if specie_pop_size_sum > pop_size {
        species_pop_size[best_index] -= specie_pop_size_sum - pop_size;
    }
    species_pop_size
}
