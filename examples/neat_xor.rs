use mg_evo::neat::{config::NeatConfig, genome::NeatGenome, population::NeatPopulation};
use mg_tensor::manual_seed;

fn main() {
    manual_seed(0);
    std::fs::create_dir_all("plot_results").unwrap();
    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]; //inputs data
    let truths: [f32; 4] = [0.0, 1.0, 1.0, 0.0]; //expected output
    let config = NeatConfig::default();
    let mut pop = NeatPopulation::new(150, 2, 1, config);
    let mut best_genome = NeatGenome::new(0, 0);
    let mut best_fitness = f32::NEG_INFINITY;
    for i in 0..1000 {
        let mut fitness = Vec::with_capacity(100);
        for genome in pop.genomes() {
            let mut error = 0.0;
            for (send, truth) in inputs.iter().zip(truths.iter()) {
                let pred = genome.forward(send);
                error += (pred[0] - truth).powi(2);
            }
            let g_fitness = 16.0 - error;
            if (g_fitness) > best_fitness {
                best_fitness = g_fitness;
                best_genome = genome.clone();
            }
            fitness.push(g_fitness);
        }
        pop.next_generation(&fitness);
        if i % 100 == 0 {
            let best = fitness.iter().copied().fold(f32::MIN, f32::max);
            println!("fitness {}, species {}", best, pop.species_count());
        }
    }
    for (send, _) in inputs.iter().zip(truths.iter()) {
        let pred = best_genome.forward(send);
        println!("pred :{}", pred[0]);
    }
    let graph = best_genome.pruned().to_dot();
    std::fs::write("plot_results/graph_neat.dot", graph).unwrap();
}
