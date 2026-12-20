use mg_autograd::Var;
use mg_evo::neat::{
    config::NeatConfig, genome::NeatGenome, population::NeatPopulation, trainable::fine_tune,
};
use mg_nn::{
    loss::mse_loss,
    optimizer::{Adam, Optimizer},
};
use mg_tensor::Tensor;
use mg_tensor::manual_seed;

fn main() {
    let lamarckian = false;
    manual_seed(0);
    std::fs::create_dir_all("plot_results").unwrap();
    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]; //inputs data
    let truths: [f32; 4] = [0.0, 1.0, 1.0, 0.0]; //expected output
    let config = NeatConfig::default();
    let mut pop = NeatPopulation::new(150, 2, 1, config);
    let mut best_genome = NeatGenome::new(0, 0);
    let mut best_fitness = f32::NEG_INFINITY;
    let x1 = Var::new(Tensor::from_vec(
        inputs.iter().map(|a| a[0]).collect(),
        [4, 1],
    ));
    let x2 = Var::new(Tensor::from_vec(
        inputs.iter().map(|a| a[1]).collect(),
        [4, 1],
    ));
    let target = Var::new(Tensor::from_vec(truths.to_vec(), [4, 1]));
    let start = std::time::Instant::now();
    for i in 0..100 {
        let mut trained_genomes = Vec::new();
        //finding the best architecture
        let mut fitness = Vec::with_capacity(100);
        let results = pop.evaluate(|genome| {
            let x1 = Var::new(Tensor::from_vec(
                inputs.iter().map(|a| a[0]).collect(),
                [4, 1],
            ));
            let x2 = Var::new(Tensor::from_vec(
                inputs.iter().map(|a| a[1]).collect(),
                [4, 1],
            ));
            let target = Var::new(Tensor::from_vec(truths.to_vec(), [4, 1]));
            let trained = fine_tune(
                genome,
                &[x1.clone(), x2.clone()],
                |out| mse_loss(&out[0], &target),
                20,
                0.05,
            );
            let mut error = 0.0;
            for (send, truth) in inputs.iter().zip(truths.iter()) {
                let pred = trained.forward(send);
                error += (pred[0] - truth).powi(2);
            }
            let g_fitness = 16.0 - error;
            (g_fitness, trained)
        });
        for (g_fitness, trained) in results {
            if g_fitness > best_fitness {
                best_fitness = g_fitness;
                best_genome = trained.clone();
            }
            fitness.push(g_fitness);
            trained_genomes.push(trained);
        }
        if lamarckian {
            for (genome, trained) in pop.genomes_mut().iter_mut().zip(trained_genomes) {
                *genome = trained;
            }
        }
        pop.next_generation(&fitness);
        if i % 50 == 0 {
            let best = fitness.iter().copied().fold(f32::MIN, f32::max);
            println!("fitness {}, species {}", best, pop.species_count());
        }
    }
    for (send, _) in inputs.iter().zip(truths.iter()) {
        let pred = best_genome.forward(send);
        println!("pred :{}", pred[0]);
    }
    let best_genome = best_genome.pruned();
    std::fs::write("plot_results/graph_neat.dot", best_genome.to_dot()).unwrap();
    let trainable = best_genome.to_trainable();
    println!(
        "trainable 0 : {:?}",
        trainable.forward(&[x1.clone(), x2.clone()])[0].data()
    );
    let mut adam = Adam::new(trainable.parameters(), 0.05);
    for i in 0..1000 {
        let outputs = trainable.forward(&[x1.clone(), x2.clone()]);
        let loss = mse_loss(&outputs[0], &target);
        adam.zero_grad();
        loss.backward();
        adam.step();
        if i % 100 == 0 {
            println!("loss: {}", loss.data().get([0, 0]));
        }
    }
    let trained = trainable.write_back();
    let mut error = 0.0;
    for (send, truth) in inputs.iter().zip(truths.iter()) {
        let pred = trained.forward(send);
        println!("output: {:?}", pred);
        error += (pred[0] - truth).powi(2);
    }
    println!("{:?}", start.elapsed());
    let g_fitness = 16.0 - error;
    println!("before {best_fitness}, after:{g_fitness}");
}
