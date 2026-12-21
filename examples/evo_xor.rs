use mg_evo::ga::population::Population;
use mg_tensor::manual_seed;

fn main() {
    manual_seed(0);
    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let truths: [f32; 4] = [0.0, 1.0, 1.0, 0.0];
    let layers = [2, 4, 1];
    let mut pop = Population::rand(100, &layers);
    for i in 0..1000 {
        let mut fitness = Vec::with_capacity(100);
        for genome in pop.genomes() {
            let mut error = 0.0;
            for (send, truth) in inputs.iter().zip(truths.iter()) {
                let pred = genome.forward(send);
                error += (pred[0] - truth).powi(2);
            }
            fitness.push(-error);
        }
        pop = pop.next_generation(&fitness, 10, 0.1);
        if i % 100 == 0 {
            let best = fitness.iter().copied().fold(f32::MIN, f32::max);
            println!("fitness {}, sigma {}", best, pop.genomes()[0].sigma());
        }
    }
    for (send, _) in inputs.iter().zip(truths.iter()) {
        let pred = pop.genomes()[0].forward(send);
        println!("pred :{}", pred[0]);
    }
}
