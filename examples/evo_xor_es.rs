use mg_evo::{es::OpenAiEs, ga::genome::Genome};
use mg_tensor::manual_seed;

fn main() {
    manual_seed(0);
    std::fs::create_dir_all("plot_results").unwrap();
    let inputs = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let truths: [f32; 4] = [0.0, 1.0, 1.0, 0.0];
    let layers = [2, 4, 1];
    let mut pop = OpenAiEs::new(&layers, 50, 0.1, 0.03);
    for i in 0..1000 {
        let mut fitness = Vec::with_capacity(100);
        let candidates = pop.ask();
        for genome in candidates {
            let mut error = 0.0;
            for (send, truth) in inputs.iter().zip(truths.iter()) {
                let pred = genome.forward(send);
                error += (pred[0] - truth).powi(2);
            }
            fitness.push(-error);
        }
        pop.tell(&fitness);
        if i % 100 == 0 {
            println!("fitness {:?}", calc_fitness(pop.center(), &inputs, &truths));
        }
    }
    for (send, _) in inputs.iter().zip(truths.iter()) {
        let pred = pop.center().forward(send);
        println!("pred :{}", pred[0]);
    }
}

pub fn calc_fitness(genome: Genome, inputs: &[[f32; 2]], truths: &[f32]) -> f32 {
    let mut error = 0.0;
    for (send, truth) in inputs.iter().zip(truths.iter()) {
        let pred = genome.forward(send);
        error += (pred[0] - truth).powi(2);
    }
    error
}
