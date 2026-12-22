use std::collections::HashSet;

use mg_autograd::Var;
use mg_evo::neat::{
    genome::{
        Activation, NeatGenome, crossover, ensure_innovation_is_above, innovation_number,
        reset_innovations,
    },
    species::{compatibility_distance, offspring_counts, speciate},
};
use mg_tensor::Tensor;

#[test]
fn innovation_number_give_the_same_if_they_are_equal() {
    let from = rand::random_range(0..10);
    let to = rand::random_range(0..10);
    assert_eq!(innovation_number(from, to), innovation_number(from, to))
}

#[test]
fn innovation_number_doesnt_give_the_same_if_they_are_not_equal() {
    let from = rand::random_range(0..10);
    let to = rand::random_range(0..10);
    let mut from2 = rand::random_range(0..10);
    let mut to2 = rand::random_range(0..10);
    while (from, to) == (from2, to2) {
        from2 = rand::random_range(0..10);
        to2 = rand::random_range(0..10);
    }
    assert_ne!(innovation_number(from, to), innovation_number(from2, to2))
}

#[test]
fn innovation_number_is_greater_after_a_reset() {
    let from = rand::random_range(0..10);
    let to = rand::random_range(0..10);
    let n = innovation_number(from, to);
    reset_innovations();
    assert!(n < innovation_number(from, to));
}
#[test]
fn neat_genome_new_give_the_right_number_of_nodes() {
    let n_inputs = rand::random_range(0..10);
    let n_outputs = rand::random_range(0..10);
    let g = NeatGenome::new(n_inputs, n_outputs);
    assert_eq!(g.nodes().len(), n_inputs + 1 + n_outputs)
}
#[test]
fn neat_genome_new_give_the_right_number_of_connections() {
    let n_inputs = rand::random_range(0..10);
    let n_outputs = rand::random_range(0..10);
    let g = NeatGenome::new(n_inputs, n_outputs);
    assert_eq!(g.connections().len(), (n_inputs + 1) * n_outputs)
}
#[test]
fn same_genome_give_same_innovation_number() {
    let g1 = NeatGenome::new(1, 2);
    let g2 = NeatGenome::new(1, 2);
    let g1_innovation_number: Vec<usize> =
        g1.connections().iter().map(|c| c.innovation()).collect();
    let g2_innovation_number: Vec<usize> =
        g2.connections().iter().map(|c| c.innovation()).collect();
    assert_eq!(g1_innovation_number, g2_innovation_number)
}
#[test]
fn neat_forward_unit_test() {
    let mut g1 = NeatGenome::new(1, 1);
    let innov1 = g1.connections()[0].innovation();
    let innov2 = g1.connections()[1].innovation();
    g1.set_weights(innov1, 2.0);
    g1.set_weights(innov2, 0.5);
    assert!((g1.forward(&[1.0])[0] - 2.5_f32.tanh()).abs() < 1e-4)
}
#[test]
fn add_node_mutation_splits_a_connection() {
    let mut g = NeatGenome::new(2, 1);
    g.add_node_mutation();
    assert_eq!(g.nodes().len(), 5);
    assert_eq!(g.connections().len(), 5);
    let disabled = g.connections().iter().filter(|c| !c.enabled()).count();
    assert_eq!(disabled, 1);
    let order = g.topological_order();
    let pos_hidden = order.iter().position(|&id| id == 4).unwrap();
    let pos_output = order.iter().position(|&id| id == 3).unwrap();
    assert!(
        pos_hidden < pos_output,
        "hidden node must come before output, order: {:?}",
        order
    );
    let out = g.forward(&[1.0, 0.0]);
    assert_eq!(out.len(), 1);
}
#[test]
fn neat_connection_mutation_doesnt_add_connection_if_full() {
    let mut g = NeatGenome::new(2, 1);
    let n_conn = g.connections().len();
    g.add_connection_mutation();
    assert_eq!(n_conn, g.connections().len());
}
#[test]
fn neat_connection_mutation_add_connection_if_not_full() {
    let mut g = NeatGenome::new(2, 1);
    let n_conn = g.connections().len();
    g.add_node_mutation();
    g.add_connection_mutation();
    assert!(n_conn < g.connections().len());
}
#[test]
fn neat_never_cycle() {
    let mut g = NeatGenome::new(2, 1);
    for _ in 0..20 {
        g.add_node_mutation();
        g.add_connection_mutation();
        assert_eq!(g.topological_order().len(), g.nodes().len());
    }
}
#[test]
fn neat_mutate_weight_0_rate_doesnt_change_anything() {
    let mut g = NeatGenome::new(2, 1);
    let g_before = g.clone();
    g.mutate_weights(0.0, 0.5);
    assert_eq!(g_before, g);
}
#[test]
fn neat_crossover_innovation_number_are_those_of_the_best_parent() {
    let mut g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 1);
    g1.add_node_mutation();
    g1.add_connection_mutation();
    let g = crossover(&g1, &g2);
    let g1_innovation_number: Vec<usize> =
        g1.connections().iter().map(|c| c.innovation()).collect();
    let g_innovation_number: Vec<usize> = g.connections().iter().map(|c| c.innovation()).collect();
    assert_eq!(g1_innovation_number, g_innovation_number);
}
#[test]
fn neat_compatibility_distance_of_himself_is_zero() {
    let g1 = NeatGenome::new(2, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    assert_eq!(0.0, compatibility_distance(&g1, &g1, c1, c2, c3));
}
#[test]
fn neat_compatibility_distance_is_symetrical() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    assert_eq!(
        compatibility_distance(&g1, &g2, c1, c2, c3),
        compatibility_distance(&g2, &g1, c1, c2, c3)
    )
}
#[test]
fn neat_compatibility_diastance_up_after_a_mutation() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut g3 = g1.clone();
    g3.add_node_mutation();
    assert!(
        compatibility_distance(&g3, &g2, c1, c2, c3) > compatibility_distance(&g2, &g1, c1, c2, c3)
    )
}
#[test]
fn compatibility_distance_handles_empty_genomes() {
    let g1 = NeatGenome::new(2, 0);
    let g2 = NeatGenome::new(2, 1);
    assert!(compatibility_distance(&g1, &g2, 1.0, 1.0, 0.4) > 0.0);
    assert!(compatibility_distance(&g2, &g1, 1.0, 1.0, 0.4) > 0.0);
    assert_eq!(compatibility_distance(&g1, &g1, 1.0, 1.0, 0.4), 0.0);
}
#[test]
fn neat_identical_genomes_give_one_species() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = g1.clone();
    let g3 = g1.clone();
    let g4 = g1.clone();
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut species = Vec::new();
    let genomes = vec![g1, g2, g3, g4];
    speciate(&genomes, &mut species, 3.0, c1, c2, c3);
    assert_eq!(species.len(), 1)
}
#[test]
fn neat_n_genomes_give_n_species_with_threshold_negative() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 1);
    let g3 = NeatGenome::new(2, 1);
    let g4 = NeatGenome::new(2, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut species = Vec::new();
    let genomes = vec![g1, g2, g3, g4];
    speciate(&genomes, &mut species, -3.0, c1, c2, c3);
    assert_eq!(species.len(), 4)
}
#[test]
fn neat_species_genomes_len_is_equal_to_genomes_len() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 2);
    let g3 = NeatGenome::new(3, 2);
    let g4 = NeatGenome::new(4, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut species = Vec::new();
    let genomes = vec![g1, g2, g3, g4];
    speciate(&genomes, &mut species, 3.0, c1, c2, c3);
    let species_genomes_n = species.iter().map(|s| s.members().len()).sum::<usize>();
    assert_eq!(species_genomes_n, 4)
}
#[test]
fn neat_offspring_count() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 2);
    let g3 = NeatGenome::new(3, 2);
    let g4 = NeatGenome::new(4, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut species = Vec::new();
    let genomes = vec![g1, g2, g3, g4];
    speciate(&genomes, &mut species, 3.0, c1, c2, c3);
    let fitness = (0..4)
        .map(|_| rand::random_range(0.0..10.0))
        .collect::<Vec<f32>>();
    assert_eq!(
        offspring_counts(&species, &fitness).iter().sum::<usize>(),
        4
    );
}
#[test]
fn activation_relu_check() {
    assert_eq!(Activation::Relu.apply(-2.0), 0.0)
}
#[test]
fn activation_identity_check() {
    assert_eq!(Activation::Identity.apply(3.0), 3.0)
}
#[test]
fn activation_sigmoid_check() {
    assert_eq!(Activation::Sigmoid.apply(0.0), 0.5)
}
#[test]
fn pruned_graph_forward_is_the_same_as_forward() {
    let mut g1 = NeatGenome::new(2, 1);
    for _ in 0..20 {
        g1.add_node_mutation();
        g1.add_connection_mutation();
    }
    let g2 = g1.pruned();
    let inputs = [1.0, 0.0];
    assert_eq!(g1.forward(&inputs), g2.forward(&inputs));
}
#[test]
fn ensure_innovation_is_above_check() {
    reset_innovations();
    ensure_innovation_is_above(100);
    let n = innovation_number(67, 670); // i know, silly :D
    assert!(n > 100);
    ensure_innovation_is_above(5);
    let n = innovation_number(69, 690);
    assert!(n > 100);
}
#[test]
fn offspring_counts_with_0_fitness_give_n_child() {
    let g1 = NeatGenome::new(2, 1);
    let g2 = NeatGenome::new(2, 1);
    let g3 = NeatGenome::new(2, 1);
    let g4 = NeatGenome::new(2, 1);
    let c1 = rand::random_range(0.0..10.0);
    let c2 = rand::random_range(0.0..10.0);
    let c3 = rand::random_range(0.0..10.0);
    let mut species = Vec::new();
    let genomes = vec![g1, g2, g3, g4];
    let fitness = [0.0; 4];
    speciate(&genomes, &mut species, -3.0, c1, c2, c3);
    let species_sizes = offspring_counts(&species, &fitness);
    assert!(species.len() > 1);
    let &max = species_sizes.iter().max().unwrap();
    let &min = species_sizes.iter().min().unwrap();
    assert!(max.abs_diff(min) <= 1);
    assert_eq!(species_sizes.iter().sum::<usize>(), 4)
}
#[test]
fn crossover_never_create_cycle() {
    let mut g1 = NeatGenome::new(2, 1);
    let mut g2 = NeatGenome::new(2, 1);
    for _ in 0..100 {
        g1.add_node_mutation();
        g2.add_node_mutation();
        g1.add_connection_mutation();
        g2.add_connection_mutation();
    }
    for _ in 0..100 {
        let g3 = crossover(&g1, &g2);
        assert_eq!(g3.topological_order().len(), g1.nodes().len());
        let g3 = crossover(&g2, &g1);
        assert_eq!(g3.topological_order().len(), g2.nodes().len());
    }
}
//---------------
// TRAINABLE NEAT
//---------------
#[test]
fn to_train_then_write_back_give_the_same_genome() {
    let mut g1 = NeatGenome::new(2, 1);
    for _ in 0..20 {
        g1.add_node_mutation();
        g1.add_connection_mutation();
        g1.mutate_activation(1.0)
    }
    let g2 = g1.to_trainable().write_back();
    assert_eq!(g1, g2);
}
#[test]
fn both_forward_give_the_same_result() {
    let mut g1 = NeatGenome::new(2, 1);
    for _ in 0..20 {
        g1.add_node_mutation();
        g1.add_connection_mutation();
        g1.mutate_activation(1.0)
    }
    let g2 = g1.to_trainable();
    let inputs2 = [
        Var::new(Tensor::from_vec(vec![1.0], [1, 1])),
        Var::new(Tensor::from_vec(vec![0.0], [1, 1])),
    ];
    let inputs = [1.0, 0.0];
    assert!((g1.forward(&inputs)[0] - g2.forward(&inputs2)[0].data().get([0, 0])).abs() < 1e-5);
}
#[test]
fn save_then_load_doenst_change_anything() {
    let mut g1 = NeatGenome::new(2, 1);
    for _ in 0..20 {
        g1.add_node_mutation();
        g1.add_connection_mutation();
        g1.mutate_activation(1.0)
    }
    let dir = std::env::temp_dir();
    g1.save(dir.join("genome_test.json").to_str().unwrap())
        .unwrap();
    let g2 = NeatGenome::load(dir.join("genome_test.json").to_str().unwrap()).unwrap();
    assert_eq!(g1, g2);
}
#[test]
fn same_cut_when_add_node_give_the_same_id() {
    let mut g1 = NeatGenome::new(0, 1);
    let mut g2 = g1.clone();
    g1.add_node_mutation();
    g2.add_node_mutation();
    assert_eq!(g1, g2)
}
#[test]
fn nodes_never_have_the_same_id_if_they_are_different() {
    let mut g1 = NeatGenome::new(0, 1);
    let mut g2 = g1.clone();
    for _ in 0..20 {
        g1.add_node_mutation();
        g1.add_connection_mutation();
        g2.add_node_mutation();
        g2.add_connection_mutation();
    }
    for _ in 0..20 {
        let mut g3 = crossover(&g1, &g2);
        let mut g4 = crossover(&g2, &g1);
        for _ in 0..20 {
            g3.add_node_mutation();
            g3.add_connection_mutation();
            g4.add_node_mutation();
            g4.add_connection_mutation();
            let nodeid3 = g3
                .nodes()
                .iter()
                .map(|n| n.id())
                .collect::<HashSet<usize>>();
            let nodeid4 = g4
                .nodes()
                .iter()
                .map(|n| n.id())
                .collect::<HashSet<usize>>();
            assert_eq!(nodeid3.len(), g3.nodes().len());
            assert_eq!(nodeid4.len(), g4.nodes().len());
        }
    }
}
