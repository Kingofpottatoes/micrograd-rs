use mg_autograd::{Var, no_grad};
use mg_tensor::Tensor;

pub fn predict_with_threshold(probs: &Tensor, class: usize, threshold: f32) -> Vec<usize> {
    assert_eq!(
        probs.shape()[1],
        2,
        "predict_with_threshold: only binary classification is supported"
    );
    assert!(
        class == 0 || class == 1,
        "predict_with_threshold: class should be equal to 1 or 0"
    );
    let mut classes = Vec::new();
    for &img_proba in probs.data().iter().skip(class).step_by(2) {
        if img_proba >= threshold {
            classes.push(class);
        } else {
            classes.push((class + 1) % 2);
        } //since we are in binary classification, if class=1 : class+1 = 0,
        //else if class=0 : class+1=1. so the opposite.
    }
    classes
}

pub fn accuracy(preds: &[usize], truth: &[usize]) -> f32 {
    assert_eq!(
        preds.len(),
        truth.len(),
        "accuracy: you dont have the same number of prediction and truth table"
    );
    let mut valid = 0;
    let n = preds.len();
    for (pred, truth) in preds.iter().zip(truth.iter()) {
        if truth == pred {
            valid += 1;
        }
    }
    valid as f32 / n as f32
}

pub fn confusion_matrix(preds: &[usize], truths: &[usize], n_classes: usize) -> Vec<Vec<usize>> {
    assert_eq!(
        preds.len(),
        truths.len(),
        "confuson: you dont have the same number of prediction and truth table"
    );
    let mut m = vec![vec![0; n_classes]; n_classes];
    for (&pred, &truth) in preds.iter().zip(truths.iter()) {
        assert!(
            pred < n_classes,
            "confuson:a prediction is out of the classes selection"
        );
        m[truth][pred] += 1;
    }
    m
}
///return 0 if there is no true example of the class
pub fn recall(matrix: &[Vec<usize>], class: usize) -> f32 {
    assert!(class < matrix.len(), "recall: class is out of matrix");
    let line = &matrix[class];
    let sum: usize = line.iter().sum();
    if sum == 0 {
        return 0.0;
    }
    matrix[class][class] as f32 / sum as f32
}
///return 0 if model never predict this class
pub fn precision(matrix: &[Vec<usize>], class: usize) -> f32 {
    assert!(class < matrix.len(), "precision: class is out of matrix");
    let sum: usize = matrix.iter().map(|row| row[class]).sum();
    if sum == 0 {
        return 0.0;
    }
    matrix[class][class] as f32 / sum as f32
}

pub fn evaluate_loss(n_batches: usize, mut batch_loss: impl FnMut() -> Var) -> f32 {
    assert!(
        n_batches >= 1,
        "evaluate_loss: n_batches should be positive"
    );
    no_grad(|| {
        let mut sum_loss = 0.0;
        for _ in 0..n_batches {
            sum_loss += batch_loss().data().get([0, 0])
        }
        sum_loss / n_batches as f32
    })
}
