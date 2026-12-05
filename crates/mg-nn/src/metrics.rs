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
