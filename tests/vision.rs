use micrograd_rs::tensor::Tensor;
use micrograd_rs::vision::extract_windows;

#[test]
#[should_panic(expected = "extract_windows")]
fn extract_windows_reject_images_batches() {
    let images = Tensor::fill([2, 1, 4, 4], 0.0);
    extract_windows(&images, 2, 2); //should panic
}
