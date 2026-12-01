use micrograd_rs::io::safetensors::save;
use micrograd_rs::tensor::Tensor;
use safetensors::{Dtype, SafeTensors};

/// Build a unique path in the system temp dir (tests run in parallel).
fn temp_path(name: &str) -> String {
    std::env::temp_dir()
        .join(format!("micrograd_{}_{}.safetensors", name, std::process::id()))
        .to_str()
        .unwrap()
        .to_string()
}

/// Convert raw little-endian bytes back to f32 values.
fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn save_is_readable_by_official_crate() {
    let w = Tensor::rand(vec![2, 3]);
    let b = Tensor::rand(vec![1, 3]);
    let k = Tensor::rand(vec![2, 3, 4]); // 3D, like a future conv kernel
    let path = temp_path("official");

    save(&path, &[("0.weight", &w), ("0.bias", &b), ("1.kernel", &k)]).unwrap();

    let bytes = std::fs::read(&path).unwrap();
    // fails if the header size, the JSON or the offsets are wrong
    let st = SafeTensors::deserialize(&bytes).unwrap();

    assert_eq!(st.len(), 3);
    for (name, t) in [("0.weight", &w), ("0.bias", &b), ("1.kernel", &k)] {
        let view = st.tensor(name).unwrap();
        assert_eq!(view.dtype(), Dtype::F32, "dtype of {}", name);
        assert_eq!(view.shape(), t.shape().as_slice(), "shape of {}", name);
        assert_eq!(bytes_to_f32(view.data()), t.data(), "data of {}", name);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn save_header_is_aligned_on_8_bytes() {
    let t = Tensor::rand(vec![3, 5]);
    let path = temp_path("aligned");

    save(&path, &[("x", &t)]).unwrap();

    let bytes = std::fs::read(&path).unwrap();
    let header_size = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    assert_eq!(header_size % 8, 0);
    // total size = 8 (size field) + header + 4 bytes per value
    assert_eq!(bytes.len(), 8 + header_size + t.data().len() * 4);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn save_empty_list_is_valid() {
    let path = temp_path("empty");

    save(&path, &[]).unwrap();

    let bytes = std::fs::read(&path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(st.len(), 0);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn save_to_missing_folder_returns_err() {
    let t = Tensor::rand(vec![2, 2]);
    // the folder does not exist: File::create must fail, and save must return Err (not panic)
    let result = save("/this/folder/does/not/exist/x.safetensors", &[("x", &t)]);
    assert!(result.is_err());
}