///This file is AI generated i was to lazy to do it myself for now, i will come back later to redo it cleanly
use micrograd_rs::io::safetensors::save;
use micrograd_rs::tensor::Tensor;
use safetensors::{Dtype, SafeTensors};

/// Build a unique path in the system temp dir (tests run in parallel).
fn temp_path(name: &str) -> String {
    std::env::temp_dir()
        .join(format!(
            "micrograd_{}_{}.safetensors",
            name,
            std::process::id()
        ))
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

// ------------------------------------------------------------------
// load
// ------------------------------------------------------------------
use micrograd_rs::io::safetensors::load;

#[test]
fn load_round_trip() {
    let w = Tensor::rand(vec![4, 3]);
    let b = Tensor::rand(vec![1, 3]);
    let k = Tensor::rand(vec![2, 3, 4]);
    let path = temp_path("round_trip");

    save(&path, &[("0.weight", &w), ("0.bias", &b), ("1.kernel", &k)]).unwrap();
    let loaded = load(&path).unwrap();

    assert_eq!(loaded.len(), 3);
    assert_eq!(loaded["0.weight"], w);
    assert_eq!(loaded["0.bias"], b);
    assert_eq!(loaded["1.kernel"], k);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_file_written_by_official_crate() {
    // the official crate writes the file, our load reads it
    let values: Vec<f32> = vec![1.0, -2.5, 3.25, 0.0, 7.0, -1.0];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![2, 3], &bytes).unwrap();
    let path = temp_path("from_official");
    safetensors::serialize_to_file([("x", view)], None, std::path::Path::new(&path)).unwrap();

    let loaded = load(&path).unwrap();
    assert_eq!(loaded["x"], Tensor::from_vec(values, vec![2, 3]));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_missing_file_returns_err() {
    assert!(load("/this/file/does/not/exist.safetensors").is_err());
}

#[test]
fn load_too_short_file_returns_err() {
    let path = temp_path("too_short");
    std::fs::write(&path, [1u8, 2, 3]).unwrap(); // less than 8 bytes
    assert!(load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_truncated_data_returns_err() {
    let t = Tensor::rand(vec![3, 3]);
    let path = temp_path("truncated");
    save(&path, &[("x", &t)]).unwrap();

    // cut the last 4 bytes: the header still announces 9 floats
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.truncate(bytes.len() - 4);
    std::fs::write(&path, &bytes).unwrap();

    assert!(load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_invalid_json_returns_err() {
    let path = temp_path("bad_json");
    let header = b"not json";
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    std::fs::write(&path, &bytes).unwrap();

    assert!(load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_wrong_dtype_returns_err() {
    let path = temp_path("bad_dtype");
    let header = br#"{"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&1.0f64.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    assert!(load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn load_huge_header_size_returns_err() {
    // header size close to u64::MAX: must be an Err, not an overflow panic
    let path = temp_path("huge_header");
    std::fs::write(&path, u64::MAX.to_le_bytes()).unwrap();
    assert!(load(&path).is_err());
    std::fs::remove_file(&path).unwrap();
}
