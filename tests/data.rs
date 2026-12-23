use mg_nn::data::tokenizer::{BpeTokenizer, CharTokenizer};
use micrograd_rs::data::images::load_gray;
use micrograd_rs::{data::DataLoader, tensor::Tensor};

#[test]
fn shuffled_indices_does_not_loose_value() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let inputs: Tensor = Tensor::rand(vec![rows, cols]);
    let labels = (0..rows).collect::<Vec<usize>>();
    let n_classes = rand::random_range(1..10);
    let batch_size = rand::random_range(1..10);
    let dataloader = DataLoader::new(inputs, labels, n_classes, batch_size);
    let mut indices = dataloader.shuffled_indices();
    indices.sort();
    assert_eq!(indices, (0..rows).collect::<Vec<usize>>());
}

#[test]
fn batch_size_check() {
    let rows = rand::random_range(1..10);
    let cols = rand::random_range(1..10);
    let inputs: Tensor = Tensor::rand(vec![rows, cols]);
    let labels = (0..rows).collect::<Vec<usize>>();
    let n_classes = rows;
    let batch_size = rand::random_range(1..10);
    let dataloader = DataLoader::new(inputs, labels, n_classes, batch_size);
    let indices = dataloader.shuffled_indices();
    let (x, y) = dataloader.batch(&indices);
    assert_eq!(x.rows(), indices.len());
    assert_eq!(y.rows(), indices.len());
    assert_eq!(x.cols(), cols);
    assert_eq!(y.cols(), n_classes);
}

#[test]
fn batch_keep_labels_and_corresponding_data_at_the_same_indices() {
    let rows = rand::random_range(1..10);
    let input_data = (0..rows).map(|i| i as f32).collect();
    let inputs: Tensor = Tensor::from_vec(input_data, vec![rows, 1]);
    let labels = (0..rows).collect::<Vec<usize>>();
    let n_classes = rows;
    let batch_size = rand::random_range(1..10);
    let dataloader = DataLoader::new(inputs, labels, n_classes, batch_size);
    let indices = dataloader.shuffled_indices();
    let (x, y) = dataloader.batch(&indices);
    let max_row = y.argmax_rows();
    for (i, &label) in max_row.iter().enumerate() {
        assert_eq!(x.get(vec![i, 0]), label as f32)
    }
}

#[test]
fn load_a_built_img_keeps_values() {
    let path = std::env::temp_dir().join("micrograd_load_gray_test.png");
    let pixels = vec![0u8, 255, 51, 102];
    image::GrayImage::from_raw(2, 2, pixels)
        .unwrap()
        .save(&path)
        .unwrap();
    //read
    let data = load_gray(path.to_str().unwrap(), 2).unwrap();
    let expected = [0.0, 1.0, 0.2, 0.4];
    for (got, want) in data.iter().zip(expected.iter()) {
        assert!((got - want).abs() < 1e-6, "got {:?}", data);
    }
}
#[test]
fn load_gray_resizes_to_requested_size() {
    let path = std::env::temp_dir().join("micrograd_load_gray_resize_test.png");
    image::GrayImage::from_pixel(10, 10, image::Luma([51u8]))
        .save(&path)
        .unwrap();

    let data = load_gray(path.to_str().unwrap(), 4).unwrap();
    // 4 * 4 = 16 values, all 51 / 255 = 0.2
    assert_eq!(data.len(), 16);
    for v in data.iter() {
        assert!((v - 0.2).abs() < 1e-6, "got {:?}", data);
    }
}
#[test]
fn load_gray_missing_file_is_an_error() {
    // no panic: the error is returned to the caller
    assert!(load_gray("this/file/does/not/exist.png", 4).is_err());
}
//---------
//TOKENIZER
//---------
#[test]
fn tokens_number_are_ordered() {
    let txt = "acab";
    let tokenizer = CharTokenizer::new(txt);
    let txt_tokens = tokenizer.encode("cab");
    assert_eq!(txt_tokens, [2, 0, 1])
}
#[test]
fn encode_then_decode_is_txt() {
    let txt = "i like potatoes";
    let tokenizer = CharTokenizer::new(txt);
    assert_eq!(txt, tokenizer.decode(&tokenizer.encode(txt)))
}
#[test]
fn encode_then_decode_is_txt_bpe() {
    let txt = "i like potatoes";
    let tokenizer = BpeTokenizer::train(txt, 10);
    assert_eq!(txt, tokenizer.decode(&tokenizer.encode(txt)))
}
#[test]
fn unit_test_vocabb_size_bpe() {
    let txt = "the theme";
    let tokenizer = BpeTokenizer::train(txt, 2);
    assert_eq!(5, tokenizer.encode(txt).len())
}
