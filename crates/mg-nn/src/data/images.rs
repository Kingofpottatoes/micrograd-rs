use image::imageops::FilterType;
use mg_tensor::Tensor;

pub fn load_gray_resize(
    path: &str,
    width: u32,
    height: u32,
) -> Result<Vec<f32>, image::ImageError> {
    let f = image::open(path)?;
    let f = f.resize_exact(width, height, FilterType::Triangle);
    let pixels = f.into_luma8().into_raw();
    let data = pixels.iter().map(|&p| p as f32 / 255.0).collect();
    Ok(data)
}
pub fn load_gray(path: &str, size: u32) -> Result<Vec<f32>, image::ImageError> {
    load_gray_resize(path, size, size)
}

#[allow(clippy::type_complexity)]
pub fn load_folder(
    root: &str,
    size: u32,
) -> Result<(Tensor, Vec<usize>, Vec<String>), Box<dyn std::error::Error>> {
    let mut class_dirs = Vec::new();
    for entry in std::fs::read_dir(root)? {
        let path = entry?.path();
        if path.is_dir() {
            class_dirs.push(path);
        }
    }
    class_dirs.sort();
    let mut data = Vec::new();
    let mut labels = Vec::new();
    let mut class_names = Vec::new();
    for (class, folder) in class_dirs.iter().enumerate() {
        class_names.push(folder.file_name().unwrap().to_string_lossy().to_string());
        for entry in std::fs::read_dir(folder)? {
            let file = entry?.path();
            let pixels = load_gray(file.to_str().unwrap(), size)?;
            data.extend(pixels);
            labels.push(class);
        }
    }
    let tensor = Tensor::from_vec(data, [labels.len(), (size * size) as usize]);
    Ok((tensor, labels, class_names))
}
