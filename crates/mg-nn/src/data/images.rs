use image::imageops::FilterType;


pub fn load_gray(path: &str, size: u32) -> Result<Vec<f32>, image::ImageError>{
    let f=image::open(path)?;
    let f=f.resize_exact(size, size, FilterType::Triangle);
    let pixels=f.into_luma8().into_raw();
    let data=pixels.iter().map(|&p| p as f32 / 255.0).collect();
    Ok(data)
}