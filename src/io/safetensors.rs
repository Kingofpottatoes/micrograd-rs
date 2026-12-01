use std::fs::File;
use std::io::{BufWriter, Write};

use serde_json::Map;
use std::collections::HashMap;

use serde_json::Value;
use serde_json::json;

use crate::tensor::Tensor;

pub fn save(path: &str, tensors: &[(&str, &Tensor)]) -> Result<(), Box<dyn std::error::Error>> {
    let mut headers = Map::new();
    let mut offset: usize = 0;

    for &(name, t) in tensors {
        let size = t.data().len() * 4;
        headers.insert(
            name.to_string(),
            json!({"dtype":"F32","shape":t.shape(),"data_offsets":[offset,offset+size]}),
        );
        offset += size;
    }
    let mut header = serde_json::to_string(&Value::Object(headers))?.into_bytes();
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(&(header.len() as u64).to_le_bytes())?;
    writer.write_all(&header)?;
    for &(_, t) in tensors {
        for v in t.data() {
            writer.write_all(&v.to_le_bytes())?;
        }
    }

    writer.flush()?;
    Ok(())
}

pub fn load(path: &str) -> Result<HashMap<String, Tensor>, Box<dyn std::error::Error>> {
    let f = std::fs::read(path)?;
    let header_size = u64::from_le_bytes(
        f.get(0..8)
            .ok_or("file too short: missing header size")?
            .try_into()?,
    ) as usize;
    let json_header = serde_json::from_slice::<Value>(
        f.get(8..(header_size.checked_add(8).ok_or("header is to big")?))
            .ok_or("file too short: missing headers")?,
    )?;
    let header = json_header.as_object().ok_or("invalid json headers")?;
    let data = &f[(header_size.checked_add(8).ok_or("header is to big")?)..];
    let mut tensors = HashMap::new();
    for (name, info) in header {
        if name == "__metadata__" {
            continue;
        }
        if info["dtype"].as_str() != Some("F32") {
            return Err("we cannor read these kind of value yet, accepted types: f32".into());
        }
        let shape = info["shape"].as_array().ok_or("shape is invalid")?;
        let mut tensor_shape = Vec::new();
        for dim_size in shape {
            let dim_size_u = dim_size.as_u64().ok_or("size is invalid")? as usize;
            tensor_shape.push(dim_size_u);
        }
        let offset = info["data_offsets"].as_array().ok_or("invalid offsets")?;
        if offset.len() != 2 {
            return Err("offset does not countain 2 elements".into());
        }
        let start = offset[0].as_u64().ok_or("offset start wrong value")? as usize;
        let end = offset[1].as_u64().ok_or("offset end wrong value")? as usize;
        if end < start {
            return Err("offset start is greater than offset end".into());
        }
        if end - start != tensor_shape.iter().product::<usize>() * 4 {
            return Err("offset is wrong".into());
        }
        let tensor_data_bytes = data.get(start..end).ok_or("...")?;
        let mut tensor_data = Vec::new();
        for chunk in tensor_data_bytes.chunks_exact(4) {
            tensor_data.push(f32::from_le_bytes(chunk.try_into()?));
        }
        tensors.insert(name.clone(), Tensor::from_vec(tensor_data, tensor_shape));
    }
    Ok(tensors)
}
