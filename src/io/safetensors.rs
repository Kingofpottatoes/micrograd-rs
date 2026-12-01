use std::fs::File;
use std::io::{BufWriter, Write};

use serde_json::Map;

use serde_json::Value;
use serde_json::json;

use crate::tensor::Tensor;

pub fn save(path: &str, tensors: &[(&str, &Tensor)]) -> Result<(), Box<dyn std::error::Error>>{
    let mut headers  =Map::new();
    let mut offset: usize = 0;

    for &(name,t) in tensors{
        let size=t.data().len()*4;
        headers.insert(name.to_string(),json!({"dtype":"F32","shape":t.shape(),"data_offsets":[offset,offset+size]}));
        offset+=size;
    }
    let mut header = serde_json::to_string(&Value::Object(headers))?.into_bytes();
    while header.len()%8!=0{
        header.push(b' ');
    }
    let mut writer = BufWriter::new(File::create(path)?);
    writer.write_all(&(header.len() as u64).to_le_bytes())?;
    writer.write_all(&header)?;
    for &(_,t) in tensors{
        for v in t.data(){
            writer.write_all(&v.to_le_bytes())?;
        }
    }

    writer.flush()?;
    Ok(())


}