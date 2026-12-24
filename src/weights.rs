//! Read GGUF headers and validate every split without allocating model tensors.
use crate::native::{Api, GgufParams, Handle};
use anyhow::{Context, Result, bail, ensure};
use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr::null_mut;

#[derive(Default)]
pub struct Layout {
    pub arch: String,
    pub shards: u32,
    pub experts: f64,
    pub ple: f64,
    pub other: f64,
    pub layers: u32,
    pub context: u32,
}

impl Layout {
    pub fn required_gib(&self, load: i32) -> f64 {
        // mmap keeps PLE pageable. Explicit mmap also permits eviction of cold experts.
        if self.experts == 0.0 {
            return if load == 1 {
                self.other.min(12.0) + 2.0
            } else {
                self.other + 2.0
            };
        }
        let spill = (self.other - 6.0).max(0.0);
        match load {
            0 => self.experts + self.ple + spill + 2.0,
            1 => self.experts.min(12.0) + spill + 4.0,
            _ => self.experts + spill + 4.0,
        }
    }
}

struct Header<'a>(&'a Api, Handle);
impl Drop for Header<'_> {
    fn drop(&mut self) {
        unsafe { (self.0.gguf_free)(self.1) };
    }
}

impl Header<'_> {
    fn number(&self, key: &CStr, default: u32) -> Result<u32> {
        unsafe {
            let index = (self.0.gguf_find_key)(self.1, key.as_ptr());
            if index < 0 {
                return Ok(default);
            }
            match (self.0.gguf_get_kv_type)(self.1, index) {
                2 => Ok((self.0.gguf_get_val_u16)(self.1, index) as u32),
                4 => Ok((self.0.gguf_get_val_u32)(self.1, index)),
                _ => bail!("分片元数据类型错误 {key:?}"),
            }
        }
    }
}

pub fn inspect(api: &Api, first: &str, ple: Option<&str>) -> Result<Layout> {
    let mut info = Layout::default();
    let mut part = first.to_owned();
    let mut index = 0;
    loop {
        let len = Path::new(&part)
            .metadata()
            .with_context(|| format!("找不到模型文件 {part}"))?
            .len() as usize;
        let path = CString::new(part.as_str())?;
        let handle = unsafe {
            (api.gguf_init_from_file)(
                path.as_ptr(),
                GgufParams {
                    no_alloc: true,
                    ctx: null_mut(),
                },
            )
        };
        ensure!(!handle.is_null(), "无法读取 GGUF 文件头 {part}");
        let header = Header(api, handle);
        let count = header.number(c"split.count", 1)?;
        ensure!(
            (1..=99999).contains(&count) && header.number(c"split.no", 0)? == index,
            "分片顺序错误，请指定首片"
        );
        if index == 0 {
            info.shards = count;
            info.arch = unsafe {
                let key = (api.gguf_find_key)(handle, c"general.architecture".as_ptr());
                ensure!(
                    key >= 0 && (api.gguf_get_kv_type)(handle, key) == 8,
                    "GGUF 缺少模型架构"
                );
                CStr::from_ptr((api.gguf_get_val_str)(handle, key))
                    .to_string_lossy()
                    .into_owned()
            };
            info.layers = header.number(&CString::new(format!("{}.block_count", info.arch))?, 0)?;
            ensure!((1..=1024).contains(&info.layers), "模型层数异常");
            info.context =
                header.number(&CString::new(format!("{}.context_length", info.arch))?, 0)?;
        }
        ensure!(info.shards == count, "分片数量冲突");
        if ple.is_some() {
            ensure!(
                count == 2 && info.arch == "qwen4exp",
                "--ple 需要两片式 Qwen4Exp"
            );
        }
        let base = unsafe { (api.gguf_get_data_offset)(handle) };
        let tensors = unsafe { (api.gguf_get_n_tensors)(handle) };
        for i in 0..tensors {
            let size = unsafe { (api.gguf_get_tensor_size)(handle, i) };
            let offset = unsafe { (api.gguf_get_tensor_offset)(handle, i) };
            ensure!(
                base.checked_add(offset)
                    .and_then(|v| v.checked_add(size))
                    .is_some_and(|end| end <= len),
                "分片数据不完整 {part}"
            );
            let name =
                unsafe { CStr::from_ptr((api.gguf_get_tensor_name)(handle, i)) }.to_string_lossy();
            if index == 1 && ple.is_some() {
                ensure!(
                    tensors == 1 && name == "per_layer_token_embd.weight",
                    "第二片不是独立 PLE 文件"
                );
            }
            let gib = size as f64 / 1073741824.0;
            if name.contains("_exps.") {
                info.experts += gib;
            } else if name == "per_layer_token_embd.weight" {
                info.ple += gib;
            } else {
                info.other += gib;
            }
        }
        index += 1;
        if index == count {
            return Ok(info);
        }
        if let Some(path) = ple {
            part = path.to_string();
        } else {
            let prefix = first
                .strip_suffix(&format!("-00001-of-{count:05}.gguf"))
                .context("请指定标准 GGUF 首片路径")?;
            part = format!("{prefix}-{:05}-of-{count:05}.gguf", index + 1);
        }
    }
}
