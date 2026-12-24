//! Windows x64 bindings for the installed llama.cpp b13132 (756aea708).
//! The structs passed by value belong to this exact ABI. Reject mismatched DLLs.
use anyhow::{Context, Result, ensure};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::ffi::{c_char, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;

pub type Handle = *mut c_void;
pub type Token = i32;

#[repr(C)]
pub struct Override {
    pub pattern: *const c_char,
    pub buffer: Handle,
}

#[repr(C)]
pub struct ModelParams {
    pub devices: *mut Handle,
    pub overrides: *const Override,
    pub gpu_layers: i32,
    split_mode: i32,
    pub load_mode: i32,
    pub lazy_mode: i32,
    main_gpu: i32,
    tensor_split: *const f32,
    pub progress_callback: Option<unsafe extern "C" fn(f32, Handle) -> bool>,
    progress_data: Handle,
    kv_overrides: Handle,
    vocab_only: bool,
    check_tensors: bool,
    pub use_extra_bufts: bool,
    no_host: bool,
    no_alloc: bool,
    load_mtp: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ContextParams {
    pub ctx: u32,
    pub batch: u32,
    pub ubatch: u32,
    pub sequences: u32,
    pub rollback: u32,
    pub outputs: u32,
    pub outputs_per_seq: u32,
    pub threads: i32,
    pub batch_threads: i32,
    ctx_type: i32,
    rope_scaling: i32,
    pooling: i32,
    attention: i32,
    pub flash: i32,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    yarn_ext_factor: f32,
    yarn_attn_factor: f32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    yarn_orig_ctx: u32,
    cb_eval: Handle,
    cb_eval_data: Handle,
    pub type_k: i32,
    pub type_v: i32,
    pub moe_cache_size: usize,
    pub moe_cache_cpu_share: f32,
    abort_callback: Handle,
    abort_data: Handle,
    embeddings: bool,
    offload_kqv: bool,
    no_perf: bool,
    op_offload: bool,
    swa_full: bool,
    kv_unified: bool,
    samplers: Handle,
    n_samplers: usize,
    pub ctx_other: Handle,
}

#[repr(C)]
pub struct Batch {
    count: i32,
    token: *mut Token,
    embd: *mut f32,
    positions: *mut i32,
    seq_counts: *mut i32,
    seq_ids: *mut *mut i32,
    pub logits: *mut i8,
}

#[repr(C)]
pub struct ChainParams {
    pub no_perf: bool,
}

#[repr(C)]
pub struct Candidate {
    pub id: Token,
    pub logit: f32,
    pub probability: f32,
}

#[repr(C)]
pub struct Candidates {
    pub data: *mut Candidate,
    pub size: usize,
    pub selected: i64,
    pub sorted: bool,
}

#[repr(C)]
pub struct GgufParams {
    pub no_alloc: bool,
    pub ctx: Handle,
}

const _: () = {
    assert!(size_of::<ModelParams>() == 80);
    assert!(size_of::<ContextParams>() == 176);
    assert!(size_of::<Batch>() == 56);
    assert!(size_of::<Candidate>() == 12);
    assert!(size_of::<Candidates>() == 32);
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetDefaultDllDirectories(flags: u32) -> i32;
    fn AddDllDirectory(path: *const u16) -> Handle;
    fn CreateMutexW(attributes: Handle, initial: i32, name: *const u16) -> Handle;
    fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
    fn ReleaseMutex(handle: Handle) -> i32;
    fn CloseHandle(handle: Handle) -> i32;
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
}

#[repr(C)]
#[derive(Default)]
struct MemoryStatus {
    length: u32,
    load: u32,
    total_physical: u64,
    available_physical: u64,
    total_commit: u64,
    available_commit: u64,
    total_virtual: u64,
    available_virtual: u64,
    extended_virtual: u64,
}

pub fn memory_gib() -> Result<(f64, f64)> {
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        ..Default::default()
    };
    ensure!(
        unsafe { GlobalMemoryStatusEx(&mut status) } != 0,
        "无法读取可用内存"
    );
    Ok((
        status.available_physical as f64 / 1073741824.0,
        status.available_commit as f64 / 1073741824.0,
    ))
}

// CUDA's free count on WDDM can exclude allocations belonging to another process.
// Query the whole board through the system driver's NVML and use the lower count.
pub fn board_free_mib() -> Option<usize> {
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        total: u64,
        free: u64,
        used: u64,
    }
    unsafe {
        let library = Library::new(r"C:\Windows\System32\nvml.dll").ok()?;
        let init = library
            .get::<unsafe extern "C" fn() -> i32>(b"nvmlInit_v2")
            .ok()?;
        let shutdown = library
            .get::<unsafe extern "C" fn() -> i32>(b"nvmlShutdown")
            .ok()?;
        let find = library
            .get::<unsafe extern "C" fn(u32, *mut Handle) -> i32>(b"nvmlDeviceGetHandleByIndex_v2")
            .ok()?;
        let read = library
            .get::<unsafe extern "C" fn(Handle, *mut Memory) -> i32>(b"nvmlDeviceGetMemoryInfo")
            .ok()?;
        if init() != 0 {
            return None;
        }
        let mut device = std::ptr::null_mut();
        let mut info = Memory::default();
        let ok = find(0, &mut device) == 0 && read(device, &mut info) == 0;
        shutdown();
        ok.then_some((info.free / 1048576) as usize)
    }
}

// Match Start-Qwen4.ps1's local mutex. This process lives outside its model-switch list,
// so hold the lease until our model has been freed.
pub struct ModelLease(Handle);

impl ModelLease {
    pub fn acquire(required_gib: f64) -> Result<Self> {
        let name: Vec<u16> = r"Local\Qwen4-8456-8462-Start"
            .encode_utf16()
            .chain([0])
            .collect();
        let lock = unsafe { CreateMutexW(std::ptr::null_mut(), 0, name.as_ptr()) };
        ensure!(!lock.is_null(), "无法创建显存互斥锁");
        if !matches!(unsafe { WaitForSingleObject(lock, 0) }, 0 | 0x80) {
            unsafe { CloseHandle(lock) };
            anyhow::bail!("Q4-4070 已启动，或主力入口正在切换模型");
        }
        let lease = Self(lock);
        let (gib, _) = memory_gib()?;
        ensure!(
            gib >= required_gib,
            "可用物理内存 {gib:.1} GiB，当前加载模式需要 {required_gib:.1} GiB"
        );
        Ok(lease)
    }
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        unsafe {
            ReleaseMutex(self.0);
            CloseHandle(self.0);
        }
    }
}

// Keep each loader handle alive for as long as a function pointer can be used.
macro_rules! exports {
    ($($library:ident: $file:literal { $($name:ident ($($arg:ty),*) $(-> $result:ty)?;)* })*) => {
        pub struct Api {
            $($(pub $name: unsafe extern "C" fn($($arg),*) $(-> $result)?,)*)*
            _libs: Vec<Library>,
        }

        impl Api {
            pub fn open(root: &Path) -> Result<Self> {
                for (file, expected) in [
                    ("llama.dll", "7463dda1ddb4a4b13592ddeb3b96d66f3bcafac3375d35f39c97bd0438866e15"),
                    ("ggml.dll", "f804713672ae742e55debe63b81476ee1b9793f9ed4f8b64e494a0281ffc8402"),
                    ("ggml-base.dll", "127e0a8f606b3c197af317377d8eeef228c013eaf876a22aa6acf4296f446ee9"),
                ] {
                    let bytes = std::fs::read(root.join(file)).with_context(|| format!("无法读取 {}，请配置 Q4_RUNTIME_DIR", root.join(file).display()))?;
                    ensure!(format!("{:x}", Sha256::digest(bytes)) == expected, "{file} 与 b13132 接口不匹配");
                }
                ensure!(root.join("ggml-cuda.dll").is_file(), "缺少 ggml-cuda.dll");
                let dir: Vec<u16> = root.as_os_str().encode_wide().chain([0]).collect();
                // Restrict the DLL search to System32 and the selected backend.
                unsafe {
                    ensure!(SetDefaultDllDirectories(0xC00) != 0 && !AddDllDirectory(dir.as_ptr()).is_null(),
                        "无法设置进程内 DLL 目录");
                    $(let $library = Library::new(root.join($file))?;)*
                    Ok(Self {
                        $($($name: *$library.get(stringify!($name).as_bytes())?,)*)*
                        _libs: vec![$($library,)*],
                    })
                }
            }
        }
    }
}

exports! {
    ggml: "ggml.dll" {
        ggml_backend_load_all_from_path(*const c_char);
        ggml_backend_dev_by_name(*const c_char) -> Handle;
    }
    base: "ggml-base.dll" {
        gguf_init_from_file(*const c_char, GgufParams) -> Handle;
        gguf_free(Handle);
        gguf_find_key(Handle, *const c_char) -> i64;
        gguf_get_kv_type(Handle, i64) -> i32;
        gguf_get_val_u16(Handle, i64) -> u16;
        gguf_get_val_u32(Handle, i64) -> u32;
        gguf_get_val_str(Handle, i64) -> *const c_char;
        gguf_get_n_tensors(Handle) -> i64;
        gguf_get_data_offset(Handle) -> usize;
        gguf_get_tensor_name(Handle, i64) -> *const c_char;
        gguf_get_tensor_offset(Handle, i64) -> usize;
        gguf_get_tensor_size(Handle, i64) -> usize;
        ggml_backend_dev_memory(Handle, *mut usize, *mut usize);
        ggml_backend_dev_description(Handle) -> *const c_char;
        ggml_backend_cpu_buffer_type() -> Handle;
    }
    llama: "llama.dll" {
        llama_log_set(unsafe extern "C" fn(i32,*const c_char,Handle), Handle);
        llama_backend_init();
        llama_backend_free();
        llama_model_default_params() -> ModelParams;
        llama_model_load_from_file(*const c_char, ModelParams) -> Handle;
        llama_model_load_from_splits(*const *const c_char, usize, ModelParams) -> Handle;
        llama_model_get_vocab(Handle) -> Handle;
        llama_model_n_embd(Handle) -> i32;
        llama_model_dflash_variant(Handle) -> i32;
        llama_model_dflash_selector_top_k(Handle) -> i32;
        llama_model_target_layer_ids_n(Handle) -> u32;
        llama_model_target_layer_ids(Handle) -> *const i32;
        llama_vocab_mask(Handle) -> Token;
        llama_vocab_n_tokens(Handle) -> i32;
        llama_model_free(Handle);
        llama_context_default_params() -> ContextParams;
        llama_init_from_model(Handle, ContextParams) -> Handle;
        llama_n_ctx(Handle) -> u32;
        llama_n_rs_seq(Handle) -> u32;
        llama_free(Handle);
        llama_get_memory(Handle) -> Handle;
        llama_memory_clear(Handle, bool);
        llama_memory_seq_rm(Handle, i32, i32, i32) -> bool;
        llama_memory_seq_pos_max(Handle, i32) -> i32;
        llama_state_seq_get_size(Handle, i32) -> usize;
        llama_state_seq_get_data(Handle, *mut u8, usize, i32) -> usize;
        llama_state_seq_set_data(Handle, *const u8, usize, i32) -> usize;
        llama_tokenize(Handle, *const c_char, i32, *mut Token, i32, bool, bool) -> i32;
        llama_token_to_piece(Handle, Token, *mut c_char, i32, i32, bool) -> i32;
        llama_vocab_is_eog(Handle, Token) -> bool;
        llama_batch_get_one(*mut Token, i32) -> Batch;
        llama_decode(Handle, Batch) -> i32;
        llama_set_embeddings_layer_inp(Handle, u32, bool);
        llama_set_embeddings_layer_inp_dev(Handle, bool);
        llama_set_embeddings_nextn(Handle, bool, bool);
        llama_get_embeddings_nextn(Handle) -> *const f32;
        llama_supports_embd_row(Handle) -> bool;
        llama_set_causal_attn(Handle, bool);
        llama_batch_ext_init(Handle) -> Handle;
        llama_batch_ext_free(Handle);
        llama_batch_ext_clear(Handle);
        llama_batch_ext_add_token(Handle, i32, Token) -> i32;
        llama_batch_ext_add_embd_row(Handle, i32, i32) -> i32;
        llama_batch_ext_set_pos(Handle, i32, *const i32) -> bool;
        llama_batch_ext_set_output_logits(Handle, i32, bool) -> bool;
        llama_process(Handle, i32, Handle) -> i32;
        llama_set_sampler(Handle, i32, Handle) -> bool;
        llama_sampler_chain_init(ChainParams) -> Handle;
        llama_sampler_chain_add(Handle, Handle);
        llama_sampler_init_greedy() -> Handle;
        llama_sampler_init_grammar(Handle, *const c_char, *const c_char) -> Handle;
        llama_sampler_init_top_k(i32) -> Handle;
        llama_sampler_init_top_p(f32, usize) -> Handle;
        llama_sampler_init_temp(f32) -> Handle;
        llama_sampler_init_dist(u32) -> Handle;
        llama_sampler_sample(Handle, Handle, i32) -> Token;
        llama_get_logits_ith(Handle, i32) -> *const f32;
        llama_sampler_apply(Handle, *mut Candidates);
        llama_sampler_accept(Handle, Token);
        llama_sampler_free(Handle);
    }
}
