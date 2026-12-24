use crate::native::{self, Api, ChainParams, Handle, Override, Token};
use crate::{Options, dflash};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::ffi::{CStr, CString};
use std::ptr::{null, null_mut};
use std::rc::Rc;

const MIB: usize = 1024 * 1024;
pub const MAX_DRAFT: usize = dflash::WIDTH;
const JSON_GRAMMAR: &str = r#"
object ::= "{" ws (string ws ":" ws value (ws "," ws string ws ":" ws value)*)? ws "}"
array ::= "[" ws (value (ws "," ws value)*)? ws "]"
value ::= object | array | string | number | boolean | "null"
string ::= "\"" char* "\""
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
integer ::= "-"? ("0" | [1-9] [0-9]*)
number ::= integer ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
boolean ::= "true" | "false"
null ::= "null"
ws ::= [ \t\n\r]{0,8}
"#;

pub(crate) unsafe extern "C" fn weight_progress(progress: f32, _: Handle) -> bool {
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    static LAST: AtomicU32 = AtomicU32::new(u32::MAX);
    let percent = (100.0 * progress.clamp(0.0, 1.0)) as u32;
    if LAST.swap(percent, Ordering::Relaxed) != percent {
        let _ = write!(std::io::stderr(), "\r读取 GGUF 分片   {percent:3}%");
    }
    true
}

unsafe extern "C" fn log_backend(level: i32, message: *const std::ffi::c_char, _: Handle) {
    if message.is_null() || level == 1 {
        return;
    }
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    // Block 40 is the optional NextN head. The suffix drafter uses layers 0–39 only.
    if level == 3 && text.starts_with("model has unused tensor blk.40.") {
        return;
    }
    if level == 3
        || level == 4
        || text.contains("MoE cache size")
        || text.contains("hit rate")
        || text.contains("model buffer size")
        || text.contains("KV buffer size")
        || text.contains("pinned")
        || text.contains("direct I/O")
        || text.contains("compute buffer")
    {
        use std::io::Write;
        let _ = std::io::stderr().write_all(text.as_bytes());
    }
}

#[derive(Clone, Serialize)]
pub struct Device {
    pub name: String,
    pub free_mib: usize,
    pub total_mib: usize,
}

pub struct Backend {
    pub api: Rc<Api>,
    gpu: Handle,
}

impl Backend {
    pub fn open(runtime_dir: &str) -> Result<Self> {
        let root = std::path::absolute(runtime_dir)?;
        let api = Rc::new(Api::open(&root)?);
        let path = CString::new(
            root.to_str()
                .ok_or_else(|| anyhow::anyhow!("运行库路径无效"))?,
        )?;
        let gpu = unsafe {
            (api.llama_log_set)(log_backend, null_mut());
            (api.ggml_backend_load_all_from_path)(path.as_ptr());
            (api.llama_backend_init)();
            (api.ggml_backend_dev_by_name)(c"CUDA0".as_ptr())
        };
        ensure!(
            !gpu.is_null(),
            "无法加载 CUDA0，请检查 b13132 的 CUDA 运行库"
        );
        Ok(Self { api, gpu })
    }

    pub fn device(&self) -> Device {
        let (mut free, mut total) = (0, 0);
        let name = unsafe {
            (self.api.ggml_backend_dev_memory)(self.gpu, &mut free, &mut total);
            CStr::from_ptr((self.api.ggml_backend_dev_description)(self.gpu))
                .to_string_lossy()
                .into_owned()
        };
        Device {
            name,
            free_mib: native::board_free_mib()
                .unwrap_or(usize::MAX)
                .min(free / MIB),
            total_mib: total / MIB,
        }
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        unsafe { (self.api.llama_backend_free)() }
    }
}

// llama keeps the devices and override lists in its model parameters.
pub struct Model {
    backend: Backend,
    _devices: Box<[Handle; 2]>,
    _overrides: Box<[Override; 2]>,
    model: Handle,
    ctx: Handle,
    vocab: Handle,
    memory: Handle,
    pub cache_mib: usize,
    pub capacity: usize,
    pub rollback: usize,
    pub batch: usize,
    pub draft: Option<dflash::Draft>,
    pub use_neural: bool,
    pub min_prob: f32,
    pub arch: String,
    pub path: String,
    gpu_greedy: Option<Sampler>,
    pub gpu_sampling: bool,
    pub agent: bool,
    pub kv: &'static str,
}

impl Drop for Model {
    fn drop(&mut self) {
        self.draft.take();
        unsafe {
            if !self.ctx.is_null() {
                (self.backend.api.llama_free)(self.ctx);
            }
            (self.backend.api.llama_model_free)(self.model);
        }
    }
}

impl Model {
    pub fn load(backend: Backend, cfg: &Options, weights: &crate::weights::Layout) -> Result<Self> {
        let ctx = cfg.ctx;
        let neural = cfg.draft == "dflash2";
        let width = match cfg.draft.as_str() {
            "off" => 0,
            "suffix" => 4,
            _ => MAX_DRAFT,
        };
        let api = &backend.api;
        let device = backend.device();
        let moe = weights.experts > 0.0;
        ensure!(
            device.free_mib >= if moe { 5200 } else { 2048 },
            "当前空闲显存只有 {} MiB，请先退出占用显存的模型",
            device.free_mib
        );
        let mut devices = Box::new([backend.gpu, null_mut()]);
        let cpu = unsafe { (api.ggml_backend_cpu_buffer_type)() };
        ensure!(!cpu.is_null(), "无法创建 CPU 存储区");
        let overrides = Box::new([
            Override {
                pattern: c"exps".as_ptr(),
                buffer: cpu,
            },
            Override {
                pattern: null(),
                buffer: null_mut(),
            },
        ]);
        let mut mp = unsafe { (api.llama_model_default_params)() };
        mp.devices = devices.as_mut_ptr();
        if moe {
            mp.overrides = overrides.as_ptr();
        }
        // b13132 GGML type IDs and storage bytes per block of 32 elements.
        let (kv_type, block_bytes) = match cfg.kv {
            "q8_0" => (8, 34),
            "q4_0" => (2, 18),
            _ => (1, 64),
        };
        let kv = ((ctx as usize).div_ceil(1024) * 25 * block_bytes).div_ceil(64);
        let attention_mask = (ctx as usize * cfg.batch * 2).div_ceil(MIB);
        // Estimate the reserve before offload, then recalculate the actual cache budget
        // from free VRAM after loading the trunk (quantized layers vary in size).
        let draft_mib = if neural {
            520 + (ctx as usize).div_ceil(1024) * 5
        } else {
            0
        };
        let reserve = if moe {
            1560 + kv
                + cfg.batch.saturating_sub(256) / 3
                + draft_mib
                + attention_mask.saturating_sub(32)
        } else {
            896 + kv
        };
        let dense_limit = device
            .free_mib
            .saturating_sub(reserve + if moe { 1024 } else { 768 });
        let dense_mib = weights.other * 1024.0;
        mp.gpu_layers = if dense_mib <= dense_limit as f64 {
            (weights.layers + 1) as i32
        } else {
            (weights.layers as f64 * dense_limit as f64 / dense_mib) as i32
        };
        eprintln!(
            "主干卸载到 GPU 的层数上限 {} · 加载模式 {} · 批次 {} · CPU 分担 {:.0}%",
            mp.gpu_layers.min(weights.layers as i32 + 1),
            cfg.load,
            cfg.batch,
            cfg.share * 100.0
        );
        mp.load_mode = cfg.load;
        mp.lazy_mode = i32::from(cfg.load != 0);
        mp.use_extra_bufts = false;
        mp.progress_callback = Some(weight_progress);
        let path = CString::new(cfg.path.as_str())?;
        let model = if let Some(ple) = &cfg.ple {
            let ple_path = CString::new(ple.as_str())?;
            let paths = [path.as_ptr(), ple_path.as_ptr()];
            unsafe { (api.llama_model_load_from_splits)(paths.as_ptr(), paths.len(), mp) }
        } else {
            unsafe { (api.llama_model_load_from_file)(path.as_ptr(), mp) }
        };
        eprintln!();
        ensure!(!model.is_null(), "GGUF 加载失败，请查看上方后端日志");
        let vocab = unsafe { (api.llama_model_get_vocab)(model) };
        let mut engine = Self {
            backend,
            _devices: devices,
            _overrides: overrides,
            model,
            ctx: null_mut(),
            vocab,
            memory: null_mut(),
            cache_mib: 0,
            capacity: 0,
            rollback: 0,
            batch: cfg.batch,
            draft: None,
            use_neural: neural,
            min_prob: cfg.draft_min,
            arch: weights.arch.clone(),
            path: cfg.path.clone(),
            gpu_greedy: None,
            gpu_sampling: cfg.gpu_sampling,
            agent: cfg.agent,
            kv: cfg.kv,
        };
        ensure!(!vocab.is_null(), "词表加载失败");
        let available = engine.device().free_mib;
        // Reserve the context, graph workspace and desktop headroom after placing the dense tensors.
        // At 16K the two Qwen4 KV pools total 400 MiB. Scale both with context.
        ensure!(
            available >= reserve,
            "主干加载后仅剩 {available} MiB，当前上下文预算需 {reserve} MiB"
        );
        let budget = if moe {
            (available - reserve).min(cfg.cache) / 128 * 128
        } else {
            0
        };
        let api = &engine.backend.api;
        let mut cp = unsafe { (api.llama_context_default_params)() };
        cp.ctx = ctx;
        cp.batch = cfg.batch as u32;
        cp.ubatch = cfg.batch as u32;
        cp.threads = cfg.threads;
        cp.batch_threads = cfg.threads;
        cp.sequences = 1;
        cp.rollback = width as u32;
        cp.outputs = width as u32 + 1;
        cp.outputs_per_seq = cp.outputs;
        cp.moe_cache_cpu_share = cfg.share;
        cp.flash = 1;
        cp.type_k = kv_type;
        cp.type_v = kv_type;
        // A failed context allocation may leave enough memory for a smaller cache.
        for size in [budget, budget / 2, 0] {
            eprintln!("CUDA0 主干加载后剩余 {available} MiB · 专家缓存 {size} MiB · 上下文 {ctx}");
            cp.moe_cache_size = size * MIB;
            engine.ctx = unsafe { (api.llama_init_from_model)(model, cp) };
            if !engine.ctx.is_null() {
                engine.cache_mib = size;
                break;
            }
            if size == 0 {
                break;
            }
        }
        ensure!(!engine.ctx.is_null(), "上下文创建失败");
        engine.capacity = unsafe { (api.llama_n_ctx)(engine.ctx) as usize };
        engine.rollback = width.min(unsafe { (api.llama_n_rs_seq)(engine.ctx) as usize });
        engine.memory = unsafe { (api.llama_get_memory)(engine.ctx) };
        ensure!(!engine.memory.is_null(), "模型没有序列缓存");
        if neural {
            ensure!(
                engine.rollback == MAX_DRAFT
                    && unsafe {
                        (api.llama_model_n_embd)(model) == 2048
                            && (api.llama_vocab_n_tokens)(vocab) == 248320
                    },
                "DFlash2 需要 Qwen4-35B-A3B 及 7 token 回滚窗口"
            );
            engine.draft = Some(dflash::Draft::load(
                api,
                engine.ctx,
                engine._devices.as_mut_ptr(),
                ctx,
                &cfg.draft_path,
            )?);
        }
        Ok(engine)
    }

    pub fn device(&self) -> Device {
        self.backend.device()
    }

    pub fn tokenize(&self, text: &str, special: bool, tokens: &mut Vec<Token>) -> Result<()> {
        let len = i32::try_from(text.len())?;
        let start = tokens.len();
        let buf_len = text.len() + 4;
        tokens.resize(start + buf_len, 0);
        let written = unsafe {
            (self.backend.api.llama_tokenize)(
                self.vocab,
                text.as_ptr().cast(),
                len,
                tokens[start..].as_mut_ptr(),
                buf_len as i32,
                false,
                special,
            )
        };
        ensure!(written >= 0, "分词失败");
        tokens.truncate(start + written as usize);
        Ok(())
    }

    pub fn piece(&self, id: Token) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; 256];
        let mut len = unsafe {
            (self.backend.api.llama_token_to_piece)(
                self.vocab,
                id,
                buf.as_mut_ptr().cast(),
                buf.len() as i32,
                0,
                true,
            )
        };
        if (-65536..0).contains(&len) {
            buf.resize((-len) as usize, 0);
            len = unsafe {
                (self.backend.api.llama_token_to_piece)(
                    self.vocab,
                    id,
                    buf.as_mut_ptr().cast(),
                    buf.len() as i32,
                    0,
                    true,
                )
            };
        }
        ensure!(len >= 0, "无法解码 token {id}");
        buf.truncate(len as usize);
        Ok(buf)
    }

    pub fn is_end(&self, id: Token) -> bool {
        unsafe { (self.backend.api.llama_vocab_is_eog)(self.vocab, id) }
    }

    pub fn clear(&mut self) {
        if let Some(draft) = &mut self.draft {
            draft.clear();
        }
        unsafe { (self.backend.api.llama_memory_clear)(self.memory, true) }
    }

    pub fn decode(&mut self, tokens: &mut [Token]) -> Result<()> {
        self.evaluate(tokens, false)?;
        self.inject(tokens.len())
    }

    pub fn inject(&mut self, count: usize) -> Result<()> {
        let position = self.position();
        if self.use_neural
            && let Some(draft) = &mut self.draft
        {
            draft.inject(
                position
                    .checked_sub(count)
                    .ok_or_else(|| anyhow::anyhow!("主模型位置异常"))?,
                count,
            )?;
        }
        Ok(())
    }

    pub fn verify(&mut self, tokens: &mut [Token]) -> Result<()> {
        ensure!(tokens.len() <= self.rollback + 1, "草稿长度超出回滚窗口");
        self.evaluate(tokens, true)
    }

    fn evaluate(&mut self, tokens: &mut [Token], verify: bool) -> Result<()> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= self.batch,
            "批次长度异常"
        );
        let api = &self.backend.api;
        let status = unsafe {
            let mut batch = (api.llama_batch_get_one)(tokens.as_mut_ptr(), tokens.len() as i32);
            let mut flags = [1i8; MAX_DRAFT + 1];
            if verify {
                batch.logits = flags.as_mut_ptr();
            }
            (api.llama_decode)(self.ctx, batch)
        };
        ensure!(status == 0, "后端 decode 失败，状态码 {status}");
        Ok(())
    }

    pub fn position(&self) -> usize {
        unsafe { ((self.backend.api.llama_memory_seq_pos_max)(self.memory, 0) + 1) as usize }
    }

    pub fn truncate(&mut self, keep: usize) -> bool {
        let removed =
            unsafe { (self.backend.api.llama_memory_seq_rm)(self.memory, 0, keep as i32, -1) };
        removed && self.position() == keep
    }

    pub fn snapshot(&self, retained: usize) -> Option<Vec<u8>> {
        // Keep at least 4 GiB for other workloads. A snapshot is optional and lives in RAM.
        let (physical, commit) = native::memory_gib().ok()?;
        let spare_mib = (physical.min(commit) * 1024.0) as usize;
        let limit =
            ((spare_mib.saturating_sub(4096) / 4) * MIB).min((768 * MIB).saturating_sub(retained));
        if limit == 0 {
            return None;
        }
        let api = &self.backend.api;
        let size = unsafe { (api.llama_state_seq_get_size)(self.ctx, 0) };
        let active = self.draft.as_ref().filter(|_| self.use_neural);
        let extra = active.map_or(0, |d| unsafe {
            (api.llama_state_seq_get_size)(d.context(), 0)
        });
        let total = 8usize.checked_add(size)?.checked_add(extra)?;
        if size == 0 || total > limit || (active.is_some() && extra == 0) {
            return None;
        }
        let mut state = Vec::new();
        state.try_reserve_exact(total).ok()?;
        state.resize(total, 0u8);
        state[..8].copy_from_slice(&size.to_le_bytes());
        let written =
            unsafe { (api.llama_state_seq_get_data)(self.ctx, state[8..].as_mut_ptr(), size, 0) };
        if let Some(draft) = active {
            let saved = unsafe {
                (api.llama_state_seq_get_data)(
                    draft.context(),
                    state[8 + size..].as_mut_ptr(),
                    extra,
                    0,
                )
            };
            if saved != extra {
                return None;
            }
        }
        (written == size).then_some(state)
    }

    pub fn restore(&mut self, bytes: &[u8]) -> bool {
        let size = usize::from_le_bytes(bytes[..8].try_into().unwrap());
        let (target, extra) = bytes[8..].split_at(size);
        let load = |ctx, data: &[u8]| unsafe {
            (self.backend.api.llama_state_seq_set_data)(ctx, data.as_ptr(), data.len(), 0)
                == data.len()
        };
        load(self.ctx, target)
            && self
                .draft
                .as_ref()
                .filter(|_| self.use_neural)
                .is_none_or(|d| load(d.context(), extra) && d.position() == self.position())
    }

    pub fn configure_sampling(&mut self, greedy: bool) -> Result<()> {
        if !self.gpu_sampling || greedy == self.gpu_greedy.is_some() {
            return Ok(());
        }
        // b13132 initializes a chain exactly once. After CPU sampling, attach a new chain.
        let next = if greedy {
            Some(self.sampler(0.0, 1.0, 0, 0, None)?)
        } else {
            None
        };
        let chain = next.as_ref().map_or(null_mut(), |s| s.chain);
        ensure!(
            unsafe { (self.backend.api.llama_set_sampler)(self.ctx, 0, chain) },
            "GPU 采样切换失败，可使用 --gpu-sampling off"
        );
        self.gpu_greedy = next;
        Ok(())
    }

    pub fn sampler(
        &self,
        temp: f32,
        top_p: f32,
        top_k: i32,
        seed: u32,
        json_rules: Option<&str>,
    ) -> Result<Sampler> {
        let api = &self.backend.api;
        let chain = unsafe { (api.llama_sampler_chain_init)(ChainParams { no_perf: true }) };
        ensure!(!chain.is_null(), "无法创建采样器");
        let sampler = Sampler {
            chain,
            api: Rc::clone(api),
            greedy_json: temp == 0.0 && json_rules.is_some(),
            thinking: None,
        };
        unsafe {
            if let Some(rules) = json_rules {
                let grammar_text = CString::new(format!("{JSON_GRAMMAR}{rules}\n"))?;
                let grammar = (api.llama_sampler_init_grammar)(
                    self.vocab,
                    grammar_text.as_ptr(),
                    c"root".as_ptr(),
                );
                ensure!(!grammar.is_null(), "JSON 语法初始化失败");
                (api.llama_sampler_chain_add)(chain, grammar);
            }
            if temp == 0.0 {
                (api.llama_sampler_chain_add)(chain, (api.llama_sampler_init_greedy)());
            } else {
                (api.llama_sampler_chain_add)(chain, (api.llama_sampler_init_top_k)(top_k));
                (api.llama_sampler_chain_add)(chain, (api.llama_sampler_init_top_p)(top_p, 1));
                (api.llama_sampler_chain_add)(chain, (api.llama_sampler_init_temp)(temp));
                (api.llama_sampler_chain_add)(chain, (api.llama_sampler_init_dist)(seed));
            }
        }
        Ok(sampler)
    }

    pub fn request_sampler(
        &self,
        req: &crate::chat::Request,
        rules: Option<&str>,
    ) -> Result<Sampler> {
        let make = |format| {
            self.sampler(
                req.temperature.unwrap_or(0.0),
                req.top_p.unwrap_or(0.95),
                req.top_k.unwrap_or(20),
                req.seed.unwrap_or(u32::MAX),
                format,
            )
        };
        let mut sampler = make(rules)?;
        if rules.is_some() && req.thinking() {
            let mut ids = Vec::new();
            self.tokenize("</think>", true, &mut ids)?;
            ensure!(ids.len() == 1, "当前模型缺少思考结束标记");
            sampler.thinking = Some((ids[0], Box::new(make(None)?)));
        }
        Ok(sampler)
    }

    // If the unconstrained maximum is legal, it is also the constrained maximum.
    // Otherwise run the regular sampler over all candidates. Apply alone does not
    // advance the grammar, so either path accepts exactly one token per row.
    fn greedy_json_token(&self, sampler: &Sampler, row: i32) -> Option<Token> {
        let api = &self.backend.api;
        let raw = unsafe { (api.llama_get_logits_ith)(self.ctx, row) };
        let n = unsafe { (api.llama_vocab_n_tokens)(self.vocab) };
        if raw.is_null() || n <= 0 {
            return None;
        }
        let logits = unsafe { std::slice::from_raw_parts(raw, n as usize) };
        let mut best = 0;
        for i in 1..logits.len() {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let mut candidate = native::Candidate {
            id: best as Token,
            logit: logits[best],
            probability: 0.0,
        };
        let mut trial = native::Candidates {
            data: &mut candidate,
            size: 1,
            selected: -1,
            sorted: true,
        };
        unsafe { (api.llama_sampler_apply)(sampler.chain, &mut trial) };
        if trial.selected != 0 || !candidate.logit.is_finite() {
            return None;
        }
        unsafe { (api.llama_sampler_accept)(sampler.chain, candidate.id) };
        Some(candidate.id)
    }

    pub fn sample(&self, sampler: &mut Sampler, row: i32) -> Result<Token> {
        if let Some((end, free)) = &mut sampler.thinking {
            let id = unsafe { (self.backend.api.llama_sampler_sample)(free.chain, self.ctx, row) };
            ensure!(id >= 0, "思考采样失败");
            if id == *end {
                sampler.thinking = None;
            }
            return Ok(id);
        }
        if sampler.greedy_json
            && let Some(id) = self.greedy_json_token(sampler, row)
        {
            return Ok(id);
        }
        let id = unsafe { (self.backend.api.llama_sampler_sample)(sampler.chain, self.ctx, row) };
        ensure!(id >= 0, "采样失败");
        Ok(id)
    }
}

pub struct Sampler {
    chain: Handle,
    api: Rc<Api>,
    greedy_json: bool,
    thinking: Option<(Token, Box<Sampler>)>,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        unsafe { (self.api.llama_sampler_free)(self.chain) }
    }
}
