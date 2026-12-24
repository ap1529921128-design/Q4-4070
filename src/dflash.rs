//! Single-sequence DFlash2. Only committed target rows enter the persistent draft KV.
use crate::native::{Api, Handle, Token};
use anyhow::{Result, ensure};
use std::ffi::CString;
use std::ptr::null_mut;
use std::rc::Rc;

pub const WIDTH: usize = 7;
const LAYERS: [i32; 5] = [20, 24, 28, 32, 36];
const HIDDEN: usize = 2048;
const K: usize = 16;
const MASK: Token = 248077;
const VOCAB: Token = 248320;
const INJECT: usize = 128;

pub struct Draft {
    api: Rc<Api>,
    model: Handle,
    ctx: Handle,
    memory: Handle,
    batch: Handle,
}

impl Drop for Draft {
    fn drop(&mut self) {
        unsafe {
            if !self.batch.is_null() {
                (self.api.llama_batch_ext_free)(self.batch);
            }
            if !self.ctx.is_null() {
                (self.api.llama_free)(self.ctx);
            }
            (self.api.llama_model_free)(self.model);
        }
    }
}

impl Draft {
    pub fn load(
        api: &Rc<Api>,
        target: Handle,
        devices: *mut Handle,
        capacity: u32,
        weights: &str,
    ) -> Result<Self> {
        let mut params = unsafe { (api.llama_model_default_params)() };
        params.devices = devices;
        params.gpu_layers = 99;
        params.progress_callback = Some(super::backend::weight_progress);
        let path = CString::new(weights)?;
        let model = unsafe { (api.llama_model_load_from_file)(path.as_ptr(), params) };
        eprintln!();
        ensure!(!model.is_null(), "DFlash2 加载失败，请检查 {weights}");
        let mut draft = Self {
            api: Rc::clone(api),
            model,
            ctx: null_mut(),
            memory: null_mut(),
            batch: null_mut(),
        };
        unsafe {
            let ids = (api.llama_model_target_layer_ids)(model);
            let vocab = (api.llama_model_get_vocab)(model);
            ensure!(
                (api.llama_model_dflash_variant)(model) == 1
                    && (api.llama_model_n_embd)(model) == HIDDEN as i32
                    && (api.llama_model_dflash_selector_top_k)(model) == K as i32
                    && (api.llama_model_target_layer_ids_n)(model) == LAYERS.len() as u32
                    && !ids.is_null()
                    && std::slice::from_raw_parts(ids, LAYERS.len()) == LAYERS
                    && !vocab.is_null()
                    && (api.llama_vocab_mask)(vocab) == MASK
                    && (api.llama_vocab_n_tokens)(vocab) == VOCAB,
                "草稿文件与本机 Qwen4 DFlash2 不匹配"
            );
            let mut cp = (api.llama_context_default_params)();
            cp.ctx_other = target;
            cp.ctx = capacity;
            cp.batch = INJECT as u32;
            cp.ubatch = cp.batch;
            cp.outputs = WIDTH as u32 + 1;
            cp.outputs_per_seq = cp.outputs;
            cp.sequences = 1;
            cp.flash = 1;
            draft.ctx = (api.llama_init_from_model)(model, cp);
            ensure!(!draft.ctx.is_null(), "DFlash2 上下文分配失败");
            for layer in LAYERS {
                (api.llama_set_embeddings_layer_inp)(target, layer as u32, true);
            }
            (api.llama_set_embeddings_layer_inp_dev)(target, true);
            ensure!(
                (api.llama_supports_embd_row)(draft.ctx),
                "当前后端无法在 GPU 上传递层特征"
            );
            (api.llama_set_embeddings_nextn)(draft.ctx, true, false);
            (api.llama_set_causal_attn)(draft.ctx, true);
            draft.memory = (api.llama_get_memory)(draft.ctx);
            draft.batch = (api.llama_batch_ext_init)(draft.ctx);
            ensure!(
                !draft.memory.is_null() && !draft.batch.is_null(),
                "草稿缓存初始化失败"
            );
        }
        Ok(draft)
    }

    pub fn context(&self) -> Handle {
        self.ctx
    }

    pub fn clear(&mut self) {
        unsafe { (self.api.llama_memory_clear)(self.memory, true) }
    }

    pub fn position(&self) -> usize {
        unsafe { ((self.api.llama_memory_seq_pos_max)(self.memory, 0) + 1) as usize }
    }

    // Token batches temporarily append the anchor and masks. Feature batches
    // append accepted target rows from its most recent decode, starting at row 0.
    fn process(
        &mut self,
        pos: usize,
        offset: usize,
        count: usize,
        anchor: Option<Token>,
    ) -> Result<()> {
        let api = &self.api;
        unsafe {
            (api.llama_batch_ext_clear)(self.batch);
            for i in 0..count {
                let index = match anchor {
                    Some(first) => (api.llama_batch_ext_add_token)(
                        self.batch,
                        0,
                        if i == 0 { first } else { MASK },
                    ),
                    None => (api.llama_batch_ext_add_embd_row)(self.batch, 0, (offset + i) as i32),
                };
                let p = (pos + i) as i32;
                ensure!(
                    index == i as i32
                        && (api.llama_batch_ext_set_pos)(self.batch, index, [p, p, p, 0].as_ptr())
                        && (api.llama_batch_ext_set_output_logits)(self.batch, index, false),
                    "无法设置草稿批次位置 {p}"
                );
            }
            let rc = (api.llama_process)(self.ctx, 1, self.batch);
            ensure!(rc == 0, "DFlash2 推理失败，状态码 {rc}");
        }
        Ok(())
    }

    pub fn inject(&mut self, pos: usize, count: usize) -> Result<()> {
        ensure!(
            self.position() == pos,
            "草稿位置异常，当前 {}，预期 {pos}",
            self.position()
        );
        for offset in (0..count).step_by(INJECT) {
            self.process(pos + offset, offset, INJECT.min(count - offset), None)?;
        }
        ensure!(self.position() == pos + count, "草稿上下文更新失败");
        Ok(())
    }

    pub fn predict(&mut self, block: &mut Vec<Token>, width: usize, min_prob: f32) -> Result<()> {
        ensure!(width > 0 && width <= WIDTH, "草稿块长度异常");
        let pos = self.position();
        self.process(pos, 0, width + 1, Some(block[0]))?;
        let data = unsafe { (self.api.llama_get_embeddings_nextn)(self.ctx) };
        ensure!(!data.is_null(), "DFlash2 缺少候选输出");
        let rows = unsafe { std::slice::from_raw_parts(data, (width + 1) * HIDDEN) };
        let mut previous = 0;
        for row in rows.chunks_exact(HIDDEN).skip(1) {
            let start = (previous + 1) * K;
            let scores = &row[start..start + K];
            let best = scores
                .iter()
                .enumerate()
                .fold(0, |a, (b, score)| if *score > scores[a] { b } else { a });
            if min_prob > 0.0 {
                let sum: f32 = scores.iter().map(|&x| (x - scores[best]).exp()).sum();
                if 1.0 / sum < min_prob {
                    break;
                }
            }
            let token = row[best];
            ensure!(
                token.fract() == 0.0 && (0.0..VOCAB as f32).contains(&token),
                "无效草稿 token"
            );
            block.push(token as Token);
            previous = best;
        }
        // The selector's temporary K/V must never leak into the next proposal.
        ensure!(
            unsafe { (self.api.llama_memory_seq_rm)(self.memory, 0, pos as i32, -1) },
            "草稿缓存回滚失败"
        );
        Ok(())
    }
}
