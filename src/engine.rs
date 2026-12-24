use crate::backend::{MAX_DRAFT, Model, Sampler};
use crate::chat::{Request, parse_calls};
use crate::native::Token;
use anyhow::{Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::time::Instant;

#[derive(Clone, Default, Serialize)]
pub struct Metrics {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub reused_tokens: usize,
    pub ttft_s: f64,
    pub elapsed_s: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: Option<f64>,
    pub spec_rounds: usize,
    pub spec_proposed_tokens: usize,
    pub spec_accepted_tokens: usize,
    pub spec_rollbacks: usize,
    pub spec_replays: usize,
    pub tool_draft_rounds: usize,
    pub tool_draft_accepted: usize,
    pub draft_s: f64,
    pub verify_s: f64,
    pub snapshot_mib: usize,
    pub shared_prefix_tokens: usize,
    pub finish: String,
}

pub struct Completion {
    pub message: Value,
    pub metrics: Metrics,
}

impl Completion {
    pub fn usage(&self) -> Value {
        let m = &self.metrics;
        json!({"prompt_tokens":m.prompt_tokens,"completion_tokens":m.completion_tokens,
            "total_tokens":m.prompt_tokens+m.completion_tokens,
            "prompt_tokens_details":{"cached_tokens":m.reused_tokens}})
    }
}

struct Prefix {
    tokens: Vec<Token>,
    state: Vec<u8>,
}

pub struct Engine {
    model: Model,
    // Only evaluated tokens, never a sampled but unevaluated next token.
    live: Vec<Token>,
    saved: Option<Prefix>,
    shared: Option<Prefix>,
}

impl Engine {
    pub fn new(model: Model) -> Self {
        Self {
            model,
            live: vec![],
            saved: None,
            shared: None,
        }
    }

    fn prefill(&mut self, tokens: &mut [Token], cancelled: &impl Fn() -> bool) -> Result<usize> {
        let end = tokens.len();
        let reusable = !self.live.is_empty()
            && self.live.len() < end
            && tokens.starts_with(&self.live)
            && self.model.position() == self.live.len();
        let mut used = if reusable { self.live.len() } else { 0 };
        let best = self
            .saved
            .iter()
            .chain(&self.shared)
            .filter(|entry| {
                entry.tokens.len() > used
                    && entry.tokens.len() < end
                    && tokens.starts_with(&entry.tokens)
            })
            .max_by_key(|entry| entry.tokens.len());
        if let Some(old) = best {
            self.model.clear();
            if self.model.restore(&old.state) && self.model.position() == old.tokens.len() {
                used = old.tokens.len();
            } else {
                self.model.clear();
                used = 0;
            }
        } else if used == 0 && self.model.position() > 0 {
            self.model.clear();
        }
        self.live.clear();
        // Save the prefix before the final token so restoring it can regenerate the logits.
        let save = end >= 128 && used < end - 1;
        let split = if save { end - 1 } else { end };
        if save {
            self.saved = None;
        }
        // Save a second checkpoint at a natural batch boundary. A new question
        // about the same report can then reuse most of the prefill without
        // splitting cold batches or relying on similarity of the question.
        let step = self.model.batch;
        let boundary = (split.saturating_sub(1).min(7168) / step) * step;
        let mut position = used;
        while position < split {
            ensure!(!cancelled(), "客户端已退出");
            let next = (position + step).min(split);
            self.model.decode(&mut tokens[position..next])?;
            position = next;
            if save && position == boundary && position >= 512 {
                self.shared = None;
                self.shared = self.model.snapshot(0).map(|state| Prefix {
                    tokens: tokens[..position].to_vec(),
                    state,
                });
            }
        }
        if save {
            let retained = self.shared.as_ref().map_or(0, |p| p.state.len());
            self.saved = self.model.snapshot(retained).map(|state| Prefix {
                tokens: tokens[..split].to_vec(),
                state,
            });
            self.model.decode(&mut tokens[split..])?;
        }
        ensure!(self.model.position() == end, "预填充位置异常");
        self.live.extend_from_slice(tokens);
        Ok(used)
    }

    // Each row predicts the following token. Only a consecutive matching prefix is committed.
    fn verify(
        &mut self,
        sampler: &mut Sampler,
        block: &mut Vec<Token>,
        stats: &mut Metrics,
    ) -> Result<Token> {
        if block.len() == 1 {
            self.model.decode(block)?;
            self.live.push(block[0]);
            return self.model.sample(sampler, -1);
        }
        stats.spec_proposed_tokens += block.len() - 1;
        stats.spec_rounds += 1;
        self.model.verify(block)?;
        let mut next = self.model.sample(sampler, 0)?;
        let mut keep = 1;
        while keep < block.len() && block[keep] == next && !self.model.is_end(next) {
            next = self.model.sample(sampler, keep as i32)?;
            keep += 1;
        }
        stats.spec_accepted_tokens += keep - 1;
        self.live.extend_from_slice(&block[..keep]);
        if keep < block.len() {
            stats.spec_rollbacks += 1;
            block.truncate(keep);
            if !self.model.truncate(self.live.len()) {
                // Rebuild from committed tokens if this backend cannot roll back a recurrent layer.
                stats.spec_replays += 1;
                self.model.clear();
                for batch in self.live.chunks_mut(self.model.batch) {
                    self.model.decode(batch)?;
                }
                // The sampler already accepted next. Sampling it twice would advance JSON state.
                return Ok(next);
            }
        }
        self.model.inject(keep)?;
        Ok(next)
    }

    pub fn generate(
        &mut self,
        req: &Request,
        id: &str,
        mut send: impl FnMut(Value) -> Result<()>,
        cancelled: impl Fn() -> bool,
    ) -> Result<Completion> {
        let start = Instant::now();
        let mut prompt = req.render(&self.model)?;
        ensure!(
            prompt.len() < self.model.capacity,
            "输入 {} token，达到上下文上限 {}",
            prompt.len(),
            self.model.capacity
        );
        let limit = req.max_output().min(self.model.capacity - prompt.len());
        let temp = req.temperature.unwrap_or(0.0);
        let mut width = if temp == 0.0 {
            req.q4_draft_tokens
                .unwrap_or(MAX_DRAFT)
                .min(self.model.rollback)
        } else {
            0
        };
        let use_neural = self.model.draft.is_some() && width > 0;
        if use_neural != self.model.use_neural {
            self.reset();
            self.model.use_neural = use_neural;
        }
        let min_prob = req.q4_draft_min_prob.unwrap_or(self.model.min_prob);
        let json_rules = req.json_rules()?;
        self.model
            .configure_sampling(temp == 0.0 && json_rules.is_none())?;
        let mut sampler = self.model.request_sampler(req, json_rules.as_deref())?;
        let mut m = Metrics {
            prompt_tokens: prompt.len(),
            ..Default::default()
        };
        m.reused_tokens = self.prefill(&mut prompt, &cancelled)?;
        m.snapshot_mib = self
            .saved
            .iter()
            .chain(&self.shared)
            .map(|entry| entry.state.len())
            .sum::<usize>()
            / 1024
            / 1024;
        m.shared_prefix_tokens = self.shared.as_ref().map_or(0, |p| p.tokens.len());
        let mut pending = self.model.sample(&mut sampler, -1)?;
        m.ttft_s = start.elapsed().as_secs_f64();
        m.prefill_tok_s = (m.prompt_tokens - m.reused_tokens) as f64 / m.ttft_s.max(0.000001);
        let mut output = Output::new(req.thinking(), !req.tools().is_empty());
        let mut last_token_s = m.ttft_s;
        while m.completion_tokens < limit && !self.model.is_end(pending) {
            ensure!(!cancelled(), "客户端已退出");
            let remaining = limit - m.completion_tokens;
            // Send the already sampled token before the next GPU round.
            if m.completion_tokens > 0 {
                last_token_s = start.elapsed().as_secs_f64();
            }
            output.push(self.model.piece(pending)?, &mut send)?;
            if remaining == 1 {
                m.completion_tokens += 1;
                break;
            }
            let mut block = vec![pending];
            let mut from_schema = false;
            if width > 0 {
                let before = Instant::now();
                let count = width.min(remaining - 1);
                if !output.xml.is_empty()
                    && let Some(tail) = req.tool_continuation(&output.xml)
                {
                    self.model.tokenize(&tail, true, &mut block)?;
                    block.truncate(count + 1);
                    from_schema = block.len() > 1;
                } else if let Some(drafter) = &mut self.model.draft {
                    drafter.predict(&mut block, count, min_prob)?;
                } else {
                    draft(&self.live, &mut block, count);
                }
                m.draft_s += before.elapsed().as_secs_f64();
            }
            let verify = Instant::now();
            pending = self.verify(&mut sampler, &mut block, &mut m)?;
            m.verify_s += verify.elapsed().as_secs_f64();
            if from_schema {
                m.tool_draft_rounds += 1;
                m.tool_draft_accepted += block.len() - 1;
            }
            if block.len() > 1 {
                last_token_s = start.elapsed().as_secs_f64();
            }
            for &token in &block[1..] {
                output.push(self.model.piece(token)?, &mut send)?;
            }
            m.completion_tokens += block.len();
            if m.spec_replays > 0
                || (self.model.draft.is_none()
                    && m.spec_rounds >= 4
                    && m.spec_accepted_tokens * 4 < m.spec_proposed_tokens)
            {
                width = 0;
            }
        }
        // Decode throughput is based on intervals between generated tokens, excluding prefill and EOS.
        if m.completion_tokens > 1 && last_token_s > m.ttft_s {
            m.decode_tok_s = Some((m.completion_tokens - 1) as f64 / (last_token_s - m.ttft_s));
        }
        let truncated = m.completion_tokens == limit;
        let (message, reason) = output.finish(req, id, truncated, &mut send)?;
        if !truncated && json_rules.is_some() {
            serde_json::from_str::<Value>(message["content"].as_str().unwrap_or_default())?;
        }
        m.finish = reason.to_owned();
        m.elapsed_s = start.elapsed().as_secs_f64();
        Ok(Completion {
            message,
            metrics: m,
        })
    }

    pub fn reset(&mut self) {
        self.live.clear();
        self.saved = None;
        self.shared = None;
        self.model.clear();
    }
}

// Look for an earlier occurrence of the 4-token suffix ending in the pending token.
// Restrict search cost for lengthy reports and never copy across the current boundary.
fn draft(history: &[Token], block: &mut Vec<Token>, width: usize) {
    const N: usize = 4;
    if history.len() < N + 1 {
        return;
    }
    let recent = &history[history.len().saturating_sub(8192)..];
    let suffix = &recent[recent.len() - (N - 1)..];
    if let Some(at) = recent[..recent.len() - 1]
        .windows(N)
        .rposition(|part| part[N - 1] == block[0] && part[..N - 1] == *suffix)
    {
        let from = at + N;
        block.extend_from_slice(&recent[from..(from + width).min(recent.len())]);
    }
}

struct Output {
    thinking: bool,
    tools: bool,
    text: String,
    reasoning: String,
    xml: String,
    bytes: Vec<u8>,
}

impl Output {
    fn new(thinking: bool, tools: bool) -> Self {
        Self {
            thinking,
            tools,
            text: String::new(),
            reasoning: String::new(),
            xml: String::new(),
            bytes: Vec::new(),
        }
    }

    fn push(&mut self, piece: Vec<u8>, send: &mut impl FnMut(Value) -> Result<()>) -> Result<()> {
        if self.thinking && piece == b"</think>" {
            self.thinking = false;
            return Ok(());
        }
        self.bytes.extend(piece);
        let Ok(part) = std::str::from_utf8(&self.bytes) else {
            ensure!(self.bytes.len() <= 4, "模型输出包含无效 UTF-8");
            return Ok(());
        };
        if self.thinking {
            self.reasoning.push_str(part);
            send(json!({"reasoning_content":part}))?;
        } else if self.tools && (part == "<tool_call>" || !self.xml.is_empty()) {
            self.xml.push_str(part);
        } else {
            self.text.push_str(part);
            send(json!({"content":part}))?;
        }
        self.bytes.clear();
        Ok(())
    }

    fn finish(
        self,
        req: &Request,
        id: &str,
        truncated: bool,
        send: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<(Value, &'static str)> {
        let mut msg = json!({"role":"assistant","content":self.text});
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(self.reasoning);
        }
        if truncated {
            return Ok((msg, "length"));
        }
        ensure!(self.bytes.is_empty(), "模型输出不完整");
        if self.xml.is_empty() {
            return Ok((msg, "stop"));
        }
        let calls = parse_calls(&self.xml, req.tools(), id)?;
        let mut chunks = calls.clone();
        for (index, call) in chunks.iter_mut().enumerate() {
            call["index"] = json!(index);
        }
        send(json!({"tool_calls":chunks}))?;
        msg["tool_calls"] = Value::Array(calls);
        Ok((msg, "tool_calls"))
    }
}
