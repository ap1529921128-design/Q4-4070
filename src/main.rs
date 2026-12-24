mod backend;
mod chat;
mod dflash;
mod engine;
mod native;
mod schema;
mod server;
mod weights;

use anyhow::{Context, Result, bail, ensure};
use backend::{Backend, Model};
use chat::Request;
use engine::Engine;
use serde_json::json;
use std::io::{self, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const HELP: &str = "Q4-4070 · 默认 Qwen4-35B-A3B UD-Q4_K_XL
  q4-4070 --version                 显示引擎版本
  q4-4070 check                     核对权重路径、运行库和 CUDA
  q4-4070 serve                     启动本机 API（默认模式）
  q4-4070 chat                      终端多轮对话，/clear 清空，/exit 退出
  q4-4070 ask \"你的问题\"            单次问答
  --runtime-dir b13132运行库目录  --draft-model DFlash2文件
  --model GGUF首片  --ple 单独的嵌入分片  --draft auto|dflash2|suffix|off  --draft-min 0.5
  --port 8464  --ctx 16384  --cache-mib 6528  --batch 1024  --threads 6
  --kv f16|q8_0|q4_0
  --load auto|mmap|ram  --cpu-share 0.0  --gpu-sampling on|off  --profile standard|agent";

pub struct Options {
    path: String,
    ple: Option<String>,
    ctx: u32,
    cache: usize,
    draft: String,
    draft_path: String,
    draft_min: f32,
    batch: usize,
    threads: i32,
    load: i32,
    share: f32,
    gpu_sampling: bool,
    agent: bool,
    kv: &'static str,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "serve".to_string());
    if matches!(command.as_str(), "-V" | "--version") {
        println!("Q4-4070 v{VERSION}");
        return Ok(());
    }
    if matches!(command.as_str(), "-h" | "--help" | "help") {
        println!("{HELP}");
        return Ok(());
    }
    ensure!(
        matches!(command.as_str(), "ask" | "check" | "serve" | "chat"),
        "{HELP}"
    );
    let question = if command == "ask" {
        Some(args.next().context(HELP)?)
    } else {
        None
    };
    let exe = std::env::current_exe()?;
    let base = exe.parent().context("无法定位程序目录")?;
    let setting = |name: &str, default: &str| -> Result<String> {
        std::env::var_os(name)
            .filter(|path| !path.is_empty())
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| base.join(default))
            .into_os_string()
            .into_string()
            .map_err(|_| anyhow::anyhow!("{name} 路径无效"))
    };
    let mut runtime_dir = setting("Q4_RUNTIME_DIR", r"runtime\b13132")?;
    let default_model = setting(
        "Q4_UD_MODEL",
        r"models\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    )?;
    let mut port: u16 = 8464;
    let mut cfg = Options {
        path: default_model.clone(),
        draft_path: setting("Q4_DRAFT_MODEL", r"models\qwen4-dflash2-q8.gguf")?,
        ple: None,
        ctx: 16384,
        cache: 6528,
        draft: "auto".to_string(),
        draft_min: 0.5,
        batch: 1024,
        threads: 6,
        load: -1,
        share: 0.0,
        gpu_sampling: true,
        agent: false,
        kv: "f16",
    };
    while let Some(key) = args.next() {
        let value = args.next().context(HELP)?;
        match key.as_str() {
            "--port" => port = value.parse()?,
            "--ctx" => cfg.ctx = value.parse()?,
            "--kv" => {
                cfg.kv = match value.as_str() {
                    "f16" => "f16",
                    "q8_0" => "q8_0",
                    "q4_0" => "q4_0",
                    _ => bail!("{HELP}"),
                }
            }
            "--cache-mib" => cfg.cache = value.parse()?,
            "--runtime-dir" => runtime_dir = value,
            "--draft-model" => cfg.draft_path = value,
            "--model" => cfg.path = value,
            "--ple" => cfg.ple = Some(value),
            "--draft" => cfg.draft = value,
            "--draft-min" => cfg.draft_min = value.parse()?,
            "--cpu-share" => cfg.share = value.parse()?,
            "--batch" => cfg.batch = value.parse()?,
            "--threads" => cfg.threads = value.parse()?,
            "--profile" => {
                cfg.agent = match value.as_str() {
                    "standard" => false,
                    "agent" => true,
                    _ => bail!("{HELP}"),
                }
            }
            "--gpu-sampling" => {
                cfg.gpu_sampling = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => bail!("{HELP}"),
                }
            }
            "--load" => {
                cfg.load = match value.as_str() {
                    "auto" => -1,
                    "mmap" => 1,
                    "ram" => 0,
                    _ => bail!("{HELP}"),
                }
            }
            _ => bail!("{HELP}"),
        }
    }
    ensure!(
        matches!(cfg.draft.as_str(), "auto" | "dflash2" | "suffix" | "off")
            && (0.0..=1.0).contains(&cfg.draft_min)
            && (0.0..=1.0).contains(&cfg.share)
            && (1..=12).contains(&cfg.threads)
            && matches!(cfg.batch, 128 | 256 | 512 | 1024 | 2048),
        "{HELP}"
    );
    if cfg.draft == "auto" {
        cfg.draft = if cfg.path == default_model && std::path::Path::new(&cfg.draft_path).is_file()
        {
            "dflash2"
        } else {
            "suffix"
        }
        .into();
    }
    if cfg.draft == "dflash2" {
        ensure!(
            std::path::Path::new(&cfg.draft_path).is_file(),
            "找不到草稿 {}，请先执行 python tools/prepare_dflash.py 或用 --draft-model 指定草稿",
            cfg.draft_path
        );
    }
    let ctx = cfg.ctx;
    let cache = cfg.cache;
    ensure!(
        (1024..=65535).contains(&port) && !matches!(port, 8456 | 8462),
        "请选择独立端口"
    );
    ensure!(
        (2048..=278528).contains(&ctx) && ctx.is_multiple_of(256),
        "ctx 应为 2048 到 278528 之间的 256 倍数"
    );
    ensure!(
        cache <= 8192 && cache.is_multiple_of(128),
        "缓存上限应为 0 到 8192 之间的 128 倍数"
    );
    let start = Instant::now();
    let listener = if command == "serve" {
        Some(
            TcpListener::bind((Ipv4Addr::LOCALHOST, port))
                .with_context(|| format!("端口 {port} 已占用"))?,
        )
    } else {
        None
    };
    let backend = Backend::open(&runtime_dir)?;
    let weights = weights::inspect(&backend.api, &cfg.path, cfg.ple.as_deref())?;
    println!(
        "{} · {} 片 · 专家 {:.2} GiB · 分层嵌入 {:.2} GiB · 其余 {:.2} GiB",
        weights.arch, weights.shards, weights.experts, weights.ple, weights.other
    );
    let gpu = backend.device();
    println!(
        "Q4-4070 v{VERSION} · {} · CUDA 可用 {} / {} MiB",
        gpu.name, gpu.free_mib, gpu.total_mib
    );
    ensure!(
        matches!(
            weights.arch.as_str(),
            "qwen4exp" | "qwen35" | "qwen35moe" | "qwen2" | "qwen3" | "qwen3moe"
        ),
        "尚未适配 {} 的模型模板",
        weights.arch
    );
    ensure!(
        weights.arch == "qwen4exp" || cfg.draft != "dflash2",
        "DFlash2 仅适配 Qwen4-35B-A3B"
    );
    ensure!(
        !cfg.agent || weights.arch == "qwen4exp",
        "agent 配置需要 Qwen4"
    );
    ensure!(
        ctx <= weights.context,
        "模型的上下文上限为 {}",
        weights.context
    );
    ensure!(
        weights.arch == "qwen4exp" || (ctx <= 65536 && cfg.kv == "f16"),
        "当前仅 Qwen4 支持量化 KV 或超过 65536 的上下文"
    );
    let (physical, commit) = native::memory_gib()?;
    let pinned = weights.required_gib(-1);
    if cfg.load == -1 && weights.experts > 0.0 && (physical < pinned || commit < pinned + 5.0) {
        eprintln!("可用物理内存 {physical:.1} GiB，可提交 {commit:.1} GiB，自动切换可分页 mmap");
        cfg.load = 1;
    }
    let required = weights.required_gib(cfg.load);
    println!(
        "{} · 主机内存预算 {required:.1} GiB · 草稿 {} · KV {} · 上下文 {}",
        cfg.path, cfg.draft, cfg.kv, cfg.ctx
    );
    if command == "check" {
        println!("b13132 接口及 GGUF 分片结构校验通过");
        return Ok(());
    }
    let committed = match cfg.load {
        0 => required + 5.0,
        -1 => weights.experts + 7.0,
        _ => 7.0,
    };
    ensure!(
        commit >= committed,
        "系统可提交内存 {commit:.1} GiB，当前模式需 {committed:.1} GiB"
    );
    let _lease = native::ModelLease::acquire(required)?;
    for p in [8456, 8462] {
        ensure!(
            TcpStream::connect_timeout(
                &(Ipv4Addr::LOCALHOST, p).into(),
                Duration::from_millis(100)
            )
            .is_err(),
            "检测到本机模型端口 {p} 已在使用，请先退出该模型。"
        );
    }
    let model = Model::load(backend, &cfg, &weights)?;
    if let Some(listener) = listener {
        return server::serve(listener, model, start.elapsed().as_secs_f64());
    }
    let mut engine = Engine::new(model);
    let mut history = vec![];
    if question.is_none() {
        println!("输入中文或代码问题。/clear 清空对话，/exit 退出。");
    }
    loop {
        let input = if let Some(q) = &question {
            q.clone()
        } else {
            print!("\n你 › ");
            io::stdout().flush()?;
            let mut line = String::new();
            if io::stdin().read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim();
            if line == "/exit" {
                break;
            }
            if line == "/clear" {
                engine.reset();
                history.clear();
                continue;
            }
            if line.is_empty() {
                continue;
            }
            line.to_string()
        };
        history.push(json!({"role":"user","content":input}));
        let mut req: Request = serde_json::from_value(json!({"messages":history}))?;
        req.prepare(cfg.agent)?;
        print!("Q4-4070 › ");
        let result = engine.generate(
            &req,
            "console",
            |delta| {
                if let Some(text) = delta["content"].as_str() {
                    print!("{text}");
                    io::stdout().flush()?;
                }
                Ok(())
            },
            || false,
        );
        let done = match result {
            Ok(done) => done,
            Err(e) if question.is_none() => {
                engine.reset();
                history.pop();
                eprintln!("{e}。输入 /clear 可以清空上下文。");
                continue;
            }
            Err(e) => return Err(e),
        };
        history.push(done.message);
        let rate = done
            .metrics
            .decode_tok_s
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "—".into());
        println!(
            "\n{rate} t/s · 复用 {} token · {}",
            done.metrics.reused_tokens, done.metrics.finish
        );
        if question.is_some() {
            break;
        }
    }
    Ok(())
}
