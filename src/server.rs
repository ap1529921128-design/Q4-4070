use crate::{
    VERSION,
    backend::Model,
    chat::{MODEL_ID, Request},
    engine::{Completion, Engine, Metrics},
};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::convert::Infallible;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

struct Job {
    id: String,
    request: Request,
    replies: mpsc::Sender<Event>,
}

enum Event {
    Delta(Value),
    Complete(Completion),
    Error(String),
}

#[derive(Default)]
struct Status {
    running: bool,
    waiting: usize,
    last: Option<Metrics>,
    completed: usize,
}

#[derive(Clone)]
struct Service {
    info: Value,
    agent: bool,
    status: Arc<Mutex<Status>>,
    jobs: mpsc::Sender<Job>,
}

fn error(message: &str) -> Value {
    json!({"error":{"message":message,"type":"inference_error"}})
}

async fn models() -> Json<Value> {
    Json(json!({"object":"list","data":[{"id":MODEL_ID,"object":"model","owned_by":"local"}]}))
}

async fn health(State(service): State<Service>) -> Json<Value> {
    let state = service.status.lock().unwrap();
    Json(json!({
        "status":"ok","version":VERSION,"model":MODEL_ID,
        "running":state.running,"waiting":state.waiting
    }))
}

async fn stats(State(service): State<Service>) -> Json<Value> {
    let state = service.status.lock().unwrap();
    let mut data = service.info.clone();
    data["version"] = json!(VERSION);
    data["queue"] = json!({"running":state.running,"waiting":state.waiting});
    data["completed"] = json!(state.completed);
    data["last_request"] = json!(state.last);
    Json(data)
}

async fn completions(State(service): State<Service>, Json(mut req): Json<Request>) -> Response {
    if let Err(e) = req.prepare(service.agent) {
        return (StatusCode::BAD_REQUEST, Json(error(&e.to_string()))).into_response();
    }
    static NUMBER: AtomicU64 = AtomicU64::new(1);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let id = format!(
        "chatcmpl-{created}-{}",
        NUMBER.fetch_add(1, Ordering::Relaxed)
    );
    let stream = req.stream;
    let usage = req
        .stream_options
        .as_ref()
        .is_some_and(|opt| opt["include_usage"] == true);
    let (tx, mut rx) = mpsc::channel(64);
    {
        let mut status = service.status.lock().unwrap();
        if service
            .jobs
            .try_send(Job {
                id: id.clone(),
                request: req,
                replies: tx,
            })
            .is_err()
        {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(error("推理队列已满"))).into_response();
        }
        status.waiting += 1;
    }
    if !stream {
        return match rx.recv().await {
            Some(Event::Complete(done)) => Json(json!({
                "id":id,"model":MODEL_ID,"object":"chat.completion","created":created,
                "choices":[{"index":0,"message":done.message,"finish_reason":done.metrics.finish}],
                "usage":done.usage()
            }))
            .into_response(),
            Some(Event::Error(msg)) => (StatusCode::BAD_REQUEST, Json(error(&msg))).into_response(),
            _ => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(error("推理线程已退出")),
            )
                .into_response(),
        };
    }
    let stream = ReceiverStream::new(rx).map(move |event| {
        let chunk = |delta: Value, finish: Value| {
            json!({
                "id":id,"created":created,"object":"chat.completion.chunk","model":MODEL_ID,
                "choices":[{"index":0,"delta":delta,"finish_reason":finish}]
            })
        };
        let data = match event {
            Event::Delta(delta) => format!("data: {}\n\n", chunk(delta, Value::Null)),
            Event::Complete(done) => {
                let mut text =
                    format!("data: {}\n\n", chunk(json!({}), json!(done.metrics.finish)));
                if usage {
                    let counts = json!({"id":id,"created":created,"object":"chat.completion.chunk",
                        "model":MODEL_ID,"choices":[],"usage":done.usage()});
                    text.push_str(&format!("data: {counts}\n\n"));
                }
                text.push_str("data: [DONE]\n\n");
                text
            }
            Event::Error(msg) => format!("data: {}\n\ndata: [DONE]\n\n", error(&msg)),
        };
        Ok::<_, Infallible>(data)
    });
    (
        [
            (header::CONTENT_TYPE, "text/event-stream; charset=utf-8"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(stream),
    )
        .into_response()
}

// The inference thread alone owns every CUDA and llama handle.
fn run_worker(mut engine: Engine, mut rx: mpsc::Receiver<Job>, status: Arc<Mutex<Status>>) {
    while let Some(Job {
        id,
        request,
        replies,
    }) = rx.blocking_recv()
    {
        {
            let mut state = status.lock().unwrap();
            state.waiting -= 1;
            state.running = true;
        }
        let send = |delta: Value| -> Result<()> {
            if request.stream {
                replies
                    .blocking_send(Event::Delta(delta))
                    .context("客户端已退出")?;
            }
            Ok(())
        };
        let result = send(json!({"role":"assistant"}))
            .and_then(|()| engine.generate(&request, &id, send, || replies.is_closed()));
        // Publish the matching metrics before the final packet can reach the client.
        let event = match result {
            Ok(done) => {
                let m = &done.metrics;
                let rate = m
                    .decode_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "—".into());
                println!(
                    "{} 入 {} · 复用 {} · 出 {} · {} t/s · 首字 {:.3}s · 总 {:.3}s · 草稿 {}/{}",
                    m.finish,
                    m.prompt_tokens,
                    m.reused_tokens,
                    m.completion_tokens,
                    rate,
                    m.ttft_s,
                    m.elapsed_s,
                    m.spec_accepted_tokens,
                    m.spec_proposed_tokens
                );
                let mut state = status.lock().unwrap();
                state.running = false;
                state.completed += 1;
                state.last = Some(m.clone());
                Event::Complete(done)
            }
            Err(e) => {
                engine.reset();
                status.lock().unwrap().running = false;
                Event::Error(format!("{e:#}"))
            }
        };
        let _ = replies.blocking_send(event);
    }
}

pub fn serve(listener: std::net::TcpListener, model: Model, ready_s: f64) -> Result<()> {
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    let info = json!({"model":MODEL_ID,"backend":"llama.cpp b13132 CUDA","gpu":model.device(),
        "profile":if model.agent {"agent"} else {"standard"},
        "kv":model.kv,
        "ready_s":ready_s,"ctx":model.capacity,"moe_cache_mib":model.cache_mib,
        "batch":model.batch,"architecture":model.arch,"weights":model.path,"gpu_sampling":model.gpu_sampling,
        "drafter":{"kind":if model.draft.is_some() {"dflash2"} else if model.rollback==0 {"off"} else {"suffix"},
        "max_tokens":model.rollback,"min_prob":model.min_prob}});
    let status = Arc::new(Mutex::new(Status::default()));
    let (jobs, rx) = mpsc::channel(4);
    let service = Service {
        info,
        agent: model.agent,
        status: status.clone(),
        jobs,
    };
    let server = std::thread::spawn(move || -> Result<()> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            let app = Router::new()
                .route("/health", get(health))
                .route("/v1/models", get(models))
                .route("/v1/stats", get(stats))
                .route("/v1/chat/completions", post(completions))
                .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
                .with_state(service);
            println!("Q4-4070 已就绪 · {ready_s:.1}s · http://127.0.0.1:{port}/v1 · {MODEL_ID}");
            println!("按 Ctrl+C 结束服务");
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await?;
            Ok(())
        })
    });
    run_worker(Engine::new(model), rx, status);
    server
        .join()
        .map_err(|_| anyhow::anyhow!("HTTP 服务线程异常退出"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn health_and_stats_report_the_package_version() {
        let (jobs, _rx) = mpsc::channel(1);
        let service = Service {
            info: json!({"model":MODEL_ID}),
            agent: false,
            status: Arc::default(),
            jobs,
        };
        let Json(health) = health(State(service.clone())).await;
        let Json(stats) = stats(State(service)).await;
        assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(stats["version"], health["version"]);
        assert_eq!(stats["model"], health["model"]);
    }

    #[tokio::test]
    async fn unmatched_tool_result_returns_400_before_queue_or_sse() {
        let (jobs, mut rx) = mpsc::channel(4);
        let service = Service {
            info: Value::Null,
            agent: true,
            status: Arc::new(Mutex::new(Status::default())),
            jobs,
        };
        for stream in [true, false] {
            let request = serde_json::from_value(json!({
                "stream":stream,
                "messages":[
                    {"role":"assistant","tool_calls":[{
                        "id":"a","type":"function","function":{"name":"scan_directory","arguments":"{}"}
                    }]},
                    {"role":"tool","tool_call_id":"b","content":"512"}
                ]
            })).unwrap();
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                completions(State(service.clone()), Json(request)),
            )
            .await
            .expect("invalid history was sent to the inference worker");
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
            assert!(matches!(
                rx.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
            assert_eq!(service.status.lock().unwrap().waiting, 0);
        }
    }
}
