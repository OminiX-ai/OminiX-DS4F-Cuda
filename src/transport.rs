use crate::runtime::{error, Principal, RpcError, Runtime};
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, State,
    },
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{delete, get, post},
    Json, Router,
};
use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::HashMap, fs, path::PathBuf, sync::Arc, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
    sync::mpsc,
};

#[derive(Deserialize)]
pub struct Token {
    token: String,
    principal: String,
    max_priority: u8,
    #[serde(default = "default_pin")]
    max_pinned_tokens: usize,
}
fn default_pin() -> usize {
    2_097_152
}
#[derive(Deserialize)]
#[serde(untagged)]
enum AuthFile {
    Array(Vec<Token>),
    Wrapped { tokens: Vec<Token> },
}
#[derive(Clone)]
pub struct App {
    pub runtime: Runtime,
    pub tokens: Arc<HashMap<String, Principal>>,
}
impl App {
    pub fn new(runtime: Runtime, path: &PathBuf) -> anyhow::Result<Self> {
        let tokens = match serde_json::from_slice::<AuthFile>(&fs::read(path)?)? {
            AuthFile::Array(v) => v,
            AuthFile::Wrapped { tokens } => tokens,
        };
        anyhow::ensure!(!tokens.is_empty(), "auth config cannot be empty");
        Ok(Self {
            runtime,
            tokens: Arc::new(
                tokens
                    .into_iter()
                    .map(|t| {
                        (
                            t.token,
                            Principal {
                                id: t.principal,
                                max_priority: t.max_priority,
                                max_pinned_tokens: t.max_pinned_tokens,
                            },
                        )
                    })
                    .collect(),
            ),
        })
    }
    fn principal(&self, headers: &HeaderMap) -> Result<Principal, StatusCode> {
        let bearer = headers
            .get("authorization")
            .and_then(|x| x.to_str().ok())
            .and_then(|x| x.strip_prefix("Bearer "))
            .ok_or(StatusCode::UNAUTHORIZED)?;
        self.tokens
            .get(bearer)
            .cloned()
            .ok_or(StatusCode::UNAUTHORIZED)
    }
}
pub fn router(app: App) -> Router {
    Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route("/readyz", get(|| async { Json(json!({"ready":true})) }))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/oasp/ws", get(ws_upgrade))
        .route("/v1/oasp/state", get(state))
        .route("/v1/oasp/kv/stats", get(kv_stats))
        .route("/v1/responses", post(responses))
        .route("/v1/responses/{id}", delete(delete_response))
        .route("/v1/responses/{id}/cancel", post(cancel_response))
        .route("/v1/oasp/reprioritize", post(reprioritize))
        .with_state(app)
}
async fn models(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    app.principal(&headers)?;
    Ok(Json(
        json!({"object":"list","data":[{"id":app.runtime.settings.model_id,"object":"model","loaded":true,"owned_by":"local","backend":app.runtime.backend_name(),"max_model_len":app.runtime.settings.context_limit}]}),
    ))
}
async fn metrics(State(app): State<App>) -> Response {
    let body = app.runtime.prometheus_metrics().await;
    Response::builder()
        .status(StatusCode::OK)
        .header(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )
        .body(axum::body::Body::from(body))
        .unwrap()
}
async fn state(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    app.principal(&headers)?;
    Ok(Json(app.runtime.telemetry()))
}
async fn kv_stats(State(app): State<App>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    app.principal(&headers)?;
    Ok(Json(
        app.runtime
            .kv_pin_stats()
            .await
            .unwrap_or_else(|| json!({"ok": false, "oasp_native": false})),
    ))
}
async fn ws_upgrade(
    State(app): State<App>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Result<Response, StatusCode> {
    let p = app.principal(&headers)?;
    Ok(ws
        .max_message_size(16 * 1024 * 1024)
        .on_upgrade(move |socket| ws_connection(socket, app.runtime, p)))
}
async fn ws_connection(socket: WebSocket, runtime: Runtime, principal: Principal) {
    let (mut sink, mut stream) = socket.split();
    let (tx, mut rx) = mpsc::unbounded_channel::<String>();
    let writer = tokio::spawn(async move {
        while let Some(wire) = rx.recv().await {
            if sink.send(Message::Text(wire.into())).await.is_err() {
                break;
            }
        }
    });
    let mut greeted = false;
    let mut telemetry = None;
    while let Some(Ok(msg)) = stream.next().await {
        match msg {
            Message::Text(text) => match serde_json::from_str::<Value>(&text) {
                Ok(v) => {
                    if !greeted {
                        if v["method"] != "oasp/hello" {
                            let _ = tx.send(error(
                                v.get("id").cloned().unwrap_or(Value::Null),
                                RpcError::new(-32600, "oasp/hello must be first"),
                            ));
                            continue;
                        }
                        runtime.handle(v.clone(), &principal, &tx).await;
                        greeted = v.pointer("/params/protocol") == Some(&json!("oasp/1.0-draft"))
                            || v.pointer("/params/protocol_version") == Some(&json!("1.0-draft"));
                        if greeted {
                            telemetry = push_telemetry(&runtime, &tx, &v);
                        }
                    } else {
                        let rt = runtime.clone();
                        let p = principal.clone();
                        let out = tx.clone();
                        tokio::spawn(async move {
                            rt.handle(v, &p, &out).await;
                        });
                    }
                }
                Err(_) => {
                    let _ = tx.send(error(Value::Null, RpcError::new(-32700, "parse_error")));
                }
            },
            Message::Close(_) => break,
            _ => {}
        }
    }
    if let Some(t) = telemetry {
        t.abort();
    }
    writer.abort();
}
fn push_telemetry(
    rt: &Runtime,
    tx: &mpsc::UnboundedSender<String>,
    hello: &Value,
) -> Option<tokio::task::JoinHandle<()>> {
    let interval = hello
        .pointer("/params/telemetry/engine_state_interval_ms")
        .and_then(Value::as_u64)
        .unwrap_or(500);
    if interval == 0 {
        return None;
    }
    let rt = rt.clone();
    let tx = tx.clone();
    Some(tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(interval.clamp(100, 10000)));
        loop {
            tick.tick().await;
            if tx
                .send(
                    json!({"jsonrpc":"2.0","method":"engine/state","params":rt.telemetry()})
                        .to_string(),
                )
                .is_err()
            {
                break;
            }
        }
    }))
}
pub struct SocketGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
}
impl Drop for SocketGuard {
    fn drop(&mut self) {
        use std::os::unix::fs::MetadataExt;
        if let Ok(meta) = fs::symlink_metadata(&self.path) {
            if (meta.dev(), meta.ino()) == (self.dev, self.ino) {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

pub fn bind_uds(path: PathBuf) -> anyhow::Result<(UnixListener, SocketGuard)> {
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::fs::PermissionsExt;
    if path.exists() {
        anyhow::bail!(
            "UDS path already exists; remove only your stopped service's socket: {}",
            path.display()
        );
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let listener = UnixListener::bind(&path)?;
    let meta = fs::symlink_metadata(&path)?;
    let guard = SocketGuard {
        path,
        dev: meta.dev(),
        ino: meta.ino(),
    };
    fs::set_permissions(&guard.path, fs::Permissions::from_mode(0o600))?;
    Ok((listener, guard))
}

pub async fn uds_listener(listener: UnixListener, runtime: Runtime) -> anyhow::Result<()> {
    loop {
        let (socket, _) = listener.accept().await?;
        let rt = runtime.clone();
        tokio::spawn(async move {
            let _ = uds_connection(socket, rt).await;
        });
    }
}
async fn uds_connection(socket: UnixStream, rt: Runtime) -> anyhow::Result<()> {
    let uid = socket.peer_cred()?.uid();
    let p = Principal {
        id: format!("unix:uid:{uid}"),
        max_priority: 255,
        max_pinned_tokens: default_pin(),
    };
    let (reader, mut writer) = socket.into_split();
    let (mut lines, (tx, mut rx)) = (
        BufReader::new(reader).lines(),
        mpsc::unbounded_channel::<String>(),
    );
    let send = tokio::spawn(async move {
        while let Some(wire) = rx.recv().await {
            if writer
                .write_all(format!("{wire}\n").as_bytes())
                .await
                .is_err()
            {
                break;
            }
        }
    });
    let mut greeted = false;
    let mut telemetry = None;
    while let Some(line) = lines.next_line().await? {
        if line.len() > 16 * 1024 * 1024 {
            break;
        }
        match serde_json::from_str::<Value>(&line) {
            Ok(v) => {
                if !greeted {
                    if v["method"] != "oasp/hello" {
                        let _ = tx.send(error(
                            v.get("id").cloned().unwrap_or(Value::Null),
                            RpcError::new(-32600, "oasp/hello must be first"),
                        ));
                        continue;
                    }
                    rt.handle(v.clone(), &p, &tx).await;
                    greeted = v.pointer("/params/protocol") == Some(&json!("oasp/1.0-draft"));
                    if greeted {
                        telemetry = push_telemetry(&rt, &tx, &v);
                    }
                } else {
                    let rt = rt.clone();
                    let p = p.clone();
                    let tx = tx.clone();
                    tokio::spawn(async move {
                        rt.handle(v, &p, &tx).await;
                    });
                }
            }
            Err(_) => {
                let _ = tx.send(error(Value::Null, RpcError::new(-32700, "parse_error")));
            }
        }
    }
    if let Some(t) = telemetry {
        t.abort();
    }
    send.abort();
    Ok(())
}
async fn call(rt: &Runtime, p: &Principal, method: &str, params: Value) -> Result<Value, Value> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    rt.handle(
        json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}),
        p,
        &tx,
    )
    .await;
    let wire = rx
        .recv()
        .await
        .ok_or(json!({"code":-32603,"message":"missing response"}))?;
    let v: Value = serde_json::from_str(&wire).unwrap_or(Value::Null);
    if !v["error"].is_null() {
        Err(v["error"].clone())
    } else {
        Ok(v["result"].clone())
    }
}
async fn delete_response(
    State(app): State<App>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let Ok(p) = app.principal(&headers) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let cid = app.runtime.resolve(&p, &id);
    match call(&app.runtime, &p, "ctx.drop", json!({"ctx_id":cid})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error":e}))).into_response(),
    }
}
async fn cancel_response(
    State(app): State<App>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    let Ok(p) = app.principal(&headers) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let tid = app.runtime.resolve(&p, &id);
    match call(&app.runtime, &p, "task.cancel", json!({"task_id":tid})).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => (StatusCode::NOT_FOUND, Json(json!({"error":e}))).into_response(),
    }
}
async fn reprioritize(
    State(app): State<App>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Response {
    let Ok(p) = app.principal(&headers) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    let id = body["id"].as_str().unwrap_or("");
    body["task_id"] = json!(app.runtime.resolve(&p, id));
    match call(&app.runtime, &p, "task.reprioritize", body).await {
        Ok(v) => Json(v).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(json!({"error":e}))).into_response(),
    }
}
async fn responses(
    State(app): State<App>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    let Ok(p) = app.principal(&headers) else {
        return StatusCode::UNAUTHORIZED.into_response();
    };
    if app.runtime.is_remote()
        && (body["model"]
            .as_str()
            .is_some_and(|v| v != app.runtime.settings.model_id)
            || body["tools"].as_array().is_some_and(|v| !v.is_empty())
            || !body["tool_choice"].is_null())
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"model mismatch or unsupported tools"})),
        )
            .into_response();
    }
    let parent = body["previous_response_id"]
        .as_str()
        .map(|v| app.runtime.resolve(&p, v));
    if body["generate"] == false {
        let mut params =
            json!({"model":app.runtime.settings.model_id,"items":body["input"],"warm":"eager"});
        if let Some(cid) = parent {
            params["parent_ctx_id"] = json!(cid);
        }
        if let Some(v) = body.get("instructions") {
            params["instructions"] = v.clone();
        }
        return match call(&app.runtime,&p,"ctx.fork",params).await{Ok(v)=>Json(json!({"id":v["ctx_id"],"object":"response","status":"completed","output":[],"usage":{"input_tokens":v["token_count"],"output_tokens":0,"total_tokens":v["token_count"],"input_tokens_details":{"cached_tokens":v["cached_tokens"]},"kv_tier":v["tier"]}})).into_response(),Err(e)=>(StatusCode::BAD_REQUEST,Json(json!({"error":e}))).into_response()};
    }
    let mut params = json!({"model":app.runtime.settings.model_id,"delta":body["input"],"generation":{"max_output_tokens":body.get("max_output_tokens").or_else(||body.get("max_tokens")).cloned().unwrap_or(json!(32)),"temperature":body.get("temperature").cloned().unwrap_or(json!(0))},"cache":{"read":true,"write":body.pointer("/x_ominix_cache/cache_retention")!=Some(&json!("none")),"on_complete":if body["store"]==false{"drop"}else{"keep"}},"schedule":body.get("x_ominix_schedule").cloned().unwrap_or(json!({}))});
    if let Some(cid) = parent {
        params["ctx_id"] = json!(cid);
    }
    if let Some(v) = body.get("instructions") {
        params["instructions"] = v.clone();
    }
    let (tx, mut rx) = mpsc::unbounded_channel();
    app.runtime
        .handle(
            json!({"jsonrpc":"2.0","id":1,"method":"task.submit","params":params}),
            &p,
            &tx,
        )
        .await;
    let Some(ack) = rx.recv().await else {
        return StatusCode::INTERNAL_SERVER_ERROR.into_response();
    };
    let ack: Value = serde_json::from_str(&ack).unwrap_or(Value::Null);
    if !ack["error"].is_null() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error":ack["error"]}))).into_response();
    }
    let tid = ack["result"]["task_id"].as_str().unwrap_or("").to_owned();
    if let Some(alias) = body
        .pointer("/x_ominix_schedule/task_id")
        .and_then(Value::as_str)
    {
        app.runtime.alias(&p, alias, &tid);
    }
    if body["stream"] == true {
        let rt = app.runtime.clone();
        let principal = p.clone();
        let tid = tid.clone();
        let stream = futures_util::stream::unfold(
            (rx, rt, principal, tid),
            |(mut rx, rt, p, tid)| async move {
                while let Some(wire) = rx.recv().await {
                    let v: Value = serde_json::from_str(&wire).unwrap_or(Value::Null);
                    let ev = &v["params"];
                    let kind = ev["type"].as_str().unwrap_or("");
                    let payload = if kind == "task.delta" {
                        Some(json!({"type":"response.output_text.delta","delta":ev["delta"]}))
                    } else if kind == "task.completed" {
                        if let Some(cid) = ev["output_ctx_id"].as_str() {
                            rt.alias(&p, &tid, cid);
                        }
                        Some(
                            json!({"type":if ev["status"]=="incomplete"{"response.incomplete"}else{"response.completed"},"response":response_value(&tid,ev)}),
                        )
                    } else if ["task.failed", "task.cancelled", "task.deadline_missed"]
                        .contains(&kind)
                    {
                        Some(json!({"type":"response.failed","response":{"id":tid,"error":ev}}))
                    } else {
                        None
                    };
                    if let Some(payload) = payload {
                        return Some((
                            Ok::<_, std::convert::Infallible>(
                                Event::default().data(payload.to_string()),
                            ),
                            (rx, rt, p, tid),
                        ));
                    }
                }
                None
            },
        );
        Sse::new(stream).into_response()
    } else {
        while let Some(wire) = rx.recv().await {
            let v: Value = serde_json::from_str(&wire).unwrap_or(Value::Null);
            let ev = &v["params"];
            if ev["type"] == "task.completed" {
                if let Some(cid) = ev["output_ctx_id"].as_str() {
                    app.runtime.alias(&p, &tid, cid);
                }
                return Json(response_value(&tid, ev)).into_response();
            }
            if ["task.failed", "task.cancelled", "task.deadline_missed"]
                .contains(&ev["type"].as_str().unwrap_or(""))
            {
                return (StatusCode::BAD_REQUEST, Json(json!({"error":ev}))).into_response();
            }
        }
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    }
}
fn response_value(id: &str, ev: &Value) -> Value {
    let mut usage = ev["usage"].clone();
    usage["kv_tier"] = ev["kv_tier"].clone();
    json!({"id":id,"object":"response","status":ev["status"],"output":ev["output"],"usage":usage,"model":"Qwen3-0.6B","timing":ev["timing"]})
}
