mod remote;
use crate::backend::{normalize_items, render_messages, Backend, Snapshot};
use crate::sglang::Sglang;
use anyhow::Result;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicU8, Ordering},
        mpsc, Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokenizers::Tokenizer;
use tokio::sync::{mpsc::UnboundedSender, oneshot, watch};

pub type Out = UnboundedSender<String>;
pub type RpcResult = std::result::Result<Value, RpcError>;
#[derive(Clone, Debug)]
pub struct RpcError {
    pub code: i32,
    pub message: String,
    pub data: Value,
}
impl RpcError {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: Value::Null,
        }
    }
}
impl From<anyhow::Error> for RpcError {
    fn from(e: anyhow::Error) -> Self {
        Self::new(-32602, e.to_string())
    }
}
#[derive(Clone)]
pub struct Principal {
    pub id: String,
    pub max_priority: u8,
    pub max_pinned_tokens: usize,
}
#[derive(Clone)]
pub struct Settings {
    pub model_dir: PathBuf,
    pub model_id: String,
    pub cuda: bool,
    pub chunk: usize,
    pub slots: usize,
    pub context_limit: usize,
    pub cache_limit: usize,
    pub replay_capacity: usize,
    pub replay_ttl_ms: u64,
    pub idem_ttl_ms: u64,
    pub starvation_ms: u64,
    pub max_inflight: usize,
}
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}
fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}
fn terminal(s: &str) -> bool {
    matches!(s, "completed" | "failed" | "cancelled" | "deadline_missed")
}
fn default_priority(class: &str) -> u8 {
    match class {
        "interactive" => 220,
        "control" => 190,
        "batch" => 80,
        "background" => 20,
        _ => 140,
    }
}
fn priority_class(p: u8) -> &'static str {
    if p >= 200 {
        "interactive"
    } else if p >= 170 {
        "control"
    } else if p >= 110 {
        "agent"
    } else if p >= 40 {
        "batch"
    } else {
        "background"
    }
}
fn can(principal: &Principal, owner: &str, shared: &[String]) -> bool {
    principal.id == owner || shared.contains(&principal.id)
}
fn shared(v: &Value) -> Vec<String> {
    v.pointer("/acl/share_with")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Clone)]
struct Context {
    tools: Vec<Value>,
    parent: Option<String>,
    owner: String,
    shared: Vec<String>,
    messages: Vec<Value>,
    snapshot: Option<Snapshot>,
    token_count: usize,
    reserved_kv_tokens: usize,
    pinned_until: u64,
    home_dp_rank: Option<usize>,
    enable_thinking: bool,
    last_rid: Option<String>,
    engine_synced: bool,
    synced_ancestor: Option<(String, usize)>,
    pending_pin_ttl_ms: Option<u64>,
}
struct Subscriber {
    out: Out,
    watermark: u64,
}
struct Task {
    owner: String,
    shared: Vec<String>,
    state: String,
    group: Option<String>,
    priority: Arc<AtomicU8>,
    max_priority: u8,
    cancel: watch::Sender<bool>,
    events: VecDeque<Value>,
    seq: u64,
    received: Instant,
    last_served: Instant,
    params: Value,
    prompt: Vec<u32>,
    messages: Vec<Value>,
    parent: Option<String>,
    cached: usize,
    remaining: usize,
    finished_at: Option<u64>,
    subscribers: Vec<Subscriber>,
}
struct Group {
    owner: String,
    shared: Vec<String>,
    policy: Value,
    expected: Option<usize>,
    sealed: bool,
    state: String,
    required: Option<usize>,
    members: Vec<String>,
    winners: Vec<String>,
    straggler: bool,
    cancel_on_fail: bool,
    shared_ctx: Option<String>,
}
struct Idem {
    result: Option<RpcResult>,
    signal: watch::Sender<bool>,
    expires: u64,
}
#[derive(Default)]
struct Store {
    contexts: HashMap<String, Context>,
    tasks: HashMap<String, Task>,
    groups: HashMap<String, Group>,
    idem: HashMap<String, Idem>,
    aliases: HashMap<String, String>,
    prefill_tokens: u64,
    decode_steps: u64,
    forward_calls: u64,
    reused_tokens: u64,
    preemptions: u64,
    cancellations: u64,
    starvation_promotions: u64,
    prefill_ms_per_token: f64,
}
enum Command {
    Warm {
        ctx: String,
        tokens: Vec<u32>,
        parent: Option<String>,
        warm: bool,
        done: oneshot::Sender<RpcResult>,
    },
    Submit(String),
    Stop,
}
enum Executor {
    Candle {
        sender: mpsc::Sender<Command>,
        tokenizer: Box<Tokenizer>,
        template: String,
    },
    Sglang(Sglang),
}
#[derive(Clone)]
pub struct Runtime {
    store: Arc<Mutex<Store>>,
    executor: Arc<Executor>,
    pub settings: Arc<Settings>,
    pub epoch: String,
    pub kv_bytes_per_token: usize,
}

impl Runtime {
    pub fn start(settings: Settings) -> Result<Self> {
        let settings = Arc::new(settings);
        let store = Arc::new(Mutex::new(Store {
            prefill_ms_per_token: 1.0,
            ..Store::default()
        }));
        let (sender, receiver) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let s = settings.clone();
        let st = store.clone();
        std::thread::Builder::new()
            .name("cuda-worker".into())
            .spawn(
                move || match Backend::load(&s.model_dir, s.model_id.clone(), s.cuda) {
                    Ok(backend) => {
                        let _ = ready_tx.send(Ok((
                            backend.tokenizer.clone(),
                            backend.template.clone(),
                            backend.kv_bytes_per_token,
                        )));
                        worker(backend, s, st, receiver);
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                    }
                },
            )?;
        let (tokenizer, template, kv_bytes_per_token) =
            ready_rx.recv()?.map_err(|e| anyhow::anyhow!(e))?;
        Ok(Self {
            store,
            executor: Arc::new(Executor::Candle {
                sender,
                tokenizer: Box::new(tokenizer),
                template,
            }),
            settings,
            epoch: id("ep"),
            kv_bytes_per_token,
        })
    }
    pub fn stop(&self) {
        match self.executor.as_ref() {
            Executor::Candle { sender, .. } => {
                let _ = sender.send(Command::Stop);
            }
            Executor::Sglang(_) => {
                for t in self.store.lock().unwrap().tasks.values() {
                    t.cancel.send_replace(true);
                }
            }
        }
    }
    pub fn alias(&self, principal: &Principal, alias: &str, target: &str) {
        self.store
            .lock()
            .unwrap()
            .aliases
            .insert(format!("{}\0{alias}", principal.id), target.into());
    }
    pub fn resolve(&self, principal: &Principal, alias: &str) -> String {
        self.store
            .lock()
            .unwrap()
            .aliases
            .get(&format!("{}\0{alias}", principal.id))
            .cloned()
            .unwrap_or_else(|| alias.into())
    }
    pub fn telemetry(&self) -> Value {
        let st = self.store.lock().unwrap();
        let active = st.tasks.values().filter(|t| !terminal(&t.state)).count();
        if let Executor::Sglang(client) = self.executor.as_ref() {
            let replicas = client.dp_router.telemetry_replicas(
                &self.settings.model_id,
                self.settings.max_inflight,
                st.contexts.len(),
                st.reused_tokens,
                st.cancellations,
            );
            return json!({"engine_epoch_id":self.epoch,"ts_ms":now_ms(),"dp_size":client.dp_router.dp_size(),"replicas":replicas,
                "active_tasks":active,"max_inflight":self.settings.max_inflight,
                "implementation":{"backend":"sglang","slots_scope":"gateway_inflight","kv_managed_by":"sglang","dp_routing":"fits_first_dynamic","tier_migration":false}});
        }
        let hot = st
            .contexts
            .values()
            .map(|c| c.snapshot.as_ref().map_or(0, |s| s.tokens.len()))
            .sum::<usize>();
        json!({"engine_epoch_id":self.epoch,"ts_ms":now_ms(),"replicas":[{"id":"cuda-0","models":[self.settings.model_id],"active_slots":active.min(self.settings.slots),"max_slots":self.settings.slots,"waiting_count":active.saturating_sub(self.settings.slots),"prefill_queue_tokens":st.tasks.values().filter(|t|!terminal(&t.state)).map(|t|t.remaining).sum::<usize>(),"starvation_policy":"wrr_floor","preemption_mode":"pause_in_slot","overload":active>=32,"kv_occupancy":{"l1_entries":st.contexts.values().filter(|c|c.snapshot.is_some()).count(),"l1_tokens":hot,"l1_pct":100.0*hot as f64/self.settings.cache_limit.max(1) as f64,"cached_tokens":hot,"logical_estimated_bytes":hot*self.kv_bytes_per_token},"counters":{"prefill_tokens_total":st.prefill_tokens,"decode_steps_total":st.decode_steps,"cuda_forward_calls":st.forward_calls,"reused_tokens_total":st.reused_tokens,"preemptions_total":st.preemptions,"cancellations_total":st.cancellations,"starvation_promotions_total":st.starvation_promotions},"stored_contexts":st.contexts.len()}],"implementation":{"backend":if self.settings.cuda{"candle_cuda_f32"}else{"candle_cpu_f32"},"real_model":true,"continuous_batching":false,"tier_migration":false,"scheduler_status":"experimental"}})
    }
    pub async fn handle(&self, request: Value, principal: &Principal, out: &Out) {
        let request_id = request.get("id").cloned();
        let method = match request["method"].as_str().unwrap_or("") {
            "ctx.create" => "ctx.fork",
            method => method,
        };
        let p = request.get("params").cloned().unwrap_or(json!({}));
        if request["jsonrpc"] != "2.0" || method.is_empty() {
            if let Some(i) = request_id {
                let _ = out.send(error(i, RpcError::new(-32600, "invalid JSON-RPC request")));
            }
            return;
        }
        if method == "task.attach" {
            if let Some(i) = request_id {
                self.attach_response(i, &p, principal, out);
            }
            return;
        }
        let idem_key = if ["ctx.fork", "task.submit", "group.create"].contains(&method) {
            p["idempotency_key"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|k| format!("{}\0{method}\0{k}", principal.id))
        } else {
            None
        };
        let mut duplicate = false;
        if let Some(ref key) = idem_key {
            loop {
                let mut wait = None;
                let mut ready = None;
                {
                    let mut st = self.store.lock().unwrap();
                    st.idem
                        .retain(|_, v| v.result.is_none() || v.expires > now_ms());
                    if let Some(entry) = st.idem.get(key) {
                        if let Some(result) = &entry.result {
                            ready = Some(result.clone());
                        } else {
                            wait = Some(entry.signal.subscribe());
                        }
                    } else {
                        let (tx, _) = watch::channel(false);
                        st.idem.insert(
                            key.clone(),
                            Idem {
                                result: None,
                                signal: tx,
                                expires: now_ms() + self.settings.idem_ttl_ms,
                            },
                        );
                    }
                }
                if let Some(mut result) = ready {
                    duplicate = true;
                    if let Ok(v) = &mut result {
                        v["deduplicated"] = json!(true);
                    }
                    self.send_result(
                        request_id.clone(),
                        method,
                        result,
                        principal,
                        out,
                        duplicate,
                    );
                    return;
                }
                if let Some(mut rx) = wait {
                    let _ = rx.changed().await;
                    continue;
                }
                break;
            }
        }
        let result = self.dispatch(method, &p, principal).await;
        if let Some(key) = idem_key {
            let mut st = self.store.lock().unwrap();
            if let Some(e) = st.idem.get_mut(&key) {
                e.expires = now_ms().saturating_add(self.settings.idem_ttl_ms);
                e.result = Some(result.clone());
                let _ = e.signal.send(true);
            }
        }
        self.send_result(request_id, method, result, principal, out, duplicate);
    }
    fn send_result(
        &self,
        request_id: Option<Value>,
        method: &str,
        result: RpcResult,
        principal: &Principal,
        out: &Out,
        duplicate: bool,
    ) {
        let Some(i) = request_id else { return };
        match result {
            Err(e) => {
                let _ = out.send(error(i, e));
            }
            Ok(v) => {
                if method == "task.submit" {
                    let tid = v["task_id"].as_str().unwrap_or("");
                    let mut st = self.store.lock().unwrap();
                    if let Some(t) = st.tasks.get_mut(tid) {
                        if can(principal, &t.owner, &t.shared) {
                            let _ = out.send(ok(i, v.clone()));
                            let from = if duplicate {
                                t.events
                                    .front()
                                    .and_then(|e| e["seq"].as_u64())
                                    .unwrap_or(1)
                                    .saturating_sub(1)
                            } else {
                                0
                            };
                            subscribe(t, from, out);
                            return;
                        }
                    }
                }
                let _ = out.send(ok(i, v));
            }
        }
    }
    fn attach_response(&self, i: Value, p: &Value, principal: &Principal, out: &Out) {
        let mut st = self.store.lock().unwrap();
        let tid = p["task_id"].as_str().unwrap_or("");
        let after = p["after_seq"].as_u64().unwrap_or(0);
        let result = (|| -> RpcResult {
            let t = st
                .tasks
                .get_mut(tid)
                .ok_or_else(|| RpcError::new(-32011, "task_not_found"))?;
            if !can(principal, &t.owner, &t.shared) {
                return Err(RpcError::new(-32003, "permission_denied"));
            }
            let earliest = t
                .events
                .front()
                .and_then(|e| e["seq"].as_u64())
                .unwrap_or(t.seq + 1);
            if after > t.seq {
                return Err(RpcError::new(-32602, "future cursor"));
            }
            if after + 1 < earliest {
                return Err(RpcError {
                    code: -32013,
                    message: "replay_cursor_expired".into(),
                    data: json!({"earliest_seq":earliest,"latest_seq":t.seq}),
                });
            }
            Ok(
                json!({"task_id":tid,"state":t.state,"replayed":t.events.iter().filter(|e|e["seq"].as_u64().unwrap_or(0)>after).count(),"earliest_seq":earliest,"latest_seq":t.seq}),
            )
        })();
        match result {
            Ok(v) => {
                let _ = out.send(ok(i, v));
                subscribe(st.tasks.get_mut(tid).unwrap(), after, out);
            }
            Err(e) => {
                let _ = out.send(error(i, e));
            }
        }
    }
    async fn dispatch(&self, method: &str, p: &Value, principal: &Principal) -> RpcResult {
        match method {
            "oasp/hello" => {
                let proto_ok = p["protocol"] == "oasp/1.0-draft"
                    || p["protocol_version"] == "1.0-draft";
                if !proto_ok {
                    return Err(RpcError::new(-32602, "unsupported protocol"));
                }
                let accepted = if p["profiles"]
                    .as_array()
                    .is_some_and(|a| !a.contains(&json!("oasp.core.v1")) && !a.contains(&json!("core")))
                {
                    vec![]
                } else {
                    vec!["oasp.core.v1"]
                };
                if let Executor::Sglang(client) = self.executor.as_ref() {
                    let features = if client.supports_kv_pin {
                        json!(["sglang_text", "group_coordination", "pin_leases"])
                    } else {
                        json!(["sglang_text", "group_coordination"])
                    };
                    let max_pinned = if client.supports_kv_pin {
                        principal.max_pinned_tokens
                    } else {
                        0
                    };
                    let kv_tiers = if client.supports_kv_pin {
                        json!(["l1"])
                    } else {
                        json!([])
                    };
                    return Ok(
                        json!({"protocol":"oasp/1.0-draft","server":{"name":"ominix-ds4f-cuda","version":env!("CARGO_PKG_VERSION")},
                        "engine_epoch_id":self.epoch,"principal_id":principal.id,"accepted_profiles":accepted,
                        "experimental_features":features,
                        "limits":{"replay_capacity_events":self.settings.replay_capacity,"replay_ttl_ms":self.settings.replay_ttl_ms,"idempotency_ttl_ms":self.settings.idem_ttl_ms,"max_priority":principal.max_priority,"max_class":priority_class(principal.max_priority),"max_pinned_tokens":max_pinned},
                        "models":[{"id":self.settings.model_id,"modality":"llm","context_window":self.settings.context_limit,"kv_tiers":kv_tiers,"preemption_modes":[],"supports_constraints":[]}],
                        "engine_state":self.telemetry()}),
                    );
                }
                Ok(
                    json!({"protocol":"oasp/1.0-draft","server":{"name":"ominix-ds4f-cuda","version":env!("CARGO_PKG_VERSION")},"engine_epoch_id":self.epoch,"principal_id":principal.id,"accepted_profiles":accepted,"experimental_features":["priority_chunk_scheduler","group_coordination","pin_leases"],"limits":{"replay_capacity_events":self.settings.replay_capacity,"replay_ttl_ms":self.settings.replay_ttl_ms,"idempotency_ttl_ms":self.settings.idem_ttl_ms,"max_priority":principal.max_priority,"max_class":priority_class(principal.max_priority),"max_pinned_tokens":principal.max_pinned_tokens},"models":[{"id":self.settings.model_id,"modality":"llm","context_window":self.settings.context_limit,"kv_tiers":["l1"],"preemption_modes":["pause_in_slot"],"supports_constraints":[]}],"engine_state":self.telemetry()}),
                )
            }
            "engine/state.get" => Ok(self.telemetry()),
            "ctx.fork" | "ctx.create" => self.fork(p, principal).await,
            "task.submit" => self.submit(p, principal),
            "ctx.inspect" | "ctx.pin" | "ctx.unpin" | "ctx.hint" | "ctx.drop" => {
                self.context_method(method, p, principal).await
            }
            "task.cancel" | "task.reprioritize" => {
                let mut st = self.store.lock().unwrap();
                let tid = p["task_id"].as_str().unwrap_or("");
                let t = st
                    .tasks
                    .get_mut(tid)
                    .ok_or_else(|| RpcError::new(-32011, "task_not_found"))?;
                if !can(principal, &t.owner, &t.shared) {
                    return Err(RpcError::new(-32003, "permission_denied"));
                }
                if self.is_remote() && method == "task.reprioritize" {
                    return Err(RpcError::new(
                        -32601,
                        "SGLang in-flight reprioritization unavailable",
                    ));
                }
                if method == "task.cancel" {
                    t.cancel.send_replace(true);
                    Ok(
                        json!({"task_id":tid,"cancelled":true,"already_terminal":terminal(&t.state)}),
                    )
                } else {
                    let requested = p["priority"].as_u64().unwrap_or(128).min(255) as u8;
                    let priority = p["priority"]
                        .as_u64()
                        .map(|n| n.min(255) as u8)
                        .unwrap_or_else(|| default_priority(p["class"].as_str().unwrap_or("agent")))
                        .min(principal.max_priority);
                    t.priority.store(priority, Ordering::Relaxed);
                    Ok(
                        json!({"task_id":tid,"priority":priority,"class":priority_class(priority),"clamped":requested>priority,"updated":!terminal(&t.state),"effective_schedule":{"priority":priority,"class":priority_class(priority)}}),
                    )
                }
            }
            "group.create" => {
                if self.is_remote() && p["straggler_boost"] == true {
                    return Err(RpcError::new(-32602, "straggler boost unavailable"));
                }
                let policy = p.get("policy").cloned().unwrap_or(json!("all"));
                let required = if policy == "race" {
                    Some(1)
                } else if policy == "all" {
                    None
                } else {
                    Some(
                        policy["quorum"]
                            .as_u64()
                            .filter(|n| *n > 0)
                            .ok_or_else(|| RpcError::new(-32602, "invalid group policy"))?
                            as usize,
                    )
                };
                let expected = p["expected_members"].as_u64().map(|n| n as usize);
                if expected == Some(0) || expected.is_some_and(|n| required.is_some_and(|r| r > n))
                {
                    return Err(RpcError::new(-32602, "invalid expected_members"));
                }
                let shared_ctx = p["shared_ctx_id"].as_str().map(str::to_owned);
                let mut st = self.store.lock().unwrap();
                if let Some(ref cid) = shared_ctx {
                    checked_context(&st, cid, principal)?;
                }
                let gid = id("grp");
                st.groups.insert(
                    gid.clone(),
                    Group {
                        owner: principal.id.clone(),
                        shared: shared(p),
                        policy: policy.clone(),
                        expected,
                        sealed: false,
                        state: "open".into(),
                        required,
                        members: vec![],
                        winners: vec![],
                        straggler: p["straggler_boost"].as_bool().unwrap_or(false),
                        cancel_on_fail: p["cancel_on_fail"].as_bool().unwrap_or(true),
                        shared_ctx,
                    },
                );
                Ok(
                    json!({"group_id":gid,"policy":policy,"expected_members":expected,"sealed":false,"deduplicated":false}),
                )
            }
            "group.status" | "group.seal" | "group.cancel" => {
                let gid = p["group_id"].as_str().unwrap_or("");
                let mut st = self.store.lock().unwrap();
                let g = st
                    .groups
                    .get_mut(gid)
                    .ok_or_else(|| RpcError::new(-32012, "group_not_found"))?;
                if !can(principal, &g.owner, &g.shared) {
                    return Err(RpcError::new(-32003, "permission_denied"));
                }
                if method == "group.seal" {
                    g.sealed = true;
                    if g.state == "open" {
                        g.state = "sealed".into();
                    }
                }
                if method == "group.cancel" {
                    g.sealed = true;
                    g.state = "cancelled".into();
                    let members = g.members.clone();
                    for tid in members {
                        if let Some(t) = st.tasks.get(&tid) {
                            if !terminal(&t.state) {
                                t.cancel.send_replace(true);
                            }
                        }
                    }
                }
                evaluate_group(&mut st, gid);
                Ok(group_status(&st, gid))
            }
            "task.pause" | "task.resume" => {
                Err(RpcError::new(-32601, "checkpoint_l15 is not implemented"))
            }
            _ => Err(RpcError::new(-32601, "method_not_found")),
        }
    }
    async fn fork(&self, p: &Value, principal: &Principal) -> RpcResult {
        if let Some(model) = p["model"].as_str() {
            if model != self.settings.model_id {
                return Err(RpcError::new(-32602, "model_not_loaded"));
            }
        }
        if !self.is_remote() && p["tools"].as_array().is_some_and(|a| !a.is_empty()) {
            return Err(RpcError::new(
                -32602,
                "structured tools are not implemented in v0.1",
            ));
        }
        let parent = p["parent_ctx_id"].as_str().map(str::to_owned);
        let mut messages = if let Some(ref cid) = parent {
            checked_context(&self.store.lock().unwrap(), cid, principal)?.messages
        } else {
            vec![]
        };
        if let Some(instructions) = p["instructions"].as_str() {
            if parent.is_none() {
                messages.push(json!({"role":"system","content":instructions}));
            }
        }
        messages.extend(normalize_items(
            p.get("items")
                .or_else(|| p.get("input"))
                .unwrap_or(&Value::Null),
        )?);
        let (tokens, sender) = match self.executor.as_ref() {
            Executor::Sglang(client) => {
                return self
                    .remote_fork(client, p, principal, parent, messages)
                    .await
            }
            Executor::Candle {
                sender,
                tokenizer,
                template,
            } => (
                render_messages(tokenizer, template, &messages, false)?,
                sender,
            ),
        };
        if tokens.len() > self.settings.context_limit {
            return Err(context_error(tokens.len(), self.settings.context_limit));
        }
        let cid = id("ctx");
        let token_count = tokens.len();
        let warm = p["warm"].as_str().unwrap_or("eager") == "eager";
        if p["warm"]
            .as_str()
            .is_some_and(|v| !["eager", "lazy", "none"].contains(&v))
        {
            return Err(RpcError::new(-32602, "invalid warm mode"));
        }
        {
            let mut st = self.store.lock().unwrap();
            let pinned_until = if let Some(pin) = p.get("pin").filter(|v| !v.is_null()) {
                if !warm || pin["tier"].as_str().is_some_and(|v| v != "l1") {
                    return Err(RpcError::new(-32602, "fork pin requires eager physical l1"));
                }
                let used = st
                    .contexts
                    .values()
                    .filter(|c| c.owner == principal.id && c.pinned_until > now_ms())
                    .map(|c| c.token_count)
                    .sum::<usize>();
                if used + token_count > principal.max_pinned_tokens {
                    return Err(RpcError::new(-32003, "max_pinned_tokens exceeded"));
                }
                now_ms() + pin["ttl_ms"].as_u64().unwrap_or(60000).min(600000)
            } else {
                0
            };
            ensure_cache_budget(
                &st,
                if warm { token_count } else { 0 },
                self.settings.cache_limit,
            )?;
            st.contexts.insert(
                cid.clone(),
                Context {
                    parent: parent.clone(),
                    owner: principal.id.clone(),
                    shared: shared(p),
                    messages,
                    tools: vec![],
                    snapshot: None,
                    token_count,
                    reserved_kv_tokens: if warm { token_count } else { 0 },
                    pinned_until,
                    home_dp_rank: None,
                    enable_thinking: false,
                    last_rid: None,
                    engine_synced: false,
                    synced_ancestor: None,
                    pending_pin_ttl_ms: None,
                },
            );
        }
        let (tx, rx) = oneshot::channel();
        sender
            .send(Command::Warm {
                ctx: cid,
                tokens,
                parent,
                warm,
                done: tx,
            })
            .map_err(|_| RpcError::new(-32603, "worker_stopped"))?;
        rx.await
            .map_err(|_| RpcError::new(-32603, "worker_stopped"))?
    }
    async fn context_method(&self, method: &str, p: &Value, principal: &Principal) -> RpcResult {
        if let Executor::Sglang(client) = self.executor.as_ref() {
            if matches!(method, "ctx.pin" | "ctx.unpin" | "ctx.hint") {
                return self.remote_kv_control(client, method, p, principal).await;
            }
        }
        let cid = p["ctx_id"].as_str().unwrap_or("");
        let (out_res, remote_unpins) = {
            let mut st = self.store.lock().unwrap();
            let c = checked_context(&st, cid, principal)?;
            // cudarc allocation destruction needs the matching context on the current
            // Tokio thread, just as inference needs it on the dedicated worker.
            if let Some(snapshot) = &c.snapshot {
                snapshot.bind_for_drop()?;
            }
            let is_l1 = c.snapshot.is_some() || (self.is_remote() && c.pinned_until > now_ms());
            let mut remote_unpins: Vec<(String, String, Option<usize>)> = Vec::new();
            let res = match method {
                "ctx.inspect" => {
                    let replica_id = if self.is_remote() {
                        c.home_dp_rank
                            .map(|r| format!("sglang-dp{r}"))
                            .unwrap_or_else(|| "sglang".into())
                    } else {
                        "cuda-0".into()
                    };
                    Ok(
                        json!({"ctx_id":cid,"parent_ctx_id":c.parent,"owner_principal_id":c.owner,"model":self.settings.model_id,"token_count":c.token_count,"cached_tokens":c.snapshot.as_ref().map_or(0,|s|s.tokens.len()),"tier":if is_l1{"l1"}else{"cold"},"replica_id":replica_id,"dp_rank":c.home_dp_rank,"pinned_until_ms":c.pinned_until,"children_count":st.contexts.values().filter(|x|x.parent.as_deref()==Some(cid)).count()}),
                    )
                }
                "ctx.pin" => {
                    if c.snapshot.is_none() {
                        return Err(RpcError::new(
                            -32602,
                            "cold context has no physical l1 KV to pin",
                        ));
                    }
                    if p["tier"].as_str().is_some_and(|s| s != "l1") {
                        return Err(RpcError::new(
                            -32602,
                            "only physical l1 retention is implemented",
                        ));
                    }
                    let used = st
                        .contexts
                        .iter()
                        .filter(|(key, x)| {
                            key.as_str() != cid && x.owner == principal.id && x.pinned_until > now_ms()
                        })
                        .map(|(_, x)| x.token_count)
                        .sum::<usize>();
                    if used + c.token_count > principal.max_pinned_tokens {
                        return Err(RpcError::new(-32003, "max_pinned_tokens exceeded"));
                    }
                    let until = now_ms() + p["ttl_ms"].as_u64().unwrap_or(60000).min(600000);
                    st.contexts.get_mut(cid).unwrap().pinned_until = until;
                    Ok(json!({"ok":true,"ctx_id":cid,"tier":"l1","pinned_until_ms":until}))
                }
                "ctx.unpin" => {
                    st.contexts.get_mut(cid).unwrap().pinned_until = 0;
                    Ok(json!({"ok":true,"ctx_id":cid}))
                }
                "ctx.hint" => Ok(
                    json!({"ok":true,"ctx_id":cid,"applied":false,"tier":if c.snapshot.is_some(){"l1"}else{"cold"},"reason":"physical tier migration not implemented; no residency change reported"}),
                ),
                "ctx.drop" => {
                    let mut drops = vec![cid.to_owned()];
                    if p["cascade"].as_bool().unwrap_or(false) {
                        loop {
                            let extra = st
                                .contexts
                                .iter()
                                .filter(|(key, x)| {
                                    !drops.contains(key)
                                        && x.parent.as_ref().is_some_and(|p| drops.contains(p))
                                })
                                .map(|(k, _)| k.clone())
                                .collect::<Vec<_>>();
                            if extra.is_empty() {
                                break;
                            }
                            for k in &extra {
                                checked_context(&st, k, principal)?;
                            }
                            drops.extend(extra);
                        }
                    }
                    let mut freed = 0usize;
                    for k in &drops {
                        if let Some(x) = st.contexts.remove(k) {
                            freed += x.token_count;
                            if self.is_remote() && (x.pinned_until > 0 || x.engine_synced) {
                                remote_unpins.push((k.clone(), x.owner, x.home_dp_rank));
                            }
                        }
                    }
                    Ok(
                        json!({"deleted":true,"dropped_ids":drops,"freed_tokens_est":if self.is_remote(){0}else{freed}}),
                    )
                }
                _ => unreachable!(),
            };
            (res, remote_unpins)
        };
        if !remote_unpins.is_empty() {
            if let Executor::Sglang(client) = self.executor.as_ref() {
                if client.supports_kv_pin {
                    for (dcid, owner, dp_rank) in remote_unpins {
                        let _ = client.unpin_kv(&dcid, &owner, &self.epoch, dp_rank, true).await;
                    }
                }
            }
        }
        out_res
    }
    pub async fn prometheus_metrics(&self) -> String {
        let (active, contexts, pinned_ctx, pinned_tok, reused, cancels) = {
            let st = self.store.lock().unwrap();
            let now = now_ms();
            let active = st.tasks.values().filter(|t| !terminal(&t.state)).count();
            let contexts = st.contexts.len();
            let mut pinned_ctx = 0usize;
            let mut pinned_tok = 0usize;
            for c in st.contexts.values() {
                if c.pinned_until > now {
                    pinned_ctx += 1;
                    pinned_tok += c.token_count;
                }
            }
            (active, contexts, pinned_ctx, pinned_tok, st.reused_tokens, st.cancellations)
        };
        let mut out = format!(
            "# HELP oasp_gateway_active_tasks Active inflight OASP tasks\n# TYPE oasp_gateway_active_tasks gauge\noasp_gateway_active_tasks {active}\n# HELP oasp_gateway_stored_contexts Stored OASP contexts\n# TYPE oasp_gateway_stored_contexts gauge\noasp_gateway_stored_contexts {contexts}\n# HELP oasp_gateway_pinned_contexts Currently pinned OASP contexts\n# TYPE oasp_gateway_pinned_contexts gauge\noasp_gateway_pinned_contexts {pinned_ctx}\n# HELP oasp_gateway_pinned_tokens Currently pinned OASP context tokens\n# TYPE oasp_gateway_pinned_tokens gauge\noasp_gateway_pinned_tokens {pinned_tok}\n# HELP oasp_gateway_reused_tokens_total Total cached prompt tokens reused\n# TYPE oasp_gateway_reused_tokens_total counter\noasp_gateway_reused_tokens_total {reused}\n# HELP oasp_gateway_cancellations_total Total task cancellations\n# TYPE oasp_gateway_cancellations_total counter\noasp_gateway_cancellations_total {cancels}\n"
        );
        if let Executor::Sglang(client) = self.executor.as_ref() {
            if client.supports_kv_pin {
                if let Ok(backend) = client.oasp_metrics_text().await {
                    if !backend.is_empty() {
                        out.push_str(&backend);
                        if !out.ends_with('\n') {
                            out.push('\n');
                        }
                    }
                }
            }
        }
        out
    }

    pub async fn kv_pin_stats(&self) -> Option<Value> {
        if let Executor::Sglang(client) = self.executor.as_ref() {
            if client.supports_kv_pin {
                return client.kv_pin_stats().await.ok();
            }
        }
        None
    }

    fn supports_remote_pin(&self) -> bool {
        matches!(self.executor.as_ref(), Executor::Sglang(c) if c.supports_kv_pin)
    }

    fn submit(&self, p: &Value, principal: &Principal) -> RpcResult {
        if p.pointer("/schedule/preemption_mode")
            .and_then(Value::as_str)
            .is_some_and(|v| v != "pause_in_slot")
            || p.pointer("/generation/output_constraint")
                .is_some_and(|v| !v.is_null())
            || p.pointer("/generation/stop")
                .and_then(Value::as_array)
                .is_some_and(|v| !v.is_empty())
            || (!self.supports_remote_pin()
                && (p.pointer("/cache/pin_ttl_ms")
                    .and_then(Value::as_u64)
                    .is_some_and(|v| v > 0)
                    || p.pointer("/cache/pin_on_tool_calls_ttl_ms")
                        .and_then(Value::as_u64)
                        .is_some_and(|v| v > 0)))
            || p.pointer("/cache/on_complete")
                .and_then(Value::as_str)
                .is_some_and(|v| !["keep", "drop"].contains(&v))
        {
            return Err(RpcError::new(
                -32602,
                "requested execution/cache constraint is not supported in v0.1",
            ));
        }
        if p["modality"].as_str().is_some_and(|s| s != "llm") {
            return Err(RpcError::new(-32030, "modality_unsupported"));
        }
        if p["model"]
            .as_str()
            .is_some_and(|s| s != self.settings.model_id)
        {
            return Err(RpcError::new(-32602, "model_not_loaded"));
        }
        if p.pointer("/generation/temperature")
            .and_then(Value::as_f64)
            .is_some_and(|v| v != 0.0)
            || !self.is_remote()
                && p.pointer("/generation/tools")
                    .and_then(Value::as_array)
                    .is_some_and(|v| !v.is_empty())
        {
            return Err(RpcError::new(
                -32602,
                "v0.1 supports greedy plain text generation only",
            ));
        }
        let group = p["group_id"].as_str().map(str::to_owned);
        let mut parent = p["ctx_id"].as_str().map(str::to_owned);
        let mut messages = vec![];
        let mut inherited = Vec::new();
        {
            let st = self.store.lock().unwrap();
            if let Some(ref gid) = group {
                let g = st
                    .groups
                    .get(gid)
                    .ok_or_else(|| RpcError::new(-32012, "group_not_found"))?;
                if !can(principal, &g.owner, &g.shared) {
                    return Err(RpcError::new(-32003, "permission_denied"));
                }
                if g.sealed || ["satisfied", "failed", "cancelled"].contains(&g.state.as_str()) {
                    return Err(RpcError::new(-32014, "group_closed"));
                }
                if parent.is_none() {
                    parent = g.shared_ctx.clone();
                }
            }
            if let Some(ref cid) = parent {
                let ctx = checked_context(&st, cid, principal)?;
                messages = ctx.messages;
                inherited = ctx.tools;
            }
        }
        if let Some(s) = p["instructions"].as_str() {
            if parent.is_none() {
                messages.push(json!({"role":"system","content":s}));
            }
        }
        messages.extend(normalize_items(
            p.get("delta")
                .or_else(|| p.get("input"))
                .unwrap_or(&Value::Null),
        )?);
        let mut params = p.clone();
        if self.is_remote() {
            let tools = match p.pointer("/generation/tools").filter(|t| !t.is_null()) {
                Some(t) => crate::tools::declarations(t)
                    .map_err(|e| RpcError::new(-32602, e.to_string()))?,
                None => inherited,
            };
            if !tools.is_empty() {
                params["generation"]["tools"] = json!(tools);
            } else if !p["generation"]["tool_choice"].is_null() {
                return Err(RpcError::new(-32602, "tool_choice needs tools"));
            }
        }
        let prompt = match self.executor.as_ref() {
            Executor::Candle {
                tokenizer,
                template,
                ..
            } => render_messages(tokenizer, template, &messages, true)?,
            Executor::Sglang(_) => {
                remote::validate_task(p, &messages, self.supports_remote_pin())?;
                // The SGLang chat renderer owns tokenization and context admission.
                Vec::new()
            }
        };
        let max = p
            .pointer("/generation/max_output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(32) as usize;
        if max == 0 || (!self.is_remote() && max > 256) {
            return Err(RpcError::new(-32602, "max_output_tokens must be 1..256"));
        }
        if max > self.settings.context_limit.saturating_sub(prompt.len()) {
            return Err(context_error(
                prompt.len().saturating_add(max),
                self.settings.context_limit,
            ));
        }
        let class = p
            .pointer("/schedule/class")
            .and_then(Value::as_str)
            .unwrap_or("agent");
        let requested = p
            .pointer("/schedule/priority")
            .and_then(Value::as_u64)
            .map(|x| x.min(255) as u8)
            .unwrap_or_else(|| default_priority(class));
        let priority = requested.min(principal.max_priority);
        let tid = id("tsk");
        let mut st = self.store.lock().unwrap();
        if st.tasks.values().filter(|t| !terminal(&t.state)).count() >= self.settings.max_inflight {
            return Err(RpcError::new(-32021, "overloaded_shed"));
        }
        // Recheck the group while holding the creation lock; no late member races.
        if let Some(ref gid) = group {
            let g = st
                .groups
                .get(gid)
                .ok_or_else(|| RpcError::new(-32012, "group_not_found"))?;
            if g.sealed || ["satisfied", "failed", "cancelled"].contains(&g.state.as_str()) {
                return Err(RpcError::new(-32014, "group_closed"));
            }
        }
        let read = p
            .pointer("/cache/read")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let cached = if read {
            parent
                .as_ref()
                .and_then(|cid| st.contexts.get(cid))
                .and_then(|c| c.snapshot.as_ref())
                .filter(|s| prompt.starts_with(&s.tokens))
                .map_or(0, |s| s.tokens.len())
        } else {
            0
        };
        let ahead = st
            .tasks
            .values()
            .filter(|t| !terminal(&t.state) && t.priority.load(Ordering::Relaxed) >= priority)
            .map(|t| t.remaining)
            .sum::<usize>();
        let estimated = ((prompt.len() - cached + ahead + self.settings.chunk) as f64
            * st.prefill_ms_per_token.max(0.01))
        .ceil() as u64;
        let policy = p
            .pointer("/schedule/deadline_policy")
            .and_then(Value::as_str)
            .unwrap_or("best_effort");
        let deadline = p
            .pointer("/schedule/ttft_deadline_ms")
            .or_else(|| p.pointer("/schedule/deadline_ms"))
            .and_then(Value::as_u64);
        if policy != "best_effort" && deadline.is_some_and(|d| estimated > d) {
            return Err(RpcError {
                code: -32020,
                message: "deadline_unachievable".into(),
                data: json!({"phase":"admission","estimated_ms":estimated,"deadline_ms":deadline}),
            });
        }
        let now = Instant::now();
        st.tasks.insert(
            tid.clone(),
            Task {
                owner: principal.id.clone(),
                shared: shared(p),
                state: "queued".into(),
                group: group.clone(),
                priority: Arc::new(AtomicU8::new(priority)),
                max_priority: principal.max_priority,
                cancel: watch::channel(false).0,
                events: VecDeque::new(),
                seq: 0,
                received: now,
                last_served: now,
                params,
                prompt: prompt.clone(),
                messages,
                parent,
                cached,
                remaining: prompt.len() - cached,
                finished_at: None,
                subscribers: vec![],
            },
        );
        if let Some(gid) = group {
            let g = st.groups.get_mut(&gid).unwrap();
            g.members.push(tid.clone());
            if g.expected.is_some_and(|n| g.members.len() >= n) {
                g.sealed = true;
                g.state = "sealed".into();
            }
        }
        drop(st);
        match self.executor.as_ref() {
            Executor::Candle { sender, .. } => sender
                .send(Command::Submit(tid.clone()))
                .map_err(|_| RpcError::new(-32603, "worker_stopped"))?,
            Executor::Sglang(client) => {
                self.spawn_remote(client.clone(), tid.clone(), max);
                return Ok(
                    json!({"task_id":tid,"replica_id":"sglang","state":"queued","deduplicated":false,
                    "effective_schedule":{"class":priority_class(priority),"priority":priority,"preemptible":false,"clamped":requested>priority},
                    "priority_forwarded":client.supports_kv_pin}),
                );
            }
        }
        Ok(
            json!({"task_id":tid,"replica_id":"cuda-0","state":"queued","deduplicated":false,"effective_schedule":{"class":if requested>priority{priority_class(priority)}else{class},"priority":priority,"preemptible":p.pointer("/schedule/preemptible").and_then(Value::as_bool).unwrap_or(priority<110),"clamped":requested>priority},"estimated_ttft_ms":estimated}),
        )
    }
}

fn context_error(tokens: usize, limit: usize) -> RpcError {
    RpcError {
        code: -32022,
        message: "context_window_exceeded".into(),
        data: json!({"token_count":tokens,"context_window":limit}),
    }
}
fn checked_context(st: &Store, cid: &str, p: &Principal) -> std::result::Result<Context, RpcError> {
    let c = st
        .contexts
        .get(cid)
        .ok_or_else(|| RpcError::new(-32010, "ctx_not_found"))?;
    if !can(p, &c.owner, &c.shared) {
        return Err(RpcError::new(-32003, "permission_denied"));
    }
    Ok(c.clone())
}
fn ensure_cache_budget(st: &Store, add: usize, limit: usize) -> std::result::Result<(), RpcError> {
    if st.contexts.len() >= 512
        || st
            .contexts
            .values()
            .map(|c| c.reserved_kv_tokens)
            .sum::<usize>()
            + add
            > limit
    {
        Err(RpcError::new(
            -32021,
            "context cache budget exhausted; drop contexts",
        ))
    } else {
        Ok(())
    }
}
pub fn ok(i: Value, result: Value) -> String {
    json!({"jsonrpc":"2.0","id":i,"result":result}).to_string()
}
pub fn error(i: Value, e: RpcError) -> String {
    json!({"jsonrpc":"2.0","id":i,"error":{"code":e.code,"message":e.message,"data":e.data}})
        .to_string()
}
fn subscribe(t: &mut Task, after: u64, out: &Out) {
    t.subscribers.retain(|s| !s.out.same_channel(out));
    for e in &t.events {
        if e["seq"].as_u64().unwrap_or(0) > after {
            let _ = out.send(json!({"jsonrpc":"2.0","method":"task/event","params":e}).to_string());
        }
    }
    if !terminal(&t.state) {
        t.subscribers.push(Subscriber {
            out: out.clone(),
            watermark: t.seq,
        });
    }
}
fn emit(st: &mut Store, tid: &str, mut value: Value, capacity: usize) {
    if let Some(t) = st.tasks.get_mut(tid) {
        if terminal(&t.state) {
            return;
        }
        let kind = value["type"].as_str().unwrap_or("");
        t.state = match kind {
            "task.completed" => "completed",
            "task.failed" => "failed",
            "task.cancelled" => "cancelled",
            "task.deadline_missed" => "deadline_missed",
            "task.prefilling" => "prefilling",
            "task.delta" => "generating",
            "task.preempted" => "preempted",
            "task.resumed" => "prefilling",
            _ => t.state.as_str(),
        }
        .to_string();
        if terminal(&t.state) {
            t.finished_at = Some(now_ms());
        }
        t.seq += 1;
        value["task_id"] = json!(tid);
        value["seq"] = json!(t.seq);
        value["ts_ms"] = json!(now_ms());
        if let Some(g) = &t.group {
            value["group_id"] = json!(g);
        }
        while t.events.len() >= capacity {
            t.events.pop_front();
        }
        t.events.push_back(value.clone());
        let wire = json!({"jsonrpc":"2.0","method":"task/event","params":value}).to_string();
        let seq = t.seq;
        t.subscribers
            .retain(|s| seq <= s.watermark || s.out.send(wire.clone()).is_ok());
        if terminal(&t.state) {
            t.subscribers.clear();
        }
    }
}
fn evaluate_group(st: &mut Store, gid: &str) {
    let Some(g) = st.groups.get(gid) else { return };
    if ["satisfied", "failed", "cancelled"].contains(&g.state.as_str()) {
        return;
    }
    let members = g.members.clone();
    let sealed = g.sealed;
    let required = g.required.unwrap_or(g.expected.unwrap_or(members.len()));
    let winners = members
        .iter()
        .filter(|id| st.tasks.get(*id).is_some_and(|t| t.state == "completed"))
        .cloned()
        .collect::<Vec<_>>();
    let active = members
        .iter()
        .filter(|id| st.tasks.get(*id).is_some_and(|t| !terminal(&t.state)))
        .cloned()
        .collect::<Vec<_>>();
    let is_all = g.policy == "all";
    let satisfied = (!is_all || sealed) && winners.len() >= required;
    let impossible = (sealed || g.expected.is_some())
        && winners.len()
            + active.len()
            + g.expected
                .unwrap_or(members.len())
                .saturating_sub(members.len())
            < required;
    let cancel_on_fail = g.cancel_on_fail;
    let boost = g.straggler && sealed && winners.len() * 4 >= members.len() * 3;
    if satisfied || impossible {
        let g = st.groups.get_mut(gid).unwrap();
        g.sealed = true;
        g.state = if satisfied { "satisfied" } else { "failed" }.into();
        g.winners = winners;
        if satisfied || cancel_on_fail {
            for tid in active {
                st.tasks[&tid].cancel.send_replace(true);
            }
        }
    } else if boost {
        for tid in active {
            let t = &st.tasks[&tid];
            let old = t.priority.load(Ordering::Relaxed);
            t.priority.store(
                old.saturating_add(25).min(t.max_priority),
                Ordering::Relaxed,
            );
        }
    }
}
fn group_status(st: &Store, gid: &str) -> Value {
    let g = &st.groups[gid];
    let count = |s: &str| {
        g.members
            .iter()
            .filter(|id| st.tasks.get(*id).is_some_and(|t| t.state == s))
            .count()
    };
    json!({"group_id":gid,"policy":g.policy,"state":g.state,"expected_members":g.expected,"sealed":g.sealed,"total":g.members.len(),"total_members":g.members.len(),"active":g.members.iter().filter(|id|st.tasks.get(*id).is_some_and(|t|!terminal(&t.state))).count(),"completed":count("completed"),"failed":count("failed"),"cancelled":count("cancelled"),"winner_task_ids":g.winners,"reason":if g.state=="failed"{Some("quorum_unreachable")}else{None}})
}

struct Execution {
    id: String,
    snapshot: Snapshot,
    prompt: Vec<u32>,
    messages: Vec<Value>,
    generated: Vec<u32>,
    text: String,
    max: usize,
    cached: usize,
    prefix_boundary: usize,
    first_ms: Option<u64>,
    preempted: bool,
}
fn worker(
    backend: Backend,
    cfg: Arc<Settings>,
    store: Arc<Mutex<Store>>,
    receiver: mpsc::Receiver<Command>,
) {
    let mut pending = VecDeque::<String>::new();
    let mut active = Vec::<Execution>::new();
    let mut stopping = false;
    loop {
        let first = if active.is_empty() && pending.is_empty() {
            receiver.recv_timeout(Duration::from_millis(100)).ok()
        } else {
            None
        };
        let mut commands = Vec::new();
        if let Some(c) = first {
            commands.push(c);
        }
        commands.extend(receiver.try_iter().take(64));
        for command in commands {
            match command {
                Command::Stop => {
                    stopping = true;
                }
                Command::Submit(tid) => {
                    let mut st = store.lock().unwrap();
                    emit(
                        &mut st,
                        &tid,
                        json!({"type":"task.queued"}),
                        cfg.replay_capacity,
                    );
                    pending.push_back(tid);
                }
                Command::Warm {
                    ctx,
                    tokens,
                    parent,
                    warm,
                    done,
                } => {
                    let result = (|| -> Result<Value> {
                        let mut state = parent
                            .as_ref()
                            .and_then(|p| {
                                store
                                    .lock()
                                    .unwrap()
                                    .contexts
                                    .get(p)
                                    .and_then(|c| c.snapshot.clone())
                            })
                            .filter(|s| tokens.starts_with(&s.tokens))
                            .unwrap_or_else(|| backend.fresh());
                        let cached = state.tokens.len();
                        let stable = tokens.len().saturating_sub(1);
                        if state.tokens.len() > stable {
                            state = backend.fresh();
                        }
                        if warm {
                            for block in tokens[state.tokens.len()..stable].chunks(cfg.chunk) {
                                backend.forward(&mut state, block)?;
                                let mut st = store.lock().unwrap();
                                st.prefill_tokens += block.len() as u64;
                                st.forward_calls += 1;
                            }
                        }
                        let mut st = store.lock().unwrap();
                        if let Some(c) = st.contexts.get_mut(&ctx) {
                            c.snapshot = if warm { Some(state) } else { None };
                        }
                        Ok(
                            json!({"ctx_id":ctx,"parent_ctx_id":parent,"model":backend.model_id,"token_count":tokens.len(),"cached_tokens":if warm{stable}else{0},"reused_tokens":cached,"tier":if warm{"l1"}else{"cold"},"replica_id":"cuda-0","deduplicated":false}),
                        )
                    })();
                    if result.is_err() {
                        store.lock().unwrap().contexts.remove(&ctx);
                    }
                    let _ = done.send(result.map_err(|e| RpcError::new(-32603, e.to_string())));
                }
            }
        }
        if stopping {
            break;
        }
        // Bounded terminal/idempotency retention; GPU context records remain explicit until drop.
        {
            let mut st = store.lock().unwrap();
            let now = now_ms();
            st.tasks.retain(|_, t| {
                t.finished_at.is_none_or(|end| {
                    now.saturating_sub(end) < cfg.replay_ttl_ms.max(cfg.idem_ttl_ms)
                })
            });
            st.idem.retain(|_, v| v.expires > now);
        }
        // Observe cancellation for every resident/queued task at each native device boundary.
        let cancelled = {
            let st = store.lock().unwrap();
            active
                .iter()
                .map(|e| e.id.clone())
                .chain(pending.iter().cloned())
                .filter(|tid| st.tasks.get(tid).is_some_and(|t| *t.cancel.borrow()))
                .collect::<Vec<_>>()
        };
        for tid in &cancelled {
            finish(&store, &cfg, tid, "task.cancelled", None, None, 0, 0, None);
        }
        active.retain(|e| !cancelled.contains(&e.id));
        pending.retain(|tid| !cancelled.contains(tid));
        while active.len() < cfg.slots && !pending.is_empty() {
            let next = {
                let st = store.lock().unwrap();
                pending
                    .iter()
                    .enumerate()
                    .max_by_key(|(i, id)| {
                        (
                            st.tasks
                                .get(*id)
                                .map_or(0, |t| t.priority.load(Ordering::Relaxed)),
                            std::cmp::Reverse(*i),
                        )
                    })
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            };
            let tid = pending.remove(next).unwrap();
            let data = {
                let st = store.lock().unwrap();
                st.tasks.get(&tid).map(|t| {
                    (
                        *t.cancel.borrow(),
                        t.prompt.clone(),
                        t.messages.clone(),
                        t.parent.clone(),
                        t.params.clone(),
                        t.cached,
                    )
                })
            };
            let Some((cancel, prompt, messages, parent, params, cached)) = data else {
                continue;
            };
            if cancel {
                finish(&store, &cfg, &tid, "task.cancelled", None, None, 0, 0, None);
                continue;
            }
            let parent_snapshot = parent
                .as_ref()
                .and_then(|p| {
                    store
                        .lock()
                        .unwrap()
                        .contexts
                        .get(p)
                        .and_then(|c| c.snapshot.clone())
                })
                .filter(|s| prompt.starts_with(&s.tokens));
            // Keep the same prefix/suffix chunk boundary in the cache-off control.
            // This isolates reuse from BF16 changes caused by different GEMM shapes.
            let prefix_boundary = parent_snapshot.as_ref().map_or(0, |s| s.tokens.len());
            let snapshot = if cached > 0 {
                parent_snapshot.unwrap_or_else(|| backend.fresh())
            } else {
                backend.fresh()
            };
            let cached = snapshot.tokens.len();
            store.lock().unwrap().reused_tokens += cached as u64;
            active.push(Execution {
                id: tid,
                snapshot,
                prompt,
                messages,
                generated: vec![],
                text: String::new(),
                max: params
                    .pointer("/generation/max_output_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(32) as usize,
                cached,
                prefix_boundary,
                first_ms: None,
                preempted: false,
            });
        }
        if active.is_empty() {
            continue;
        }
        let chosen = {
            let st = store.lock().unwrap();
            active
                .iter()
                .enumerate()
                .max_by_key(|(i, e)| {
                    (
                        st.tasks.get(&e.id).map_or(0u64, |t| {
                            let wait = t.last_served.elapsed().as_millis() as u64;
                            if cfg.starvation_ms > 0 && wait >= cfg.starvation_ms {
                                1000 + wait
                            } else {
                                t.priority.load(Ordering::Relaxed) as u64
                            }
                        }),
                        std::cmp::Reverse(*i),
                    )
                })
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let selected_prio = {
            let st = store.lock().unwrap();
            st.tasks
                .get(&active[chosen].id)
                .map_or(0, |t| t.priority.load(Ordering::Relaxed))
        };
        for (i, e) in active.iter_mut().enumerate() {
            if i != chosen && e.snapshot.tokens.len() < e.prompt.len() && !e.preempted {
                let low = {
                    let st = store.lock().unwrap();
                    st.tasks.get(&e.id).is_some_and(|t| {
                        t.priority.load(Ordering::Relaxed).saturating_add(30) <= selected_prio
                            && t.params
                                .pointer("/schedule/preemptible")
                                .and_then(Value::as_bool)
                                .unwrap_or(t.priority.load(Ordering::Relaxed) < 110)
                    })
                };
                if low {
                    e.preempted = true;
                    let mut st = store.lock().unwrap();
                    st.preemptions += 1;
                    emit(
                        &mut st,
                        &e.id,
                        json!({"type":"task.preempted","tokens_done":e.snapshot.tokens.len()}),
                        cfg.replay_capacity,
                    );
                }
            }
        }
        let mut e = active.remove(chosen);
        let (cancel, expired, elapsed) = {
            let mut st = store.lock().unwrap();
            let Some(t) = st.tasks.get_mut(&e.id) else {
                continue;
            };
            let expired = t.params.pointer("/schedule/deadline_policy")
                == Some(&json!("abort_if_missed"))
                && t.params
                    .pointer("/schedule/completion_deadline_ms")
                    .and_then(Value::as_u64)
                    .is_some_and(|d| t.received.elapsed().as_millis() > d as u128);
            t.last_served = Instant::now();
            let cancelled = *t.cancel.borrow();
            (cancelled, expired, t.received.elapsed().as_millis() as u64)
        };
        if cancel || expired {
            finish(
                &store,
                &cfg,
                &e.id,
                if cancel {
                    "task.cancelled"
                } else {
                    "task.deadline_missed"
                },
                None,
                None,
                0,
                e.cached,
                e.first_ms,
            );
            continue;
        }
        if e.preempted {
            e.preempted = false;
            emit(
                &mut store.lock().unwrap(),
                &e.id,
                json!({"type":"task.resumed"}),
                cfg.replay_capacity,
            );
        }
        let step = (|| -> Result<bool> {
            if e.snapshot.tokens.len() < e.prompt.len() {
                let pos = e.snapshot.tokens.len();
                let end = (pos + cfg.chunk).min(e.prompt.len());
                let end = if pos < e.prefix_boundary {
                    end.min(e.prefix_boundary)
                } else {
                    end
                };
                let t = Instant::now();
                backend.forward(&mut e.snapshot, &e.prompt[pos..end])?;
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                let mut st = store.lock().unwrap();
                st.prefill_tokens += (end - pos) as u64;
                st.forward_calls += 1;
                st.prefill_ms_per_token =
                    0.8 * st.prefill_ms_per_token + 0.2 * ms / (end - pos) as f64;
                if let Some(task) = st.tasks.get_mut(&e.id) {
                    task.remaining = e.prompt.len() - end;
                }
                emit(
                    &mut st,
                    &e.id,
                    json!({"type":"task.prefilling","tokens_done":end,"tokens_total":e.prompt.len(),"cached_tokens":e.cached}),
                    cfg.replay_capacity,
                );
                return Ok(false);
            }
            let token = backend.greedy(&e.snapshot)?;
            backend.forward(&mut e.snapshot, &[token])?;
            e.generated.push(token);
            if e.first_ms.is_none() {
                e.first_ms = Some(
                    store
                        .lock()
                        .unwrap()
                        .tasks
                        .get(&e.id)
                        .map_or(elapsed, |t| t.received.elapsed().as_millis() as u64),
                );
            }
            let text = backend.decode(&e.generated)?;
            let delta = text.strip_prefix(&e.text).unwrap_or("").to_string();
            e.text = text;
            let mut st = store.lock().unwrap();
            st.decode_steps += 1;
            st.forward_calls += 1;
            if !delta.is_empty() {
                emit(
                    &mut st,
                    &e.id,
                    json!({"type":"task.delta","kind":"text","delta":delta,"token_id":token}),
                    cfg.replay_capacity,
                );
            }
            Ok(backend.eos.contains(&token) || e.generated.len() >= e.max)
        })();
        match step {
            Ok(false) => active.push(e),
            Ok(true) => {
                let ended = backend.eos.last().is_some()
                    && e.generated.last().is_some_and(|t| backend.eos.contains(t));
                let status = if ended { "completed" } else { "incomplete" };
                finish(
                    &store,
                    &cfg,
                    &e.id,
                    "task.completed",
                    Some((e.snapshot, e.messages, e.text, status.to_string())),
                    None,
                    e.generated.len(),
                    e.cached,
                    e.first_ms,
                );
            }
            Err(err) => finish(
                &store,
                &cfg,
                &e.id,
                "task.failed",
                None,
                Some(err.to_string()),
                e.generated.len(),
                e.cached,
                e.first_ms,
            ),
        }
    }
}
fn finish(
    store: &Arc<Mutex<Store>>,
    cfg: &Settings,
    tid: &str,
    kind: &str,
    output: Option<(Snapshot, Vec<Value>, String, String)>,
    failure: Option<String>,
    output_tokens: usize,
    cached: usize,
    first_ms: Option<u64>,
) {
    let mut st = store.lock().unwrap();
    let Some(t) = st.tasks.get(tid) else { return };
    if terminal(&t.state) {
        return;
    }
    let group = t.group.clone();
    let parent = t.parent.clone();
    let owner = t.owner.clone();
    let shared = t.shared.clone();
    let elapsed = t.received.elapsed().as_millis() as u64;
    let prompt_len = t.prompt.len();
    let write_kv = t
        .params
        .pointer("/cache/write")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let keep = t
        .params
        .pointer("/cache/on_complete")
        .and_then(Value::as_str)
        .unwrap_or("keep")
        == "keep";
    let mut event = json!({"type":kind,"timing":{"ttft_ms":first_ms,"total_ms":elapsed},"usage":{"input_tokens":prompt_len,"output_tokens":output_tokens,"total_tokens":prompt_len+output_tokens,"input_tokens_details":{"cached_tokens":cached,"cache_write_tokens":prompt_len.saturating_sub(cached)}},"kv_tier":"l1"});
    if first_ms.is_none() {
        event["timing"].as_object_mut().unwrap().remove("ttft_ms");
    }
    if let Some((snapshot, mut messages, text, status)) = output {
        messages.push(json!({"role":"assistant","content":text}));
        let retain_kv =
            write_kv && ensure_cache_budget(&st, snapshot.tokens.len(), cfg.cache_limit).is_ok();
        let cid = if keep {
            let cid = id("ctx");
            st.contexts.insert(
                cid.clone(),
                Context {
                    parent,
                    owner,
                    shared,
                    messages,
                    tools: vec![],
                    snapshot: if retain_kv {
                        Some(snapshot.clone())
                    } else {
                        None
                    },
                    token_count: snapshot.tokens.len(),
                    reserved_kv_tokens: if retain_kv { snapshot.tokens.len() } else { 0 },
                    pinned_until: 0,
                    home_dp_rank: None,
                    enable_thinking: false,
                    last_rid: None,
                    engine_synced: false,
                    synced_ancestor: None,
                    pending_pin_ttl_ms: None,
                },
            );
            Some(cid)
        } else {
            None
        };
        event["output_ctx_id"] = json!(cid);
        event["cache_retention"] = json!({"handle_retained":cid.is_some(),"kv_retained":keep && retain_kv,"reason":if !keep{"handle_disabled"}else if !write_kv{"kv_write_disabled"}else if retain_kv{"retained"}else{"cache_budget_exhausted_cold_handle"}});
        event["kv_tier"] = json!(if keep && retain_kv { "l1" } else { "cold" });
        event["status"] = json!(status);
        event["output"] = json!([{"type":"message","role":"assistant","content":[{"type":"output_text","text":text}]}]);
    }
    if let Some(message) = failure {
        event["message"] = json!(message);
        event["code"] = json!(-32603);
    }
    if kind == "task.cancelled" {
        st.cancellations += 1;
    }
    if kind == "task.deadline_missed" {
        event["code"] = json!(-32020);
        event["phase"] = json!("decode");
    }
    emit(&mut st, tid, event, cfg.replay_capacity);
    if let Some(gid) = group {
        evaluate_group(&mut st, &gid);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn priority_defaults_and_ceilings() {
        assert_eq!(default_priority("interactive"), 220);
        assert_eq!(priority_class(180), "control");
        assert_eq!(priority_class(20), "background");
    }
    #[test]
    fn cache_budget_is_real_token_accounting() {
        assert!(ensure_cache_budget(&Store::default(), 9000, 8192).is_err());
    }
    #[test]
    fn cross_principal_access_requires_acl() {
        let p = Principal {
            id: "bob".into(),
            max_priority: 140,
            max_pinned_tokens: 0,
        };
        assert!(!can(&p, "alice", &[]));
        assert!(can(&p, "alice", &["bob".into()]));
    }
}
