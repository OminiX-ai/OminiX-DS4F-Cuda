use super::*;

pub(super) fn validate_task(p: &Value, messages: &[Value]) -> Result<(), RpcError> {
    if messages.is_empty() {
        return Err(RpcError::new(-32602, "empty input"));
    }
    if p.pointer("/cache/read") == Some(&json!(false))
        || p.pointer("/cache/write") == Some(&json!(false))
        || p["schedule"]
            .as_object()
            .is_some_and(|s| s.keys().any(|k| k != "task_id"))
        || !p["tools"].is_null()
        || !p["tool_choice"].is_null()
        || p["generation"].as_object().is_some_and(|g| {
            g.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "max_output_tokens" | "temperature" | "tools" | "tool_choice"
                )
            })
        })
    {
        return Err(RpcError::new(
            -32602,
            "SGLang text mode cannot enforce requested cache, scheduling or generation controls",
        ));
    }
    Ok(())
}

impl Runtime {
    pub async fn connect(mut cfg: Settings, url: &str) -> Result<Self> {
        let client = Sglang::connect(url, &cfg.model_id, cfg.context_limit).await?;
        cfg.context_limit = client.context_limit;
        let rt = Self {
            store: Arc::new(Mutex::new(Store::default())),
            executor: Arc::new(Executor::Sglang(client)),
            settings: Arc::new(cfg),
            epoch: id("ep"),
            kv_bytes_per_token: 0,
        };
        let weak = Arc::downgrade(&rt.store);
        let ttl = rt.settings.idem_ttl_ms.max(rt.settings.replay_ttl_ms);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(ttl.clamp(50, 1000))).await;
                let Some(store) = weak.upgrade() else { break };
                let mut st = store.lock().unwrap();
                let now = now_ms();
                st.tasks.retain(|_, t| {
                    t.finished_at
                        .is_none_or(|end| now.saturating_sub(end) < ttl)
                });
                st.idem.retain(|_, e| e.result.is_none() || e.expires > now);
            }
        });
        Ok(rt)
    }
    pub fn is_remote(&self) -> bool {
        matches!(self.executor.as_ref(), Executor::Sglang(_))
    }
    pub fn backend_name(&self) -> &'static str {
        if self.is_remote() {
            "sglang"
        } else if self.settings.cuda {
            "rust-candle-cuda"
        } else {
            "rust-candle-cpu"
        }
    }

    pub(super) async fn remote_kv_control(
        &self,
        client: &Sglang,
        method: &str,
        p: &Value,
        principal: &Principal,
    ) -> RpcResult {
        let cid = p["ctx_id"].as_str().unwrap_or("");
        let (messages, tools, token_count, already_pinned) = {
            let st = self.store.lock().unwrap();
            let c = checked_context(&st, cid, principal)?;
            if !client.supports_kv_pin {
                if matches!(method, "ctx.pin" | "ctx.unpin") {
                    return Err(RpcError::new(-32601, "physical KV leasing unavailable"));
                }
                return Ok(json!({
                    "ok": true,
                    "ctx_id": cid,
                    "applied": false,
                    "tier": "cold",
                    "reason": "physical tier migration not implemented; no residency change reported"
                }));
            }
            if method == "ctx.pin" {
                if p["tier"].as_str().is_some_and(|s| s != "l1") {
                    return Err(RpcError::new(
                        -32602,
                        "only physical l1 retention is implemented",
                    ));
                }
                let now = now_ms();
                let used = st
                    .contexts
                    .iter()
                    .filter(|(key, x)| {
                        key.as_str() != cid && x.owner == principal.id && x.pinned_until > now
                    })
                    .map(|(_, x)| x.token_count)
                    .sum::<usize>();
                if used + c.token_count > principal.max_pinned_tokens {
                    return Err(RpcError::new(-32003, "max_pinned_tokens exceeded"));
                }
            }
            (
                c.messages,
                c.tools,
                c.token_count,
                c.pinned_until > now_ms(),
            )
        };

        match method {
            "ctx.pin" => {
                let ttl_ms = p["ttl_ms"].as_u64().unwrap_or(60_000).clamp(1, 600_000);
                let resp = client
                    .pin_kv(cid, &principal.id, &self.epoch, &messages, &tools, ttl_ms)
                    .await
                    .map_err(|e| RpcError::new(-32603, format!("SGLang kv pin: {e}")))?;
                if resp["ok"].as_bool() == Some(false) {
                    let msg = resp["error"].as_str().unwrap_or("sglang_kv_pin_rejected");
                    let code = if msg == "pin_quota_exceeded" {
                        -32003
                    } else {
                        -32602
                    };
                    return Err(RpcError::new(code, msg));
                }
                let until = resp["pinned_until_ms"]
                    .as_u64()
                    .unwrap_or_else(|| now_ms() + ttl_ms);
                let pinned_tokens = resp["pinned_tokens"].as_u64().unwrap_or(token_count as u64);
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = until;
                }
                Ok(json!({
                    "ok": true,
                    "ctx_id": cid,
                    "tier": "l1",
                    "pinned_until_ms": until,
                    "pinned_tokens": pinned_tokens
                }))
            }
            "ctx.unpin" => {
                client
                    .unpin_kv(cid, &principal.id, &self.epoch)
                    .await
                    .map_err(|e| RpcError::new(-32603, format!("SGLang kv unpin: {e}")))?;
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = 0;
                }
                Ok(json!({"ok": true, "ctx_id": cid}))
            }
            "ctx.hint" => {
                let wants_pin = matches!(
                    p["hint"].as_str().or_else(|| p["action"].as_str()),
                    Some("tool_wait" | "pin" | "keep_warm")
                ) || p["keep_warm"].as_bool() == Some(true)
                    || p["tier"].as_str() == Some("l1");
                if !wants_pin {
                    return Ok(json!({
                        "ok": true,
                        "ctx_id": cid,
                        "applied": false,
                        "tier": if already_pinned { "l1" } else { "cold" },
                        "reason": "hint does not request l1 retention"
                    }));
                }
                let ttl_ms = p["ttl_ms"].as_u64().unwrap_or(30_000).clamp(1, 120_000);
                let resp = client
                    .pin_kv(cid, &principal.id, &self.epoch, &messages, &tools, ttl_ms)
                    .await
                    .map_err(|e| RpcError::new(-32603, format!("SGLang kv hint pin: {e}")))?;
                if resp["ok"].as_bool() == Some(false) {
                    return Ok(json!({
                        "ok": true,
                        "ctx_id": cid,
                        "applied": false,
                        "tier": if already_pinned { "l1" } else { "cold" },
                        "reason": resp["error"].as_str().unwrap_or("sglang_kv_pin_rejected")
                    }));
                }
                let until = resp["pinned_until_ms"]
                    .as_u64()
                    .unwrap_or_else(|| now_ms() + ttl_ms);
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = until;
                }
                Ok(json!({
                    "ok": true,
                    "ctx_id": cid,
                    "applied": true,
                    "tier": "l1",
                    "pinned_until_ms": until,
                    "reason": "kv_prefix_pinned_via_sglang"
                }))
            }
            _ => unreachable!(),
        }
    }

    pub(super) async fn remote_fork(
        &self,
        client: &Sglang,
        p: &Value,
        principal: &Principal,
        parent: Option<String>,
        messages: Vec<Value>,
    ) -> RpcResult {
        if !matches!(p["warm"].as_str().unwrap_or("none"), "none" | "lazy") || !p["pin"].is_null() {
            return Err(RpcError::new(-32602,"SGLang supports logical forks only (none/lazy). Eager warming and pin are unavailable"));
        }
        if messages.is_empty() {
            return Err(RpcError::new(-32602, "empty context"));
        }
        let tools = if p["tools"].is_null() {
            match parent.as_ref() {
                Some(cid) => checked_context(&self.store.lock().unwrap(), cid, principal)?.tools,
                None => vec![],
            }
        } else {
            crate::tools::declarations(&p["tools"])
                .map_err(|e| RpcError::new(-32602, e.to_string()))?
        };
        let count = client
            .count(&messages, &tools)
            .await
            .map_err(|e| RpcError::new(-32603, format!("SGLang tokenize: {e}")))?;
        if count > self.settings.context_limit {
            return Err(context_error(count, self.settings.context_limit));
        }
        let cid = id("ctx");
        let mut st = self.store.lock().unwrap();
        if let Some(ref parent) = parent {
            checked_context(&st, parent, principal)?;
        }
        st.contexts.insert(
            cid.clone(),
            Context {
                tools,
                parent: parent.clone(),
                owner: principal.id.clone(),
                shared: shared(p),
                messages,
                snapshot: None,
                token_count: count,
                reserved_kv_tokens: 0,
                pinned_until: 0,
            },
        );
        Ok(
            json!({"ctx_id":cid,"parent_ctx_id":parent,"model":self.settings.model_id,
            "token_count":count,"cached_tokens":0,"reused_tokens":0,"tier":"cold","replica_id":"sglang","deduplicated":false}),
        )
    }

    pub(super) fn spawn_remote(&self, client: Sglang, tid: String, max: usize) {
        let rt = self.clone();
        tokio::spawn(async move {
            let capacity = rt.settings.replay_capacity;
            let (mut cancelled, messages, owner, generation) = {
                let mut st = rt.store.lock().unwrap();
                emit(&mut st, &tid, json!({"type":"task.queued"}), capacity);
                let t = &st.tasks[&tid];
                (
                    t.cancel.subscribe(),
                    t.messages.clone(),
                    t.owner.clone(),
                    t.params["generation"].clone(),
                )
            };
            let mut first = None;
            let result = if *cancelled.borrow_and_update() {
                Ok(None)
            } else {
                let generate = client.generate(
                    &tid,
                    &owner,
                    &rt.epoch,
                    &messages,
                    max,
                    &generation,
                    |piece| {
                        let mut st = rt.store.lock().unwrap();
                        let task = &st.tasks[&tid];
                        if *task.cancel.borrow() {
                            return;
                        }
                        first.get_or_insert_with(|| task.received.elapsed().as_millis() as u64);
                        emit(
                            &mut st,
                            &tid,
                            json!({"type":"task.delta","kind":"text","delta":piece}),
                            capacity,
                        );
                    },
                );
                tokio::select! {
                    biased;
                    _=cancelled.changed()=>client.abort(&tid).await.map(|_|None),
                    response=generate=>response.map(Some),
                }
            };
            rt.complete_remote(&tid, result, first);
        });
    }

    fn complete_remote(
        &self,
        tid: &str,
        result: Result<Option<crate::sglang::Completion>>,
        first: Option<u64>,
    ) {
        let mut st = self.store.lock().unwrap();
        let Some(t) = st.tasks.get(tid) else { return };
        if terminal(&t.state) {
            return;
        }
        let group = t.group.clone();
        let total = t.received.elapsed().as_millis() as u64;
        let mut event = match result {
            Err(e) => json!({"type":"task.failed","code":-32603,"message":format!("SGLang: {e}")}),
            Ok(None) => json!({"type":"task.cancelled"}),
            Ok(Some(_)) if *t.cancel.borrow() => json!({"type":"task.cancelled"}),
            Ok(Some(completion)) => {
                let tokens = completion.usage["prompt_tokens"].as_u64().unwrap();
                let out = completion.usage["completion_tokens"].as_u64().unwrap();
                let details = &completion.usage["prompt_tokens_details"];
                let cached = details["cached_tokens"].as_u64();
                let mut usage = json!({"input_tokens":tokens,"output_tokens":out,"total_tokens":tokens.saturating_add(out)});
                if let Some(n) = cached {
                    usage["input_tokens_details"] = json!({"cached_tokens":n});
                }
                let mut assistant = json!({"role":"assistant","content":completion.text});
                let mut output = Vec::new();
                if !completion.text.is_empty() || completion.calls.is_empty() {
                    output.push(json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":completion.text}]}));
                }
                if !completion.calls.is_empty() {
                    assistant["tool_calls"] = json!(completion.calls);
                    for call in &completion.calls {
                        output.push(json!({"type":"function_call","call_id":call["id"],"name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
                    }
                }
                let ctx = if t
                    .params
                    .pointer("/cache/on_complete")
                    .and_then(Value::as_str)
                    != Some("drop")
                {
                    let cid = id("ctx");
                    let mut messages = t.messages.clone();
                    messages.push(assistant);
                    let c = Context {
                        tools: t.params["generation"]["tools"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default(),
                        parent: t.parent.clone(),
                        owner: t.owner.clone(),
                        shared: t.shared.clone(),
                        messages,
                        snapshot: None,
                        token_count: tokens.saturating_add(out) as usize,
                        reserved_kv_tokens: 0,
                        pinned_until: 0,
                    };
                    st.contexts.insert(cid.clone(), c);
                    Some(cid)
                } else {
                    None
                };
                for item in output.iter().filter(|item| item["type"] == "function_call") {
                    emit(
                        &mut st,
                        tid,
                        json!({"type":"task.delta","kind":"tool_call","call_id":item["call_id"],"name":item["name"],"arguments":item["arguments"],"item":item}),
                        self.settings.replay_capacity,
                    );
                }
                st.reused_tokens = st.reused_tokens.saturating_add(cached.unwrap_or(0));
                json!({"type":"task.completed","usage":usage,"output_ctx_id":ctx,
                    "cache_retention":{"handle_retained":ctx.is_some(),"reason":"backend_managed"},
                    "status":if completion.reason=="length"{"incomplete"}else{"completed"},
                    "output":output})
            }
        };
        if event["type"] == "task.cancelled" {
            st.cancellations += 1;
        }
        event["timing"] = json!({"total_ms":total});
        if let Some(ms) = first {
            event["timing"]["ttft_ms"] = json!(ms)
        }
        emit(&mut st, tid, event, self.settings.replay_capacity);
        if let Some(gid) = group {
            evaluate_group(&mut st, &gid);
        }
    }
}
