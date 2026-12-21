use super::*;

pub(super) fn validate_task(
    p: &Value,
    messages: &[Value],
    supports_priority: bool,
) -> Result<(), RpcError> {
    if messages.is_empty() {
        return Err(RpcError::new(-32602, "empty input"));
    }
    if p.pointer("/cache/read") == Some(&json!(false))
        || p.pointer("/cache/write") == Some(&json!(false))
        || p["schedule"].as_object().is_some_and(|s| {
            s.keys().any(|k| {
                if supports_priority {
                    !matches!(k.as_str(), "task_id" | "priority" | "class")
                } else {
                    k != "task_id"
                }
            })
        })
        || !p["tools"].is_null()
        || !p["tool_choice"].is_null()
        || p["generation"].as_object().is_some_and(|g| {
            g.keys().any(|k| {
                !matches!(
                    k.as_str(),
                    "max_output_tokens" | "temperature" | "tools" | "tool_choice" | "reasoning_effort"
                )
            })
        })
        || p.pointer("/generation/reasoning_effort")
            .and_then(Value::as_str)
            .is_some_and(|e| !matches!(e, "none" | "low" | "medium" | "high"))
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
                let enable_thinking = matches!(
                    p["reasoning_effort"].as_str(),
                    Some("low" | "medium" | "high")
                );
                let resp = client
                    .pin_kv(cid, &principal.id, &self.epoch, &messages, &tools, ttl_ms, enable_thinking)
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
                    p["hint"]
                        .as_str()
                        .or_else(|| p["action"].as_str())
                        .or_else(|| p["state"].as_str()),
                    Some("tool_wait" | "pin" | "keep_warm")
                ) || p["keep_warm"].as_bool() == Some(true)
                    || p["tier"].as_str() == Some("l1")
                    || p["target_tier"].as_str() == Some("l1");
                if !wants_pin {
                    return Ok(json!({
                        "ok": true,
                        "ctx_id": cid,
                        "applied": false,
                        "tier": if already_pinned { "l1" } else { "cold" },
                        "reason": "hint does not request l1 retention"
                    }));
                }
                let ttl_ms = p["ttl_ms"]
                    .as_u64()
                    .or_else(|| p["eta_ms"].as_u64())
                    .unwrap_or(30_000)
                    .clamp(1, 600_000);
                let enable_thinking = matches!(
                    p["reasoning_effort"].as_str(),
                    Some("low" | "medium" | "high")
                );
                let resp = client
                    .pin_kv(cid, &principal.id, &self.epoch, &messages, &tools, ttl_ms, enable_thinking)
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
        let warm_mode = p["warm"].as_str().unwrap_or("none");
        let wants_eager = warm_mode == "eager";
        let wants_pin = !p["pin"].is_null();
        if !matches!(warm_mode, "none" | "lazy" | "eager") {
            return Err(RpcError::new(-32602, "invalid warm mode"));
        }
        if (wants_eager || wants_pin) && !client.supports_kv_pin {
            return Err(RpcError::new(-32602,"SGLang supports logical forks only (none/lazy). Eager warming and pin are unavailable"));
        }
        if wants_pin && (!wants_eager || p["pin"]["tier"].as_str().is_some_and(|v| v != "l1")) {
            return Err(RpcError::new(-32602, "fork pin requires eager physical l1"));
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
        {
            let st = self.store.lock().unwrap();
            if let Some(ref parent) = parent {
                checked_context(&st, parent, principal)?;
            }
            if wants_pin {
                let now = now_ms();
                let used = st
                    .contexts
                    .values()
                    .filter(|x| x.owner == principal.id && x.pinned_until > now)
                    .map(|x| x.token_count)
                    .sum::<usize>();
                if used + count > principal.max_pinned_tokens {
                    return Err(RpcError::new(-32003, "max_pinned_tokens exceeded"));
                }
            }
        }
        let mut cached_tokens: u64 = 0;
        let mut pinned_until: u64 = 0;
        let mut warm_fast_path = false;
        let mut tier = "cold";
        if wants_eager {
            let rid = format!("warm_{cid}");
            let pin_ttl = if wants_pin {
                Some(p["pin"]["ttl_ms"].as_u64().unwrap_or(60_000).clamp(1, 600_000))
            } else {
                None
            };
            let warm_thinking = matches!(
                p["reasoning_effort"].as_str(),
                Some("low" | "medium" | "high")
            );
            let warm_resp = client
                .warm_kv(&cid, &rid, &principal.id, &self.epoch, &messages, &tools, warm_thinking, pin_ttl)
                .await
                .map_err(|e| RpcError::new(-32603, format!("SGLang eager warm: {e}")))?;
            warm_fast_path = warm_resp["warm_fast_path"].as_bool().unwrap_or(false);
            cached_tokens = warm_resp["cached_tokens"]
                .as_u64()
                .or_else(|| warm_resp["prompt_tokens"].as_u64())
                .unwrap_or(count as u64);
            tier = "l1";
            if let Some(ttl_ms) = pin_ttl {
                if warm_resp["pinned"].as_bool() == Some(true) {
                    pinned_until = warm_resp["pinned_until_ms"]
                        .as_u64()
                        .unwrap_or_else(|| now_ms() + ttl_ms);
                }
            }
        }
        let mut st = self.store.lock().unwrap();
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
                reserved_kv_tokens: if wants_eager { count } else { 0 },
                pinned_until,
            },
        );
        Ok(
            json!({"ctx_id":cid,"parent_ctx_id":parent,"model":self.settings.model_id,
            "token_count":count,"cached_tokens":cached_tokens,"reused_tokens":0,"tier":tier,"pinned_until_ms":pinned_until,"warm_fast_path":warm_fast_path,"replica_id":"sglang","deduplicated":false}),
        )
    }

    pub(super) fn spawn_remote(&self, client: Sglang, tid: String, max: usize) {
        let rt = self.clone();
        tokio::spawn(async move {
            let capacity = rt.settings.replay_capacity;
            let (mut cancelled, messages, owner, generation, prio) = {
                let mut st = rt.store.lock().unwrap();
                emit(&mut st, &tid, json!({"type":"task.queued"}), capacity);
                let t = &st.tasks[&tid];
                (
                    t.cancel.subscribe(),
                    t.messages.clone(),
                    t.owner.clone(),
                    t.params["generation"].clone(),
                    if client.supports_kv_pin {
                        Some(t.priority.load(Ordering::Relaxed))
                    } else {
                        None
                    },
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
                    prio,
                    |kind, piece| {
                        let mut st = rt.store.lock().unwrap();
                        let task = &st.tasks[&tid];
                        if *task.cancel.borrow() {
                            return;
                        }
                        first.get_or_insert_with(|| task.received.elapsed().as_millis() as u64);
                        emit(
                            &mut st,
                            &tid,
                            json!({"type":"task.delta","kind":kind,"delta":piece}),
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
            let pin_ttl = {
                let st = rt.store.lock().unwrap();
                st.tasks
                    .get(&tid)
                    .and_then(|t| t.params.pointer("/cache/pin_ttl_ms").and_then(Value::as_u64))
                    .filter(|v| *v > 0)
            };
            rt.complete_remote(&client, &tid, result, first, pin_ttl).await;
        });
    }

    async fn complete_remote(
        &self,
        client: &Sglang,
        tid: &str,
        result: Result<Option<crate::sglang::Completion>>,
        first: Option<u64>,
        pin_ttl: Option<u64>,
    ) {
        let mut pin_job: Option<(String, String, Vec<Value>, Vec<Value>, u64, bool, Option<String>)> = None;
        let mut unpin_parent_only: Option<(String, String)> = None;
        let (group, mut event, total) = {
            let mut st = self.store.lock().unwrap();
            let Some(t) = st.tasks.get(tid) else { return };
            if terminal(&t.state) {
                return;
            }
            let group = t.group.clone();
            let total = t.received.elapsed().as_millis() as u64;
            let event = match result {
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
                        let tools = t.params["generation"]["tools"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default();
                        let enable_thinking = matches!(
                            t.params.pointer("/generation/reasoning_effort").and_then(Value::as_str),
                            Some("low" | "medium" | "high")
                        );
                        let parent_pinned = t.parent.as_ref().and_then(|pid| {
                            st.contexts.get(pid).filter(|c| c.pinned_until > 0).map(|_| pid.clone())
                        });
                        let tool_wait_ttl = t
                            .params
                            .pointer("/cache/pin_on_tool_calls_ttl_ms")
                            .and_then(Value::as_u64)
                            .filter(|&v| v > 0);
                        let is_tool_calls =
                            completion.reason == "tool_calls" || !completion.calls.is_empty();
                        let effective_pin_ttl = pin_ttl.or_else(|| {
                            if is_tool_calls {
                                tool_wait_ttl
                            } else {
                                None
                            }
                        });
                        if let Some(ttl_ms) = effective_pin_ttl.filter(|_| client.supports_kv_pin) {
                            pin_job = Some((
                                cid.clone(),
                                t.owner.clone(),
                                messages.clone(),
                                tools.clone(),
                                ttl_ms.clamp(1, 600_000),
                                enable_thinking,
                                parent_pinned,
                            ));
                        } else if tool_wait_ttl.is_some() && client.supports_kv_pin {
                            if let Some(pid) = parent_pinned {
                                unpin_parent_only = Some((pid, t.owner.clone()));
                            }
                        }
                        let c = Context {
                            tools,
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
            (group, event, total)
        };

        if let Some((cid, owner, messages, tools, ttl_ms, enable_thinking, old_parent)) = pin_job {
            if let Ok(resp) = client
                .pin_kv(&cid, &owner, &self.epoch, &messages, &tools, ttl_ms, enable_thinking)
                .await
            {
                if resp["ok"].as_bool() == Some(true) {
                    let until = resp["pinned_until_ms"]
                        .as_u64()
                        .unwrap_or_else(|| now_ms() + ttl_ms);
                    let pinned_tokens = resp["pinned_tokens"].as_u64().unwrap_or(0);
                    let mut st = self.store.lock().unwrap();
                    if let Some(ctx) = st.contexts.get_mut(&cid) {
                        ctx.pinned_until = until;
                    }
                    event["cache_retention"] = json!({
                        "handle_retained": true,
                        "pinned": true,
                        "tier": "l1",
                        "pinned_tokens": pinned_tokens,
                        "pinned_until_ms": until,
                        "reason": "sglang_radix_pin"
                    });
                }
            }
            if let Some(pid) = old_parent {
                let _ = client.unpin_kv(&pid, &owner, &self.epoch).await;
                let mut st = self.store.lock().unwrap();
                if let Some(pctx) = st.contexts.get_mut(&pid) {
                    pctx.pinned_until = 0;
                }
            }
        } else if let Some((pid, owner)) = unpin_parent_only {
            let _ = client.unpin_kv(&pid, &owner, &self.epoch).await;
            let mut st = self.store.lock().unwrap();
            if let Some(pctx) = st.contexts.get_mut(&pid) {
                pctx.pinned_until = 0;
            }
            event["cache_retention"] = json!({
                "handle_retained": event["output_ctx_id"].is_string(),
                "pinned": false,
                "reason": "released_on_stop"
            });
        }

        let mut st = self.store.lock().unwrap();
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
