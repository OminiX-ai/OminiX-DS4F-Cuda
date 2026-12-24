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
                    "max_output_tokens"
                        | "temperature"
                        | "tools"
                        | "tool_choice"
                        | "reasoning_effort"
                        | "ignore_eos"
                )
            })
        })
        || p.pointer("/generation/reasoning_effort").is_some_and(|e| {
            !e.is_null()
                && !e.is_u64()
                && !e.is_boolean()
                && !e
                    .as_str()
                    .is_some_and(|s| matches!(s, "none" | "off" | "low" | "medium" | "high" | "max"))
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
        let (messages, tools, token_count, already_pinned, home_dp_rank, ctx_enable_thinking, last_rid) = {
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
                c.home_dp_rank,
                c.enable_thinking,
                c.last_rid,
            )
        };

        let resolve_thinking = || -> bool {
            let v = &p["reasoning_effort"];
            if v.is_null() {
                ctx_enable_thinking
            } else {
                crate::sglang::Sglang::parse_thinking(v).0
            }
        };

        match method {
            "ctx.pin" => {
                let ttl_ms = p["ttl_ms"].as_u64().unwrap_or(60_000).clamp(1, 600_000);
                let enable_thinking = resolve_thinking();
                let resp = client
                    .pin_kv(
                        cid,
                        &principal.id,
                        &self.epoch,
                        &messages,
                        &tools,
                        ttl_ms,
                        enable_thinking,
                        home_dp_rank,
                        last_rid.as_deref(),
                    )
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
                let resolved_dp = resp["dp_idx"]
                    .as_u64()
                    .map(|d| d as usize)
                    .or(home_dp_rank);
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = until;
                    if let Some(dp) = resolved_dp {
                        ctx.home_dp_rank = Some(dp);
                    }
                }
                Ok(json!({
                    "ok": true,
                    "ctx_id": cid,
                    "tier": "l1",
                    "dp_rank": resolved_dp,
                    "replica_id": resolved_dp.map(|d| format!("sglang-dp{d}")).unwrap_or_else(|| "sglang".into()),
                    "pinned_until_ms": until,
                    "pinned_tokens": pinned_tokens
                }))
            }
            "ctx.unpin" => {
                let needs_remote_unpin = {
                    let st = self.store.lock().unwrap();
                    st.contexts
                        .get(cid)
                        .is_some_and(|c| c.engine_synced || c.pending_pin_ttl_ms.is_none())
                };
                if needs_remote_unpin {
                    client
                        .unpin_kv(cid, &principal.id, &self.epoch, home_dp_rank, false)
                        .await
                        .map_err(|e| RpcError::new(-32603, format!("SGLang kv unpin: {e}")))?;
                }
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = 0;
                    ctx.pending_pin_ttl_ms = None;
                }
                Ok(json!({"ok": true, "ctx_id": cid, "dp_rank": home_dp_rank}))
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
                // Fast-path: if already physically pinned with sufficient remaining TTL,
                // avoid redundant re-tokenization of long agent histories.
                let cur_until = {
                    let st = self.store.lock().unwrap();
                    st.contexts.get(cid).map_or(0, |c| c.pinned_until)
                };
                let now = now_ms();
                if cur_until > now.saturating_add(ttl_ms / 2) {
                    return Ok(json!({
                        "ok": true,
                        "ctx_id": cid,
                        "applied": true,
                        "tier": "l1",
                        "dp_rank": home_dp_rank,
                        "replica_id": home_dp_rank.map(|d| format!("sglang-dp{d}")).unwrap_or_else(|| "sglang".into()),
                        "pinned_until_ms": cur_until,
                        "reason": "already_pinned_in_l1"
                    }));
                }
                let enable_thinking = resolve_thinking();
                let resp = client
                    .pin_kv(
                        cid,
                        &principal.id,
                        &self.epoch,
                        &messages,
                        &tools,
                        ttl_ms,
                        enable_thinking,
                        home_dp_rank,
                        last_rid.as_deref(),
                    )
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
                let resolved_dp = resp["dp_idx"]
                    .as_u64()
                    .map(|d| d as usize)
                    .or(home_dp_rank);
                let mut st = self.store.lock().unwrap();
                if let Some(ctx) = st.contexts.get_mut(cid) {
                    ctx.pinned_until = until;
                    if let Some(dp) = resolved_dp {
                        ctx.home_dp_rank = Some(dp);
                    }
                }
                Ok(json!({
                    "ok": true,
                    "ctx_id": cid,
                    "applied": true,
                    "tier": "l1",
                    "dp_rank": resolved_dp,
                    "replica_id": resolved_dp.map(|d| format!("sglang-dp{d}")).unwrap_or_else(|| "sglang".into()),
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
        if wants_pin && p["pin"]["tier"].as_str().is_some_and(|v| v != "l1") {
            return Err(RpcError::new(-32602, "only physical l1 pin tier is supported"));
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
        let est_chars: usize = messages.iter().map(|m| m.to_string().len()).sum();
        let est_count = (est_chars / 3).max(1);
        let count = if wants_eager || est_count > self.settings.context_limit / 2 {
            client
                .count(&messages, &tools)
                .await
                .map_err(|e| RpcError::new(-32603, format!("SGLang tokenize: {e}")))?
        } else {
            est_count
        };
        if count > self.settings.context_limit {
            return Err(context_error(count, self.settings.context_limit));
        }
        let cid = id("ctx");
        let (parent_dp, parent_tokens, parent_thinking, parent_synced_anc) = {
            let st = self.store.lock().unwrap();
            let p_info = if let Some(ref parent) = parent {
                let pc = checked_context(&st, parent, principal)?;
                let anc = if pc.engine_synced {
                    Some((parent.clone(), pc.messages.len()))
                } else {
                    pc.synced_ancestor.clone()
                };
                (pc.home_dp_rank, pc.token_count, pc.enable_thinking, anc)
            } else {
                (None, 0, false, None)
            };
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
            p_info
        };
        let warm_thinking = if p["reasoning_effort"].is_null() {
            parent_thinking
        } else {
            crate::sglang::Sglang::parse_thinking(&p["reasoning_effort"]).0
        };
        let mut cached_tokens: u64 = 0;
        let mut pinned_until: u64 = 0;
        let mut warm_fast_path = false;
        let mut tier = "cold";
        let mut assigned_dp: Option<usize> = parent_dp;
        let mut pending_pin_ttl: Option<u64> = None;
        if wants_eager {
            let rid = format!("warm_{cid}");
            let pin_ttl = if wants_pin {
                Some(p["pin"]["ttl_ms"].as_u64().unwrap_or(60_000).clamp(1, 600_000))
            } else {
                None
            };
            let (target_dp, _lease) = client
                .select_dp_and_lease(parent_dp, count, parent_tokens)
                .await;
            let warm_resp = client
                .warm_kv(
                    &cid,
                    &rid,
                    &principal.id,
                    &self.epoch,
                    &messages,
                    &tools,
                    warm_thinking,
                    pin_ttl,
                    Some(target_dp),
                )
                .await
                .map_err(|e| RpcError::new(-32603, format!("SGLang eager warm: {e}")))?;
            assigned_dp = Some(
                warm_resp["dp_idx"]
                    .as_u64()
                    .map(|d| d as usize)
                    .unwrap_or(target_dp),
            );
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
        } else if wants_pin {
            // Defer physical pin on lazy/none fork until the first task.submit(ctx_id) runs inline on /v1/oasp/chat!
            let ttl_ms = p["pin"]["ttl_ms"].as_u64().unwrap_or(60_000).clamp(1, 600_000);
            pending_pin_ttl = Some(ttl_ms);
            pinned_until = now_ms() + ttl_ms;
            tier = "l1";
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
                home_dp_rank: assigned_dp,
                enable_thinking: warm_thinking,
                last_rid: None,
                engine_synced: wants_eager,
                synced_ancestor: if wants_eager { None } else { parent_synced_anc },
                pending_pin_ttl_ms: pending_pin_ttl,
            },
        );
        let replica_id = assigned_dp
            .map(|d| format!("sglang-dp{d}"))
            .unwrap_or_else(|| "sglang".into());
        Ok(
            json!({"ctx_id":cid,"parent_ctx_id":parent,"model":self.settings.model_id,
            "token_count":count,"cached_tokens":cached_tokens,"reused_tokens":0,"tier":tier,"pinned_until_ms":pinned_until,"warm_fast_path":warm_fast_path,"dp_rank":assigned_dp,"replica_id":replica_id,"deduplicated":false}),
        )
    }

    pub(super) fn spawn_remote(&self, client: Sglang, tid: String, max: usize) {
        let rt = self.clone();
        tokio::spawn(async move {
            let capacity = rt.settings.replay_capacity;
            let (
                mut cancelled,
                messages,
                delta_messages,
                owner,
                generation,
                prio,
                parent_id,
                preferred_dp,
                parent_tokens,
                parent_pinned,
                keep_ctx,
                input_ctx_for_drop,
                pin_ttl,
                tool_wait_ttl,
            ) = {
                let mut st = rt.store.lock().unwrap();
                emit(&mut st, &tid, json!({"type":"task.queued"}), capacity);
                let t = &st.tasks[&tid];
                let (p_dp, p_toks, p_msg_len, p_pinned, p_synced, p_anc, p_pending_pin) = t
                    .parent
                    .as_ref()
                    .and_then(|pid| st.contexts.get(pid))
                    .map(|c| {
                        (
                            c.home_dp_rank,
                            c.token_count,
                            c.messages.len(),
                            c.pinned_until > 0 && c.engine_synced,
                            c.engine_synced,
                            c.synced_ancestor.clone(),
                            c.pending_pin_ttl_ms,
                        )
                    })
                    .unwrap_or((None, 0, 0, false, false, None, None));
                let (synced_parent_id, delta_msgs) = if p_synced && p_msg_len > 0 && p_msg_len <= t.messages.len() {
                    (t.parent.clone(), t.messages[p_msg_len..].to_vec())
                } else if let Some((anc_id, anc_len)) = p_anc.filter(|(_, l)| *l > 0 && *l <= t.messages.len()) {
                    (Some(anc_id), t.messages[anc_len..].to_vec())
                } else {
                    (None, t.messages.clone())
                };
                let keep = t
                    .params
                    .pointer("/cache/on_complete")
                    .and_then(Value::as_str)
                    != Some("drop");
                let pin_ttl = t
                    .params
                    .pointer("/cache/pin_ttl_ms")
                    .and_then(Value::as_u64)
                    .filter(|v| *v > 0)
                    .or(p_pending_pin);
                let tool_wait_ttl = t
                    .params
                    .pointer("/cache/pin_on_tool_calls_ttl_ms")
                    .and_then(Value::as_u64)
                    .filter(|v| *v > 0);
                let input_ctx_for_drop = if !keep { t.parent.clone() } else { None };
                (
                    t.cancel.subscribe(),
                    t.messages.clone(),
                    delta_msgs,
                    t.owner.clone(),
                    t.params["generation"].clone(),
                    if client.supports_kv_pin {
                        Some(t.priority.load(Ordering::Relaxed))
                    } else {
                        None
                    },
                    synced_parent_id,
                    p_dp,
                    p_toks,
                    p_pinned && keep,
                    keep,
                    input_ctx_for_drop,
                    pin_ttl,
                    tool_wait_ttl,
                )
            };
            // Pre-allocate output_ctx_id (or reuse input ctx_id with store_prompt_only when on_complete="drop")
            let (pre_ctx_id, store_prompt_only) = if keep_ctx {
                (Some(id("ctx")), false)
            } else {
                (input_ctx_for_drop.clone(), true)
            };
            // Approximate prompt tokens from serialized message length (~4 chars/token) for fits-first check
            let est_chars: usize = messages
                .iter()
                .map(|m| m.to_string().len())
                .sum();
            let est_need = (est_chars / 4).max(parent_tokens).saturating_add(max);
            let (routed_dp, _dp_lease) = client
                .select_dp_and_lease(preferred_dp, est_need, parent_tokens)
                .await;
            let mut first = None;
            let result = if *cancelled.borrow_and_update() {
                Ok(None)
            } else {
                let oasp_delta = if client.supports_kv_pin {
                    Some(crate::sglang::OaspChatDelta {
                        parent_ctx_id: parent_id.as_deref(),
                        delta_messages: &delta_messages,
                        output_ctx_id: pre_ctx_id.as_deref(),
                        store_prompt_only,
                        pin_ttl_ms: pin_ttl,
                        pin_on_tool_calls_ttl_ms: tool_wait_ttl,
                        unpin_ctx_id: if parent_pinned {
                            parent_id.as_deref()
                        } else {
                            None
                        },
                    })
                } else {
                    None
                };
                let generate = client.generate(
                    &tid,
                    &owner,
                    &rt.epoch,
                    &messages,
                    max,
                    &generation,
                    prio,
                    Some(routed_dp),
                    oasp_delta,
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
            rt.complete_remote(&client, &tid, routed_dp, pre_ctx_id, result, first, pin_ttl)
                .await;
        });
    }

    async fn complete_remote(
        &self,
        client: &Sglang,
        tid: &str,
        routed_dp: usize,
        pre_ctx_id: Option<String>,
        result: Result<Option<crate::sglang::Completion>>,
        first: Option<u64>,
        pin_ttl: Option<u64>,
    ) {
        let mut pin_job: Option<(
            String,
            String,
            Vec<Value>,
            Vec<Value>,
            u64,
            bool,
            Option<(String, Option<usize>)>,
        )> = None;
        let mut unpin_parent_only: Option<(String, String, Option<usize>)> = None;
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
                        if !completion.reasoning.is_empty() {
                            assistant["reasoning_content"] = json!(completion.reasoning);
                        }
                        for call in &completion.calls {
                            output.push(json!({"type":"function_call","call_id":call["id"],"name":call["function"]["name"],"arguments":call["function"]["arguments"]}));
                        }
                    }
                    let inline_pin = completion.oasp_pin.clone();
                    let inline_handled = inline_pin
                        .as_ref()
                        .and_then(|v| v["handled"].as_bool())
                        .unwrap_or(false);
                    let mut inline_pinned_until: u64 = 0;
                    let mut inline_retention: Option<Value> = None;
                    let ctx = if t
                        .params
                        .pointer("/cache/on_complete")
                        .and_then(Value::as_str)
                        != Some("drop")
                    {
                        let cid = pre_ctx_id.unwrap_or_else(|| id("ctx"));
                        let mut messages = t.messages.clone();
                        messages.push(assistant);
                        let tools = t.params["generation"]["tools"]
                            .as_array()
                            .cloned()
                            .unwrap_or_default();
                        let enable_thinking = crate::sglang::Sglang::parse_thinking(
                            &t.params["generation"]["reasoning_effort"],
                        )
                        .0;
                        let parent_pinned = t.parent.as_ref().and_then(|pid| {
                            st.contexts
                                .get(pid)
                                .filter(|c| c.pinned_until > 0)
                                .map(|c| (pid.clone(), c.home_dp_rank))
                        });
                        let mut clear_parent_pin: Option<String> = None;
                        if inline_handled {
                            if let Some((pid, _)) = &parent_pinned {
                                clear_parent_pin = Some(pid.clone());
                            }
                            if let Some(ref ip) = inline_pin {
                                if ip["pinned"].as_bool() == Some(true) {
                                    inline_pinned_until = ip["pinned_until_ms"]
                                        .as_u64()
                                        .unwrap_or_else(|| now_ms() + pin_ttl.unwrap_or(60_000));
                                    inline_retention = Some(json!({
                                        "handle_retained": true,
                                        "pinned": true,
                                        "tier": "l1",
                                        "dp_rank": ip["dp_idx"].as_u64().unwrap_or(routed_dp as u64),
                                        "pinned_tokens": ip["pinned_tokens"].as_u64().unwrap_or(0),
                                        "pinned_until_ms": inline_pinned_until,
                                        "reason": "sglang_oasp_inline_pin"
                                    }));
                                }
                            }
                        } else {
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
                                if let Some((pid, pdp)) = parent_pinned {
                                    unpin_parent_only = Some((pid, t.owner.clone(), pdp));
                                }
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
                            pinned_until: inline_pinned_until,
                            home_dp_rank: Some(routed_dp),
                            enable_thinking,
                            last_rid: Some(tid.to_owned()),
                            engine_synced: inline_handled,
                            synced_ancestor: None,
                            pending_pin_ttl_ms: None,
                        };
                        st.contexts.insert(cid.clone(), c);
                        if let Some(pid) = clear_parent_pin {
                            if let Some(pctx) = st.contexts.get_mut(&pid) {
                                pctx.pinned_until = 0;
                            }
                        }
                        Some(cid)
                    } else {
                        // on_complete == "drop" (e.g. gaac-baseline replay_official.py pattern):
                        // Record home_dp_rank + engine_synced on the input ctx_id so subsequent ctx.fork(parent=input_cid)
                        // stays 100% sticky on the exact DP rank and hits incremental delta tokenization!
                        if let Some(input_cid) = t.parent.clone() {
                            if let Some(ictx) = st.contexts.get_mut(&input_cid) {
                                ictx.home_dp_rank = Some(routed_dp);
                                ictx.token_count = tokens as usize;
                                ictx.last_rid = Some(tid.to_owned());
                                if inline_handled {
                                    ictx.engine_synced = true;
                                    ictx.synced_ancestor = None;
                                    ictx.pending_pin_ttl_ms = None;
                                    if let Some(ref ip) = inline_pin {
                                        if ip["pinned"].as_bool() == Some(true) {
                                            ictx.pinned_until = ip["pinned_until_ms"]
                                                .as_u64()
                                                .unwrap_or_else(|| now_ms() + pin_ttl.unwrap_or(60_000));
                                        }
                                    }
                                }
                            }
                        }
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
                    let retention_val = inline_retention.unwrap_or_else(|| {
                        json!({"handle_retained":ctx.is_some(),"dp_rank":routed_dp,"reason":"backend_managed"})
                    });
                    json!({"type":"task.completed","usage":usage,"output_ctx_id":ctx,
                        "dp_rank":routed_dp,"replica_id":format!("sglang-dp{routed_dp}"),
                        "finish_reason":completion.reason,
                        "cache_retention":retention_val,
                        "status":if completion.reason=="length"{"incomplete"}else{"completed"},
                        "output":output})
                }
            };
            (group, event, total)
        };

        if let Some((cid, owner, messages, tools, ttl_ms, enable_thinking, old_parent)) = pin_job {
            if let Ok(resp) = client
                .pin_kv(
                    &cid,
                    &owner,
                    &self.epoch,
                    &messages,
                    &tools,
                    ttl_ms,
                    enable_thinking,
                    Some(routed_dp),
                    Some(tid),
                )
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
                        "dp_rank": routed_dp,
                        "pinned_tokens": pinned_tokens,
                        "pinned_until_ms": until,
                        "reason": "sglang_radix_pin"
                    });
                }
            }
            if let Some((pid, pdp)) = old_parent {
                let _ = client.unpin_kv(&pid, &owner, &self.epoch, pdp, false).await;
                let mut st = self.store.lock().unwrap();
                if let Some(pctx) = st.contexts.get_mut(&pid) {
                    pctx.pinned_until = 0;
                }
            }
        } else if let Some((pid, owner, pdp)) = unpin_parent_only {
            let _ = client.unpin_kv(&pid, &owner, &self.epoch, pdp, false).await;
            let mut st = self.store.lock().unwrap();
            if let Some(pctx) = st.contexts.get_mut(&pid) {
                pctx.pinned_until = 0;
            }
            event["cache_retention"] = json!({
                "handle_retained": event["output_ctx_id"].is_string(),
                "pinned": false,
                "dp_rank": routed_dp,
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
