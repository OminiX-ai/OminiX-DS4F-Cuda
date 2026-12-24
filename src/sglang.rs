//! HTTP transport for the local SGLang server. The gateway never loads DS4F weights.
use crate::dp_router::{DpLease, DpReplicaSnapshot, DpRouter};
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone)]
pub struct Sglang {
    http: Client,
    origin: Url,
    model: String,
    pub context_limit: usize,
    pub supports_kv_pin: bool,
    pub dp_router: Arc<DpRouter>,
}

pub struct OaspChatDelta<'a> {
    pub parent_ctx_id: Option<&'a str>,
    pub delta_messages: &'a [Value],
    pub output_ctx_id: Option<&'a str>,
    pub store_prompt_only: bool,
    pub pin_ttl_ms: Option<u64>,
    pub pin_on_tool_calls_ttl_ms: Option<u64>,
    pub unpin_ctx_id: Option<&'a str>,
}

pub struct Completion {
    pub calls: Vec<Value>,
    pub text: String,
    pub reasoning: String,
    pub usage: Value,
    pub reason: String,
    pub oasp_pin: Option<Value>,
}

impl Sglang {
    pub async fn connect(origin: &str, model: &str, limit: usize) -> Result<Self> {
        let origin = Url::parse(origin)?;
        ensure!(
            origin.scheme() == "http"
                && origin.host().is_some()
                && origin.path() == "/"
                && origin.query().is_none()
                && origin.fragment().is_none()
                && origin.username().is_empty()
                && origin.password().is_none(),
            "use an HTTP origin without credentials, path or query"
        );
        let mut headers = reqwest::header::HeaderMap::new();
        if let Ok(key) = std::env::var("SGLANG_API_KEY") {
            let mut h = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))?;
            h.set_sensitive(true);
            headers.insert(reqwest::header::AUTHORIZATION, h);
        }
        let http = Client::builder()
            .no_proxy()
            .tcp_nodelay(true)
            .redirect(reqwest::redirect::Policy::none())
            .default_headers(headers)
            .connect_timeout(Duration::from_secs(5))
            .read_timeout(Duration::from_secs(300))
            .build()?;
        let models: Value = http
            .get(origin.join("v1/models")?)
            .timeout(Duration::from_secs(10))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        let entry = models["data"]
            .as_array()
            .and_then(|a| a.iter().find(|m| m["id"] == model))
            .context("requested model is not advertised by SGLang")?;
        let context_limit = entry["max_model_len"]
            .as_u64()
            .filter(|x| *x > 0)
            .map_or(limit, |n| limit.min(n as usize));

        let mut supports_kv_pin = false;
        let mut dp_size = 1usize;
        if let Ok(resp) = http
            .get(origin.join("internal/kv/pin_stats")?)
            .timeout(Duration::from_secs(3))
            .send()
            .await
        {
            if resp.status().is_success() {
                supports_kv_pin = true;
                if let Ok(v) = resp.json::<Value>().await {
                    if let Some(n) = v["dp_size"].as_u64().filter(|&n| n > 0) {
                        dp_size = n as usize;
                    } else if let Some(arr) = v["replicas"].as_array().filter(|a| !a.is_empty()) {
                        dp_size = arr.len();
                    }
                }
            }
        }
        if dp_size <= 1 {
            if let Ok(resp) = http
                .get(origin.join("v1/loads?include=core")?)
                .timeout(Duration::from_secs(3))
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(v) = resp.json::<Value>().await {
                        if let Some(arr) = v["loads"].as_array().filter(|a| !a.is_empty()) {
                            dp_size = arr.len();
                        }
                    }
                }
            }
        }
        let client = Self {
            http,
            origin,
            model: model.into(),
            context_limit,
            supports_kv_pin,
            dp_router: DpRouter::new(dp_size),
        };
        let _ = client.refresh_dp_snapshots_inner().await;
        Ok(client)
    }

    fn cache_salt(&self, epoch: &str, principal: &str) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(epoch, principal, &self.model))?)
        ))
    }

    pub fn parse_thinking(v: &Value) -> (bool, Option<u64>) {
        if let Some(n) = v.as_u64() {
            return (n > 0, Some(n));
        }
        if let Some(b) = v.as_bool() {
            return (b, Some(if b { 50 } else { 0 }));
        }
        match v.as_str() {
            Some("low" | "medium" | "high" | "max") => (true, None),
            Some("none" | "off") => (false, Some(0)),
            _ => (false, None),
        }
    }

    fn chat_template_kwargs(generation: &Value) -> (bool, Value) {
        let (thinking, budget) = Self::parse_thinking(&generation["reasoning_effort"]);
        let mut ctk = json!({"enable_thinking": thinking, "thinking": thinking});
        if thinking {
            if let Some(b) = budget {
                ctk["reasoning_effort"] = json!(b);
            }
        }
        (thinking, ctk)
    }

    async fn refresh_dp_snapshots_inner(&self) -> Result<()> {
        if self.dp_router.dp_size() <= 1 {
            return Ok(());
        }
        let dp_size = self.dp_router.dp_size();
        let mut snaps: Vec<DpReplicaSnapshot> = (0..dp_size)
            .map(|dp_idx| DpReplicaSnapshot {
                dp_idx,
                ..DpReplicaSnapshot::default()
            })
            .collect();

        let loads_fut = async {
            let url = self.origin.join("v1/loads?include=core").ok()?;
            let resp = self
                .http
                .get(url)
                .timeout(Duration::from_millis(400))
                .send()
                .await
                .ok()?;
            if !resp.status().is_success() {
                return None;
            }
            resp.json::<Value>().await.ok()
        };
        let stats_fut = async {
            if !self.supports_kv_pin {
                return None;
            }
            let url = self.origin.join("internal/kv/pin_stats").ok()?;
            let resp = self
                .http
                .get(url)
                .timeout(Duration::from_millis(400))
                .send()
                .await
                .ok()?;
            if !resp.status().is_success() {
                return None;
            }
            resp.json::<Value>().await.ok()
        };
        let (loads_val, stats_val) = tokio::join!(loads_fut, stats_fut);

        if let Some(v) = loads_val {
            if let Some(arr) = v["loads"].as_array() {
                for (idx, item) in arr.iter().enumerate() {
                    let dp = item["dp_rank"].as_u64().unwrap_or(idx as u64) as usize;
                    if dp < dp_size {
                        snaps[dp].running = item["num_reqs"]
                            .as_u64()
                            .or_else(|| item.pointer("/core/num_reqs").and_then(Value::as_u64))
                            .unwrap_or(0) as usize;
                        snaps[dp].waiting = item["num_waiting_reqs"]
                            .as_u64()
                            .or_else(|| {
                                item.pointer("/core/num_waiting_reqs")
                                    .and_then(Value::as_u64)
                            })
                            .unwrap_or(0) as usize;
                    }
                }
            }
        }
        if let Some(v) = stats_val {
            if let Some(arr) = v["replicas"].as_array() {
                for (idx, item) in arr.iter().enumerate() {
                    let dp = item["dp_idx"].as_u64().unwrap_or(idx as u64) as usize;
                    if dp < dp_size {
                        snaps[dp].pinned_contexts = item["pinned_contexts"].as_u64().unwrap_or(0);
                        snaps[dp].pinned_tokens = item["pinned_tokens"].as_u64().unwrap_or(0);
                        snaps[dp].max_pinned_tokens =
                            item["max_pinned_tokens"].as_u64().unwrap_or(0);
                        snaps[dp].total_kv_tokens = item["total_kv_tokens"].as_u64().unwrap_or(0);
                        let protected = item["protected_tokens"].as_u64().unwrap_or(0);
                        let avail = item["available_kv_tokens"].as_u64().unwrap_or(0);
                        let evict = item["evictable_tokens"].as_u64().unwrap_or(0);
                        let reported_free = item["free_kv_tokens"].as_u64().unwrap_or_else(|| {
                            if avail > 0 || evict > 0 {
                                avail.saturating_add(evict)
                            } else {
                                snaps[dp].total_kv_tokens.saturating_sub(protected)
                            }
                        });
                        let total = snaps[dp].total_kv_tokens;
                        let free = if total > 0
                            && avail.saturating_add(evict).saturating_add(protected) < total / 2
                        {
                            total.saturating_sub(protected)
                        } else {
                            reported_free
                        };
                        snaps[dp].free_kv_tokens = free;
                    }
                }
            }
        }
        self.dp_router.update_snapshots(snaps);
        Ok(())
    }

    pub async fn select_dp_and_lease(
        &self,
        preferred_dp: Option<usize>,
        need_tokens: usize,
        cached_prefix_tokens: usize,
    ) -> (usize, DpLease) {
        if let Some(_guard) = self.dp_router.try_begin_refresh() {
            let _ = self.refresh_dp_snapshots_inner().await;
        }
        let dp = self
            .dp_router
            .select_target_dp(preferred_dp, need_tokens, cached_prefix_tokens);
        let lease = self.dp_router.acquire_lease(dp);
        (dp, lease)
    }

    pub async fn oasp_metrics_text(&self) -> Result<String> {
        Ok(self
            .http
            .get(self.origin.join("v1/oasp/metrics")?)
            .timeout(Duration::from_secs(3))
            .send()
            .await?
            .error_for_status()?
            .text()
            .await?)
    }

    pub async fn kv_pin_stats(&self) -> Result<Value> {
        let resp: Value = self
            .http
            .get(self.origin.join("internal/kv/pin_stats")?)
            .timeout(Duration::from_secs(5))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(resp)
    }

    pub async fn warm_kv(
        &self,
        ctx_id: &str,
        rid: &str,
        principal: &str,
        epoch: &str,
        messages: &[Value],
        tools: &[Value],
        enable_thinking: bool,
        pin_ttl_ms: Option<u64>,
        target_dp_rank: Option<usize>,
    ) -> Result<Value> {
        let salt = self.cache_salt(epoch, principal)?;
        let mut body = json!({
            "ctx_id": ctx_id,
            "principal": principal,
            "model": self.model,
            "rid": rid,
            "cache_salt": salt,
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        });
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        if let Some(ttl) = pin_ttl_ms {
            body["pin_ttl_ms"] = json!(ttl);
        }
        let mut req = self.http.post(self.origin.join("internal/kv/warm")?);
        if let Some(dp) = target_dp_rank.filter(|_| self.dp_router.dp_size() > 1) {
            body["target_dp_rank"] = json!(dp);
            body["routed_dp_rank"] = json!(dp);
            req = req
                .header("x-data-parallel-rank", dp.to_string())
                .header("x-override-routed-dp-rank", dp.to_string());
        }
        let resp: Value = req
            .json(&body)
            .timeout(Duration::from_secs(120))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(resp)
    }

    pub async fn pin_kv(
        &self,
        ctx_id: &str,
        principal: &str,
        epoch: &str,
        messages: &[Value],
        tools: &[Value],
        ttl_ms: u64,
        enable_thinking: bool,
        target_dp_rank: Option<usize>,
        rid: Option<&str>,
    ) -> Result<Value> {
        let salt = self.cache_salt(epoch, principal)?;
        let mut body = json!({
            "model": self.model,
            "ctx_id": ctx_id,
            "cache_salt": salt,
            "messages": messages,
            "ttl_ms": ttl_ms,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        });
        if let Some(r) = rid {
            body["rid"] = json!(r);
        }
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        let mut req = self.http.post(self.origin.join("internal/kv/pin")?);
        if let Some(dp) = target_dp_rank.filter(|_| self.dp_router.dp_size() > 1) {
            body["target_dp_rank"] = json!(dp);
            body["routed_dp_rank"] = json!(dp);
            req = req
                .header("x-data-parallel-rank", dp.to_string())
                .header("x-override-routed-dp-rank", dp.to_string());
        }
        let resp: Value = req
            .json(&body)
            .timeout(Duration::from_secs(10))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(resp)
    }

    pub async fn unpin_kv(
        &self,
        ctx_id: &str,
        principal: &str,
        epoch: &str,
        target_dp_rank: Option<usize>,
        drop_ctx: bool,
    ) -> Result<Value> {
        let salt = self.cache_salt(epoch, principal)?;
        let mut body = json!({
            "model": self.model,
            "ctx_id": ctx_id,
            "cache_salt": salt,
            "drop": drop_ctx,
        });
        let mut req = self.http.post(self.origin.join("internal/kv/unpin")?);
        if let Some(dp) = target_dp_rank.filter(|_| self.dp_router.dp_size() > 1) {
            body["target_dp_rank"] = json!(dp);
            body["routed_dp_rank"] = json!(dp);
            req = req
                .header("x-data-parallel-rank", dp.to_string())
                .header("x-override-routed-dp-rank", dp.to_string());
        }
        let resp: Value = req
            .json(&body)
            .timeout(Duration::from_secs(5))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(resp)
    }

    pub async fn count(&self, messages: &[Value], tools: &[Value]) -> Result<usize> {
        let mut body = json!({"model":self.model,"messages":messages,"chat_template_kwargs":{"enable_thinking":false}});
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        let result: Value = self
            .http
            .post(self.origin.join("tokenize")?)
            .json(&body)
            .timeout(Duration::from_secs(30))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(result["count"]
            .as_u64()
            .context("missing SGLang token count")? as usize)
    }

    pub async fn abort(&self, rid: &str) -> Result<()> {
        self.http
            .post(self.origin.join("abort_request")?)
            .json(&json!({"rid":rid,"abort_all":false}))
            .timeout(Duration::from_secs(5))
            .send()
            .await?
            .error_for_status()?;
        Ok(())
    }

    pub async fn generate(
        &self,
        rid: &str,
        principal: &str,
        epoch: &str,
        messages: &[Value],
        max: usize,
        generation: &Value,
        priority: Option<u8>,
        target_dp_rank: Option<usize>,
        oasp_delta: Option<OaspChatDelta<'_>>,
        mut delta: impl FnMut(&str, &str),
    ) -> Result<Completion> {
        let salt = self.cache_salt(epoch, principal)?;
        let (enable_thinking, ctk) = Self::chat_template_kwargs(generation);
        let ignore_eos = generation["ignore_eos"].as_bool().unwrap_or(false);
        let tools = crate::tools::declarations(&generation["tools"])?;
        let mut calls = crate::tools::Calls::default();
        let (endpoint, mut body) = if let Some(od) = oasp_delta.filter(|_| self.supports_kv_pin) {
            let mut b = json!({
                "model": self.model,
                "rid": rid,
                "principal": principal,
                "cache_salt": salt,
                "max_tokens": max,
                "temperature": 0.0,
                "chat_template_kwargs": ctk,
                "stream": true,
                "stream_options": {"include_usage": true},
            });
            if ignore_eos {
                b["ignore_eos"] = json!(true);
            }
            if let Some(pid) = od.parent_ctx_id {
                b["parent_ctx_id"] = json!(pid);
                b["delta_messages"] = json!(od.delta_messages);
            } else {
                b["messages"] = json!(messages);
            }
            if let Some(ocid) = od.output_ctx_id {
                b["output_ctx_id"] = json!(ocid);
                if od.store_prompt_only {
                    b["store_prompt_only"] = json!(true);
                }
            }
            if let Some(ttl) = od.pin_ttl_ms {
                b["pin_ttl_ms"] = json!(ttl);
            }
            if let Some(ttl) = od.pin_on_tool_calls_ttl_ms {
                b["pin_on_tool_calls_ttl_ms"] = json!(ttl);
            }
            if let Some(upid) = od.unpin_ctx_id {
                b["unpin_ctx_id"] = json!(upid);
            }
            ("v1/oasp/chat", b)
        } else {
            let mut b = json!({"model":self.model,"rid":rid,"cache_salt":salt,
                "messages":messages,"max_tokens":max,"temperature":0.0,
                "chat_template_kwargs":ctk,
                "stream":true,"stream_options":{"include_usage":true}});
            if ignore_eos {
                b["ignore_eos"] = json!(true);
            }
            ("v1/chat/completions", b)
        };
        if let Some(prio) = priority {
            body["priority"] = json!(prio);
        }
        if !tools.is_empty() {
            body["tools"] = json!(tools);
            if !generation["tool_choice"].is_null() {
                body["tool_choice"] = generation["tool_choice"].clone();
            }
        }
        let mut req = self.http.post(self.origin.join(endpoint)?);
        if let Some(dp) = target_dp_rank.filter(|_| self.dp_router.dp_size() > 1) {
            body["routed_dp_rank"] = json!(dp);
            req = req
                .header("x-data-parallel-rank", dp.to_string())
                .header("x-override-routed-dp-rank", dp.to_string());
        }
        let mut stream = req.json(&body).send().await?.error_for_status()?;
        let mut pending = Vec::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut usage = None;
        let mut reason = None;
        let mut oasp_pin = None;
        while let Some(chunk) = stream.chunk().await? {
            // TCP may split both UTF-8 codepoints and SSE records.
            for fragment in chunk.split_inclusive(|b| *b == b'\n') {
                ensure!(
                    pending.len() + fragment.len() <= 4 * 1024 * 1024,
                    "oversized SGLang SSE line"
                );
                pending.extend_from_slice(fragment);
                if !fragment.ends_with(b"\n") {
                    continue;
                }
                let line = std::mem::take(&mut pending);
                let line = std::str::from_utf8(&line)?.trim();
                if line.is_empty() || line.starts_with(':') {
                    continue;
                }
                let data = line
                    .strip_prefix("data:")
                    .context("invalid SSE field")?
                    .trim();
                if data == "[DONE]" {
                    let reason: String = reason.context("missing finish reason")?;
                    let usage = usage.context("missing SGLang usage")?;
                    return Ok(Completion {
                        calls: calls.finish(&tools, &reason)?,
                        text,
                        reasoning,
                        usage,
                        reason,
                        oasp_pin,
                    });
                }
                let frame: Value = serde_json::from_str(data)?;
                ensure!(frame["error"].is_null(), "SGLang stream reported an error");
                if let Some(op) = frame.get("oasp_pin").filter(|v| v.is_object()) {
                    oasp_pin = Some(op.clone());
                    continue;
                }
                if let Some(u) = frame.get("usage").filter(|u| u.is_object()) {
                    ensure!(
                        u["prompt_tokens"].as_u64().is_some()
                            && u["completion_tokens"].as_u64().is_some(),
                        "incomplete usage"
                    );
                    usage = Some(u.clone());
                }
                for item in frame["choices"].as_array().context("missing choices")? {
                    ensure!(item["index"] == 0, "unexpected choice");
                    let d = &item["delta"];
                    if !d["tool_calls"].is_null() {
                        ensure!(reason.is_none(), "tool delta after finish");
                        calls.push(&d["tool_calls"])?;
                    }
                    if !enable_thinking {
                        ensure!(
                            d["reasoning_content"].as_str().unwrap_or("").is_empty(),
                            "unexpected reasoning on chat backend"
                        );
                    } else if let Some(rpiece) =
                        d["reasoning_content"].as_str().filter(|s| !s.is_empty())
                    {
                        ensure!(reason.is_none(), "reasoning after finish");
                        reasoning.push_str(rpiece);
                        delta("reasoning", rpiece);
                    }
                    if let Some(piece) = d["content"].as_str().filter(|s| !s.is_empty()) {
                        ensure!(reason.is_none(), "content after finish");
                        text.push_str(piece);
                        delta("text", piece);
                    }
                    if let Some(value) = item["finish_reason"].as_str() {
                        if !matches!(value, "length" | "stop" | "tool_calls") {
                            bail!("unsupported SGLang finish reason")
                        }
                        reason = Some(value.to_owned());
                    }
                }
            }
        }
        bail!("SGLang disconnected before [DONE]")
    }
}
