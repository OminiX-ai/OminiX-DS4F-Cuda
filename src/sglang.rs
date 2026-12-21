//! HTTP transport for the local SGLang server. The gateway never loads DS4F weights.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;

#[derive(Clone)]
pub struct Sglang {
    http: Client,
    origin: Url,
    model: String,
    pub context_limit: usize,
    pub supports_kv_pin: bool,
}

pub struct Completion {
    pub calls: Vec<Value>,
    pub text: String,
    pub usage: Value,
    pub reason: String,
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
        let supports_kv_pin = http
            .get(origin.join("internal/kv/pin_stats")?)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success());
        Ok(Self {
            http,
            origin,
            model: model.into(),
            context_limit,
            supports_kv_pin,
        })
    }

    fn cache_salt(&self, epoch: &str, principal: &str) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&(epoch, principal, &self.model))?)
        ))
    }

    fn enable_thinking(generation: &Value) -> bool {
        matches!(
            generation["reasoning_effort"].as_str(),
            Some("low" | "medium" | "high")
        )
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
        let resp: Value = self
            .http
            .post(self.origin.join("internal/kv/warm")?)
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
        if !tools.is_empty() {
            body["tools"] = json!(tools);
        }
        let resp: Value = self
            .http
            .post(self.origin.join("internal/kv/pin")?)
            .json(&body)
            .timeout(Duration::from_secs(10))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        Ok(resp)
    }

    pub async fn unpin_kv(&self, ctx_id: &str, principal: &str, epoch: &str) -> Result<Value> {
        let salt = self.cache_salt(epoch, principal)?;
        let resp: Value = self
            .http
            .post(self.origin.join("internal/kv/unpin")?)
            .json(&json!({
                "model": self.model,
                "ctx_id": ctx_id,
                "cache_salt": salt,
            }))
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
        mut delta: impl FnMut(&str, &str),
    ) -> Result<Completion> {
        // One opaque namespace per gateway epoch, principal and model. Never use
        // a caller-provided request ID or namespace to route cancellation or KV.
        let salt = self.cache_salt(epoch, principal)?;
        let enable_thinking = Self::enable_thinking(generation);
        let tools = crate::tools::declarations(&generation["tools"])?;
        let mut calls = crate::tools::Calls::default();
        let mut body = json!({"model":self.model,"rid":rid,"cache_salt":salt,
                "messages":messages,"max_tokens":max,"temperature":0.0,
                "chat_template_kwargs":{"enable_thinking":enable_thinking},
                "stream":true,"stream_options":{"include_usage":true}});
        if let Some(prio) = priority {
            body["priority"] = json!(prio);
        }
        if !tools.is_empty() {
            body["tools"] = json!(tools);
            if !generation["tool_choice"].is_null() {
                body["tool_choice"] = generation["tool_choice"].clone();
            }
        }
        let mut stream = self
            .http
            .post(self.origin.join("v1/chat/completions")?)
            .json(&body)
            .send()
            .await?
            .error_for_status()?;
        let mut pending = Vec::new();
        let mut text = String::new();
        let mut usage = None;
        let mut reason = None;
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
                        usage,
                        reason,
                    });
                }
                let frame: Value = serde_json::from_str(data)?;
                ensure!(frame["error"].is_null(), "SGLang stream reported an error");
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
