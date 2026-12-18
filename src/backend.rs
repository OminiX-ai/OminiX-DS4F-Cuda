use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::VarBuilder;
use candle_transformers::models::qwen3::{Config, ModelForCausalLM};
use minijinja::{context, Environment};
use serde_json::{json, Value};
use std::{fs, path::Path};
use tokenizers::Tokenizer;

#[derive(Clone)]
pub struct Snapshot {
    pub model: ModelForCausalLM,
    pub tokens: Vec<u32>,
    pub logits: Option<Tensor>,
}
impl Snapshot {
    pub fn bind_for_drop(&self) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some(logits) = &self.logits {
            if let Device::Cuda(d) = logits.device() {
                d.cuda_stream().context().bind_to_thread()?;
            }
        }
        Ok(())
    }
}
impl Drop for Snapshot {
    fn drop(&mut self) {
        // Snapshots can lose their last reference on a Tokio RPC thread.
        // Bind before Candle frees the model KV and logits allocations.
        let _ = self.bind_for_drop();
    }
}

pub struct Backend {
    pub base: ModelForCausalLM,
    pub device: Device,
    pub tokenizer: Tokenizer,
    pub template: String,
    pub eos: Vec<u32>,
    pub model_id: String,
    pub kv_bytes_per_token: usize,
}

impl Backend {
    pub fn load(directory: &Path, model_id: String, cuda: bool) -> Result<Self> {
        let cfg_value: Value = serde_json::from_slice(&fs::read(directory.join("config.json"))?)?;
        let cfg: Config = serde_json::from_value(cfg_value.clone())?;
        let device = if cuda {
            Device::new_cuda(0).context("CUDA device creation failed; no CPU fallback")?
        } else {
            Device::Cpu
        };
        #[cfg(feature = "cuda")]
        candle_core::cuda_backend::set_gemm_reduced_precision_f32(false);
        let dtype = DType::F32;
        let mut files = fs::read_dir(directory)?
            .filter_map(|x| x.ok())
            .map(|x| x.path())
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect::<Vec<_>>();
        files.sort();
        if files.is_empty() {
            bail!("no safetensors weights in {}", directory.display());
        }
        // Trusted, pinned local weight files; mmap ownership is maintained by VarBuilder.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, &device)? };
        let base = ModelForCausalLM::new(&cfg, vb)?;
        let tokenizer = Tokenizer::from_file(directory.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        let tc: Value =
            serde_json::from_slice(&fs::read(directory.join("tokenizer_config.json"))?)?;
        let template = tc["chat_template"]
            .as_str()
            .context("official chat_template missing")?
            .to_string();
        let mut eos = vec![];
        if let Some(v) = cfg_value["eos_token_id"].as_u64() {
            eos.push(v as u32);
        }
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(v) = tokenizer.token_to_id(name) {
                eos.push(v);
            }
        }
        let kv_bytes_per_token = 2
            * cfg_value["num_hidden_layers"].as_u64().unwrap_or(0) as usize
            * cfg_value["num_key_value_heads"].as_u64().unwrap_or(0) as usize
            * cfg_value["head_dim"].as_u64().unwrap_or(128) as usize
            * dtype.size_in_bytes();
        Ok(Self {
            base,
            device,
            tokenizer,
            template,
            eos,
            model_id,
            kv_bytes_per_token,
        })
    }

    pub fn fresh(&self) -> Snapshot {
        let mut model = self.base.clone();
        model.clear_kv_cache();
        Snapshot {
            model,
            tokens: vec![],
            logits: None,
        }
    }

    pub fn forward(&self, state: &mut Snapshot, tokens: &[u32]) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(d) = &self.device {
            d.cuda_stream().context().bind_to_thread()?;
        }
        if tokens.is_empty() {
            return Ok(());
        }
        let input = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        state.logits = Some(
            state
                .model
                .forward(&input, state.tokens.len())?
                .squeeze(0)?
                .squeeze(0)?,
        );
        self.device.synchronize()?;
        state.tokens.extend_from_slice(tokens);
        Ok(())
    }

    pub fn greedy(&self, state: &Snapshot) -> Result<u32> {
        Ok(state
            .logits
            .as_ref()
            .context("no logits")?
            .argmax(D::Minus1)?
            .to_scalar::<u32>()?)
    }

    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let text = self
            .tokenizer
            .decode(tokens, true)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;
        Ok(text.trim_end_matches('\u{fffd}').to_string())
    }

    pub fn probe(&self, tokens: &[u32], chunk: usize) -> Result<Value> {
        let mut s = self.fresh();
        for block in tokens.chunks(chunk.max(1)) {
            self.forward(&mut s, block)?;
        }
        let logits = s
            .logits
            .as_ref()
            .context("empty probe input")?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        Ok(
            json!({"backend":if self.device.is_cuda(){"cuda"}else{"cpu"},"dtype":"f32","input_tokens":tokens,"chunk":chunk,"greedy_token":self.greedy(&s)?,"logits":logits}),
        )
    }
}

pub fn render_messages(
    tokenizer: &Tokenizer,
    template: &str,
    messages: &[Value],
    generation: bool,
) -> Result<Vec<u32>> {
    if messages.is_empty() {
        bail!("input must contain a message");
    }
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |message: String| -> std::result::Result<String, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                message,
            ))
        },
    );
    env.add_template("chat", template)?;
    let text = env.get_template("chat")?.render(context! {
        messages => messages, add_generation_prompt => generation,
        enable_thinking => false, tools => Value::Null
    })?;
    Ok(tokenizer
        .encode(text, false)
        .map_err(|e| anyhow::anyhow!(e.to_string()))?
        .get_ids()
        .to_vec())
}

pub fn normalize_items(value: &Value) -> Result<Vec<Value>> {
    if value.is_null() {
        return Ok(vec![]);
    }
    if let Some(s) = value.as_str() {
        return Ok(vec![json!({"role":"user","content":s})]);
    }
    let items = value
        .as_array()
        .context("input must be a string or message array")?;
    items
        .iter()
        .map(|item| {
            if item["type"] == "function_call_output" {
                let id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .context("tool output missing call_id")?;
                let output = item["output"]
                    .as_str()
                    .context("tool output must be text")?;
                return Ok(json!({"role":"tool","content":output,"tool_call_id":id}));
            }
            let role = item["role"].as_str().context("message role missing")?;
            if !["system", "user", "assistant", "tool"].contains(&role) {
                bail!("unsupported message role");
            }
            let content = item["content"]
                .as_str()
                .context("only plain text message content is implemented")?;
            Ok(json!({"role":role,"content":content}))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tool_output_is_normalized_without_executing_it() {
        let v =
            normalize_items(&json!([{"type":"function_call_output","call_id":"x","output":"ok"}]))
                .unwrap();
        assert_eq!(v[0]["role"], "tool");
        assert_eq!(v[0]["tool_call_id"], "x");
    }
    #[test]
    fn multimodal_input_is_explicitly_rejected() {
        assert!(normalize_items(&json!([{"role":"user","content":[{"type":"image"}]}])).is_err());
    }
}
