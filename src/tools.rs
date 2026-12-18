//! Validate function declarations and reassemble OpenAI streaming fragments by index.
//! Only the client executes a tool, after receiving a validated terminal event.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

pub fn declarations(raw: &Value) -> Result<Vec<Value>> {
    if raw.is_null() {
        return Ok(Vec::new());
    }
    let mut names = HashSet::new();
    raw.as_array()
        .context("tools must be an array")?
        .iter()
        .map(|tool| {
            ensure!(
                tool["type"] == "function",
                "only function tools are supported"
            );
            let mut func = if tool["function"].is_object() {
                tool["function"].clone()
            } else {
                let mut x = tool.clone();
                x.as_object_mut().unwrap().remove("type");
                x
            };
            let name = func["name"].as_str().context("missing tool name")?;
            ensure!(
                !name.is_empty() && names.insert(name.to_owned()),
                "empty or duplicate tool name"
            );
            if func["parameters"].is_null() {
                func["parameters"] = json!({"type":"object","properties":{}});
            }
            ensure!(func["parameters"].is_object(), "invalid tool parameters");
            Ok(json!({"type":"function","function":func}))
        })
        .collect()
}

#[derive(Default)]
pub struct Calls(BTreeMap<u64, (String, String, String)>);

impl Calls {
    pub fn push(&mut self, items: &Value) -> Result<()> {
        for item in items.as_array().context("invalid tool_calls delta")? {
            let i = item["index"].as_u64().context("missing tool index")?;
            ensure!(i < 128, "too many tool calls");
            let (id, name, args) = self.0.entry(i).or_default();
            if let Some(v) = item["id"].as_str().filter(|s| !s.is_empty()) {
                ensure!(id.is_empty() || id == v, "conflicting tool id");
                *id = v.to_owned();
            }
            if let Some(n) = item["function"]["name"].as_str() {
                name.push_str(n);
            }
            if let Some(a) = item["function"]["arguments"].as_str() {
                args.push_str(a);
            }
            ensure!(args.len() <= 1_048_576, "oversized tool arguments");
        }
        Ok(())
    }
    pub fn finish(self, tools: &[Value], reason: &str) -> Result<Vec<Value>> {
        ensure!(
            (reason == "tool_calls") != self.0.is_empty(),
            "incomplete tool call"
        );
        let mut ids = HashSet::new();
        self.0
            .into_iter()
            .enumerate()
            .map(|(pos, (idx, (id, name, args)))| {
                ensure!(
                    idx == pos as u64 && !id.is_empty() && ids.insert(id.clone()),
                    "invalid call id or index"
                );
                ensure!(
                    tools.iter().any(|v| v["function"]["name"] == name),
                    "undeclared function"
                );
                ensure!(
                    serde_json::from_str::<Value>(&args)?.is_object(),
                    "arguments must be a JSON object"
                );
                Ok(json!({"id":id,"type":"function","function":{"name":name,"arguments":args}}))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interleaved_calls() -> Result<()> {
        let tools = declarations(&json!([{"type":"function","name":"read"}]))?;
        let mut c = Calls::default();
        c.push(
            &json!([{"index":1,"id":"b","function":{"name":"read","arguments":"{"}},
                       {"index":0,"id":"a","function":{"name":"read","arguments":"{}"}}]),
        )?;
        c.push(&json!([{"index":1,"function":{"arguments":"}"}}]))?;
        let calls = c.finish(&tools, "tool_calls")?;
        assert_eq!(calls[0]["id"], "a");
        assert_eq!(calls[1]["function"]["arguments"], "{}");
        Ok(())
    }
    #[test]
    fn rejects_incomplete_and_undeclared() {
        for (name, args) in [("other", "{}"), ("read", "{")] {
            let mut c = Calls::default();
            c.push(&json!([{"index":0,"id":"a","function":{"name":name,"arguments":args}}]))
                .unwrap();
            assert!(c
                .finish(
                    &declarations(&json!([{"type":"function","name":"read"}])).unwrap(),
                    "tool_calls"
                )
                .is_err());
        }
    }
}
