//! Exercise logical contexts and text generation on either transport.
use oasp_sdk::*;
use serde_json::json;
use std::{env, time::Duration};
#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let endpoint = env::var("OASP_LIVE_URL")?;
    let key = env::var("OASP_LIVE_KEY").ok();
    let client = OaspClient::connect_with_timeout(
        OaspEndpoint::parse(&endpoint, key)?,
        HelloParams::default(),
        Duration::from_secs(15),
    )
    .await?;
    let state = client.engine_state().await?;
    assert_eq!(state.replicas[0].id, "sglang");
    let ctx = client
        .ctx_fork(CtxForkParams {
            items: Some(vec![json!({"role":"system","content":"Answer briefly."})]),
            ..Default::default()
        })
        .await?;
    assert_eq!(ctx.cached_tokens, 0);
    assert!(client.ctx_inspect(&ctx.ctx_id).await?.token_count > 0);
    let mut task = client
        .task_submit(TaskSubmitParams {
            ctx_id: Some(ctx.ctx_id.clone()),
            delta: Some(json!("What is two plus two?")),
            generation: Some(GenerationParams {
                max_output_tokens: Some(16),
                ..Default::default()
            }),
            ..Default::default()
        })
        .await?;
    let event =
        tokio::time::timeout(Duration::from_secs(90), task.events.wait_terminal()).await??;
    assert_eq!(event.event_type, "task.completed");
    assert!(event.usage.unwrap().output_tokens > 0);
    let child = event.output_ctx_id.unwrap();
    let dropped = client.ctx_drop(&ctx.ctx_id, true).await?;
    assert!(dropped.dropped_ids.contains(&child));
    client.close();
    println!("OASP SDK logical fork, stream and cascade passed");
    Ok(())
}
