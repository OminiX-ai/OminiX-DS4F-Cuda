use oasp_sdk::*;
use serde_json::{json,Value};
use std::{time::Duration,path::PathBuf};

#[tokio::main]
async fn main() -> std::result::Result<(),Box<dyn std::error::Error>> {
    let root=PathBuf::from(std::env::var("OASP_PROJECT_ROOT")?);
    let auth:Value=serde_json::from_slice(&std::fs::read(root.join("configs/auth-dev.json"))?)?;
    let token=auth[0]["token"].as_str().unwrap().to_string();
    let mut checks=vec![];
    for (transport,url,key) in [("ws","http://127.0.0.1:18193".to_string(),Some(token.clone())),("uds",format!("unix://{}",root.join(".cache/oasp.sock").display()),None)] {
        let client=OaspClient::connect_with_timeout(OaspEndpoint::parse(&url,key)?,HelloParams::default(),Duration::from_secs(20)).await?;
        let state=client.engine_state().await?;
        let fork=client.ctx_fork(CtxForkParams {items:Some(vec![json!({"role":"user","content":"Remember CODE=BLUE"})]),..Default::default()}).await?;
        let inspected=client.ctx_inspect(&fork.ctx_id).await?;
        assert!(inspected.token_count>0 && fork.cached_tokens>0);
        let mut task=client.task_submit(TaskSubmitParams {ctx_id:Some(fork.ctx_id.clone()),delta:Some(json!("What is the code?")),generation:Some(GenerationParams{max_output_tokens:Some(16),..Default::default()}),..Default::default()}).await?;
        let completed=tokio::time::timeout(Duration::from_secs(20),task.events.wait_terminal()).await??;
        assert_eq!(completed.event_type,"task.completed");
        if let Some(cid)=&completed.output_ctx_id {client.ctx_drop(cid,false).await?;}
        let mut cancelled=client.task_submit(TaskSubmitParams {delta:Some(json!("Explain systems. ".repeat(200))),generation:Some(GenerationParams{max_output_tokens:Some(128),..Default::default()}),..Default::default()}).await?;
        let reprio=client.task_reprioritize(TaskReprioritizeParams {task_id:cancelled.task_id().to_string(),class:None,priority:Some(20)}).await?;
        client.task_cancel(cancelled.task_id(),Some("sdk regression")).await?;
        let terminal=tokio::time::timeout(Duration::from_secs(20),cancelled.events.wait_terminal()).await??;
        assert_eq!(terminal.event_type,"task.cancelled");
        client.ctx_drop(&fork.ctx_id,false).await?;
        checks.push(json!({"transport":transport,"status":"pass","handshake":client.hello(),"engine_state":state,"completed":completed,"reprioritized":reprio,"cancelled_before_first_token":terminal}));
        client.close();
    }
    println!("{}",serde_json::to_string_pretty(&json!({"sdk_commit":"19a4a8864f46f7463e1cd05faa6b1dee60dc2110","tests":checks}))?);
    Ok(())
}
