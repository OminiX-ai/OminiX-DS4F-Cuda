mod backend;
mod dp_router;
mod runtime;
mod sglang;
mod tools;
mod transport;
use clap::Parser;
use runtime::{Runtime, Settings};
use std::{net::SocketAddr, path::PathBuf};

#[derive(Parser)]
struct Args {
    /// Native Qwen3 weights. Mutually exclusive with the SGLang server.
    #[arg(
        long,
        required_unless_present = "sglang_url",
        conflicts_with = "sglang_url"
    )]
    model_dir: Option<PathBuf>,
    /// Local SGLang HTTP origin, e.g. http://127.0.0.1:31010
    #[arg(long, conflicts_with_all = ["cpu", "probe_input", "probe_output"])]
    sglang_url: Option<String>,
    #[arg(long)]
    model_id: Option<String>,
    #[arg(long, default_value = "127.0.0.1:18193")]
    listen: SocketAddr,
    #[arg(long)]
    auth_config: Option<PathBuf>,
    #[arg(long)]
    uds: Option<PathBuf>,
    #[arg(long, default_value_t = 128)]
    chunk: usize,
    #[arg(long, default_value_t = 2)]
    slots: usize,
    #[arg(long)]
    context_limit: Option<usize>,
    #[arg(long, default_value_t = 8192)]
    cache_limit: usize,
    #[arg(long, default_value_t = 2048)]
    replay_capacity: usize,
    #[arg(long, default_value_t = 300000)]
    replay_ttl_ms: u64,
    #[arg(long, default_value_t = 900000)]
    idem_ttl_ms: u64,
    #[arg(long, default_value_t = 10000)]
    starvation_ms: u64,
    /// Maximum concurrent in-flight OASP tasks (default: 512 in SGLang remote mode, 32 local).
    #[arg(long)]
    max_inflight: Option<usize>,
    #[arg(long)]
    cpu: bool,
    #[arg(long)]
    probe_input: Option<PathBuf>,
    #[arg(long)]
    probe_output: Option<PathBuf>,
}
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(
        args.chunk > 0 && args.slots > 0 && args.slots <= 4 && args.replay_capacity > 0,
        "invalid execution limits"
    );
    let remote = args.sglang_url.is_some();
    let model_id = args.model_id.unwrap_or_else(|| {
        if remote {
            "deepseek-ai/DeepSeek-V4.1-Flash-1214".into()
        } else {
            "Qwen3-0.6B".into()
        }
    });
    let model_dir = args.model_dir.unwrap_or_default();
    if let Some(input) = args.probe_input {
        let tokens: Vec<u32> = serde_json::from_slice(&std::fs::read(input)?)?;
        let backend = backend::Backend::load(&model_dir, model_id, !args.cpu)?;
        let result = backend.probe(&tokens, args.chunk)?;
        let path = args
            .probe_output
            .ok_or_else(|| anyhow::anyhow!("--probe-output required"))?;
        std::fs::write(path, serde_json::to_vec(&result)?)?;
        return Ok(());
    }
    anyhow::ensure!(
        args.listen.ip().is_loopback(),
        "local/private development only: use a loopback listener"
    );
    let cfg = Settings {
        model_dir,
        model_id,
        cuda: !remote && !args.cpu,
        chunk: args.chunk,
        slots: args.slots,
        context_limit: args
            .context_limit
            .unwrap_or(if remote { 262144 } else { 2048 }),
        cache_limit: args.cache_limit,
        replay_capacity: args.replay_capacity,
        replay_ttl_ms: args.replay_ttl_ms,
        idem_ttl_ms: args.idem_ttl_ms,
        starvation_ms: args.starvation_ms,
        max_inflight: args.max_inflight.unwrap_or(if remote { 512 } else { 32 }),
    };
    anyhow::ensure!(cfg.context_limit > 0, "context limit must be positive");
    let rt = match args.sglang_url {
        Some(url) => Runtime::connect(cfg, &url).await?,
        None => Runtime::start(cfg)?,
    };
    let auth = args
        .auth_config
        .ok_or_else(|| anyhow::anyhow!("--auth-config is required"))?;
    let app = transport::App::new(rt.clone(), &auth)?;
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    let (uds_task, _guard) = if let Some(path) = args.uds {
        let (socket, guard) = transport::bind_uds(path)?;
        let handle = rt.clone();
        let task = tokio::spawn(async move {
            if let Err(e) = transport::uds_listener(socket, handle).await {
                eprintln!("UDS listener failed: {e:#}");
            }
        });
        (Some(task), Some(guard))
    } else {
        (None, None)
    };
    eprintln!(
        "ready {} / backend={} / model={}",
        listener.local_addr()?,
        rt.backend_name(),
        rt.settings.model_id
    );
    use axum::serve::ListenerExt;
    let listener = listener.tap_io(|tcp_stream| {
        let _ = tcp_stream.set_nodelay(true);
    });
    axum::serve(listener, transport::router(app))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    rt.stop();
    if let Some(t) = uds_task {
        t.abort();
    }
    Ok(())
}
