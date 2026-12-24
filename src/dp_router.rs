//! Dynamic Fits-First multi-DP-rank router for SGLang backends.
//!
//! Aligns OminiX-DS4F-Cuda OASP routing with `OminiX-DS4F-Ascend`'s `select_target_dp`:
//! - Never locks all contexts/agents of a tenant (`principal`) onto a single GPU rank.
//! - Spreads cold root contexts across all active DP ranks via least-loaded + max-free-KV +
//!   atomic round-robin tie-breaking.
//! - Keeps warm child continuations sticky on `home_dp_rank` only when the replica has enough
//!   free/evictable KV headroom (`fits`) and is not severely overloaded; otherwise migrates
//!   dynamically (preferring same-NUMA peers on 8-GPU dual-socket nodes).

use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct DpReplicaSnapshot {
    pub dp_idx: usize,
    pub running: usize,
    pub waiting: usize,
    pub pinned_contexts: u64,
    pub pinned_tokens: u64,
    pub max_pinned_tokens: u64,
    pub free_kv_tokens: u64,
    pub total_kv_tokens: u64,
}

struct SnapshotState {
    replicas: Vec<DpReplicaSnapshot>,
    updated_at: Option<Instant>,
}

pub struct DpRouter {
    dp_size: usize,
    state: Mutex<SnapshotState>,
    inflight: Vec<AtomicUsize>,
    rr: AtomicUsize,
    refresh_ttl: Duration,
    refresh_guard: tokio::sync::Mutex<()>,
}

pub struct DpLease {
    router: Arc<DpRouter>,
    dp_rank: usize,
}

impl DpLease {
    #[allow(dead_code)]
    pub fn dp_rank(&self) -> usize {
        self.dp_rank
    }
}

impl Drop for DpLease {
    fn drop(&mut self) {
        if let Some(slot) = self.router.inflight.get(self.dp_rank) {
            slot.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl DpRouter {
    pub fn new(dp_size: usize) -> Arc<Self> {
        let dp_size = dp_size.max(1);
        let replicas = (0..dp_size)
            .map(|dp_idx| DpReplicaSnapshot {
                dp_idx,
                ..DpReplicaSnapshot::default()
            })
            .collect();
        let inflight = (0..dp_size).map(|_| AtomicUsize::new(0)).collect();
        Arc::new(Self {
            dp_size,
            state: Mutex::new(SnapshotState {
                replicas,
                updated_at: None,
            }),
            inflight,
            rr: AtomicUsize::new(0),
            refresh_ttl: Duration::from_millis(150),
            refresh_guard: tokio::sync::Mutex::new(()),
        })
    }

    pub fn dp_size(&self) -> usize {
        self.dp_size
    }

    pub fn needs_refresh(&self) -> bool {
        if self.dp_size <= 1 {
            return false;
        }
        let st = self.state.lock().unwrap();
        st.updated_at
            .is_none_or(|ts| ts.elapsed() >= self.refresh_ttl)
    }

    pub fn try_begin_refresh(&self) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        if !self.needs_refresh() {
            return None;
        }
        self.refresh_guard.try_lock().ok()
    }

    pub fn update_snapshots(&self, incoming: Vec<DpReplicaSnapshot>) {
        let mut st = self.state.lock().unwrap();
        for snap in incoming {
            let idx = snap.dp_idx;
            if idx < self.dp_size {
                st.replicas[idx] = snap;
            }
        }
        st.updated_at = Some(Instant::now());
    }

    /// Select target DP rank using Fits-First + sticky affinity + load balancing.
    pub fn select_target_dp(
        &self,
        preferred_dp: Option<usize>,
        need_tokens: usize,
        cached_prefix_tokens: usize,
    ) -> usize {
        if self.dp_size <= 1 {
            return 0;
        }
        let replicas = self.state.lock().unwrap().replicas.clone();
        let loads: Vec<usize> = (0..self.dp_size)
            .map(|d| {
                let s = &replicas[d];
                let local = self.inflight[d].load(Ordering::Relaxed);
                // Avoid double-counting gateway-admitted requests already reported in SGLang's
                // running counter; take max(running, local_inflight) + waiting.
                s.running.max(local).saturating_add(s.waiting)
            })
            .collect();
        let min_load = loads.iter().copied().min().unwrap_or(0);

        let fits = |d: usize| -> bool {
            let s = &replicas[d];
            if s.total_kv_tokens == 0 {
                return true;
            }
            let delta = if preferred_dp == Some(d) {
                need_tokens.saturating_sub(cached_prefix_tokens)
            } else {
                need_tokens
            };
            s.free_kv_tokens >= delta as u64
        };

        if let Some(p) = preferred_dp.filter(|&p| p < self.dp_size) {
            // Fits-First strict affinity for long warm agent histories (>=16K cached tokens):
            // re-prefilling 16K-64K tokens on another DP rank costs 1.5-5s and triggers
            // ping-pong thrashing under transient burst skew, so stay sticky whenever KV fits.
            let sticky_slack = if cached_prefix_tokens >= 16_384 {
                usize::MAX / 4
            } else if cached_prefix_tokens >= 4_096 {
                if self.dp_size <= 2 { 64 } else { 8 }
            } else if cached_prefix_tokens >= 512 {
                4
            } else {
                2
            };
            if fits(p) && loads[p] <= min_load.saturating_add(sticky_slack) {
                return p;
            }
            let any_fits = (0..self.dp_size).any(fits);
            let start = self.rr.fetch_add(1, Ordering::Relaxed) % self.dp_size;
            let mut best = p;
            let mut best_key = (usize::MAX, 1u8, 0u64, usize::MAX);
            for offset in 0..self.dp_size {
                let d = (start + offset) % self.dp_size;
                if any_fits && !fits(d) {
                    continue;
                }
                let same_numa_penalty = if self.dp_size == 8 && (d / 4 == p / 4) {
                    0u8
                } else {
                    1u8
                };
                // Minimize (load, numa_penalty, -free_bucket, offset)
                let free_bucket = replicas[d].free_kv_tokens / 8192;
                let key = (
                    loads[d],
                    same_numa_penalty,
                    u64::MAX - free_bucket,
                    offset,
                );
                if key < best_key {
                    best_key = key;
                    best = d;
                }
            }
            return best;
        }

        // Cold root request: spread dynamically across all DP ranks (never pin one principal to card 0).
        let any_fits = (0..self.dp_size).any(fits);
        let start = self.rr.fetch_add(1, Ordering::Relaxed) % self.dp_size;
        let mut best = start;
        let mut best_key = (usize::MAX, u64::MAX, usize::MAX);
        for offset in 0..self.dp_size {
            let d = (start + offset) % self.dp_size;
            if any_fits && !fits(d) {
                continue;
            }
            // Bucket free KV at 8K-token granularity so equally healthy GPUs strictly round-robin.
            let free_bucket = replicas[d].free_kv_tokens / 8192;
            let key = (loads[d], u64::MAX - free_bucket, offset);
            if key < best_key {
                best_key = key;
                best = d;
            }
        }
        best
    }

    pub fn acquire_lease(self: &Arc<Self>, dp_rank: usize) -> DpLease {
        let dp_rank = dp_rank.min(self.dp_size.saturating_sub(1));
        self.inflight[dp_rank].fetch_add(1, Ordering::Relaxed);
        DpLease {
            router: Arc::clone(self),
            dp_rank,
        }
    }

    pub fn telemetry_replicas(
        &self,
        model_id: &str,
        max_slots: usize,
        stored_contexts: usize,
        reused_tokens: u64,
        cancellations: u64,
    ) -> Vec<Value> {
        let replicas = self.state.lock().unwrap().replicas.clone();
        let per_replica_slots = (max_slots / self.dp_size.max(1)).max(1);
        (0..self.dp_size)
            .map(|d| {
                let s = &replicas[d];
                let local = self.inflight[d].load(Ordering::Relaxed);
                let active = s.running.max(local);
                json!({
                    "id": format!("sglang-dp{d}"),
                    "dp_idx": d,
                    "models": [model_id],
                    "active_slots": active,
                    "waiting_count": s.waiting,
                    "max_slots": per_replica_slots,
                    "stored_contexts": if d == 0 { stored_contexts } else { 0 },
                    "overload": active >= per_replica_slots,
                    "kv_occupancy": {
                        "pinned_contexts": s.pinned_contexts,
                        "pinned_tokens": s.pinned_tokens,
                        "max_pinned_tokens": s.max_pinned_tokens,
                        "free_kv_tokens": s.free_kv_tokens,
                        "total_kv_tokens": s.total_kv_tokens,
                    },
                    "counters": {
                        "cancellations_total": if d == 0 { cancellations } else { 0 },
                        "reused_tokens_total": if d == 0 { reused_tokens } else { 0 },
                    }
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn uniform_snaps(dp_size: usize, total_kv: u64, free_kv: u64) -> Vec<DpReplicaSnapshot> {
        (0..dp_size)
            .map(|dp_idx| DpReplicaSnapshot {
                dp_idx,
                total_kv_tokens: total_kv,
                free_kv_tokens: free_kv,
                ..DpReplicaSnapshot::default()
            })
            .collect()
    }

    #[test]
    fn cold_burst_spreads_across_all_dp8_ranks() {
        let router = DpRouter::new(8);
        router.update_snapshots(uniform_snaps(8, 33_000_000, 33_000_000));
        let mut leases = Vec::new();
        let mut seen = HashSet::new();
        for _ in 0..8 {
            let dp = router.select_target_dp(None, 30_000, 0);
            leases.push(router.acquire_lease(dp));
            seen.insert(dp);
        }
        assert_eq!(seen.len(), 8, "8 cold agents must span all 8 DP ranks");
    }

    #[test]
    fn warm_continuation_stays_sticky_when_fits_and_balanced() {
        let router = DpRouter::new(8);
        let mut snaps = uniform_snaps(8, 100_000, 90_000);
        snaps[3].running = 2;
        router.update_snapshots(snaps);
        let dp = router.select_target_dp(Some(3), 30_000, 28_000);
        assert_eq!(dp, 3);
    }

    #[test]
    fn fits_first_migrates_when_preferred_rank_kv_full() {
        let router = DpRouter::new(2);
        let mut snaps = uniform_snaps(2, 80_000, 75_000);
        snaps[0].free_kv_tokens = 2_000;
        snaps[1].free_kv_tokens = 60_000;
        router.update_snapshots(snaps);
        let dp = router.select_target_dp(Some(0), 25_000, 5_000);
        assert_eq!(dp, 1, "must migrate off DP0 when delta (20k) exceeds DP0 free KV (2k)");
    }

    #[test]
    fn overload_migrates_to_same_numa_peer_first() {
        let router = DpRouter::new(8);
        let mut snaps = uniform_snaps(8, 100_000, 90_000);
        snaps[1].running = 10;
        for d in 0..8 {
            if d != 1 && d != 2 {
                snaps[d].running = 1;
            }
        }
        // DP2 (same NUMA 0..3 as DP1) and DP6 (remote NUMA 4..7) both have load 0
        snaps[2].running = 0;
        snaps[6].running = 0;
        router.update_snapshots(snaps);
        let dp = router.select_target_dp(Some(1), 10_000, 8_000);
        assert_eq!(dp, 2, "must prefer same-NUMA peer DP2 over cross-NUMA DP6");
    }

    #[test]
    fn dp2_topology_balances_evenly() {
        let router = DpRouter::new(2);
        router.update_snapshots(uniform_snaps(2, 160_000, 160_000));
        let mut counts = [0usize; 2];
        let mut leases = Vec::new();
        for _ in 0..8 {
            let dp = router.select_target_dp(None, 30_000, 0);
            counts[dp] += 1;
            leases.push(router.acquire_lease(dp));
        }
        assert_eq!(counts, [4, 4]);
    }

    #[test]
    fn long_warm_prefix_stays_sticky_under_high_concurrency_skew() {
        let router = DpRouter::new(2);
        let mut snaps = uniform_snaps(2, 3_700_000, 1_500_000);
        snaps[0].running = 22;
        snaps[1].running = 16;
        router.update_snapshots(snaps);
        let mut leases = Vec::new();
        for _ in 0..22 {
            leases.push(router.acquire_lease(0));
        }
        for _ in 0..16 {
            leases.push(router.acquire_lease(1));
        }
        // 30K warm prefix on DP0 with transient +6 load skew must NOT migrate and thrash KV cache
        let dp = router.select_target_dp(Some(0), 32_000, 30_000);
        assert_eq!(dp, 0, "30K warm continuation must stay sticky on DP0");
    }
}
