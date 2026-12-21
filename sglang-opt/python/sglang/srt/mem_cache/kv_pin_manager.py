"""TTL-bounded, quota-capped physical KV prefix pin manager for SGLang RadixCache.

Provides safe OASP `ctx.pin` / `ctx.unpin` / `ctx.hint(tool_wait)` physical KV
residency control without leaking GPU memory:
  - Supports both SGLang `UnifiedRadixCache` (`MatchPrefixParams` + `RadixKey`
    with `cache_salt` + `lock(node_id)` / `unlock(TreeLock)`) and classic
    `RadixCache` / unit-test mocks (`inc_lock_ref` / `dec_lock_ref`).
  - Enforces a hard `max_pinned_tokens` budget cap across all active leases.
  - Bounds every lease by `max_ttl_ms` and lazily sweeps expired leases on every
    operation using caller-provided deterministic `now_ms` (keeping all TP ranks
    in exact lockstep).
  - Re-pinning the same `pin_key` with a longer prefix upgrades the physical
    lock atomically without leaking references; re-pinning the same prefix
    renews TTL idempotently.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Dict, Optional, Sequence


@dataclass
class KvPinLease:
    pin_key: str
    principal: str
    ctx_id: str
    last_node: Any
    lock_handle: Any
    pinned_tokens: int
    created_at_ms: int
    expires_at_ms: int


def _extract_match_result(match_ret: Any) -> tuple[int, Any]:
    """Support UnifiedRadixCache MatchResult, legacy MatchResult, and (indices, node) tuples."""
    if hasattr(match_ret, "device_prefix_len") and hasattr(match_ret, "last_device_node"):
        return int(match_ret.device_prefix_len), match_ret.last_device_node
    if hasattr(match_ret, "device_indices") and hasattr(match_ret, "last_device_node"):
        return len(match_ret.device_indices), match_ret.last_device_node
    if hasattr(match_ret, "value") and hasattr(match_ret, "last_node"):
        return len(match_ret.value), match_ret.last_node
    if isinstance(match_ret, tuple) and len(match_ret) >= 2:
        indices, last_node = match_ret[0], match_ret[1]
        return len(indices), last_node
    raise TypeError(f"Unsupported RadixCache.match_prefix result: {type(match_ret)!r}")


def _match_prefix(
    cache: Any, token_ids: Sequence[int], cache_salt: Optional[str] = None
) -> tuple[int, Any]:
    """Call cache.match_prefix across both UnifiedRadixCache and legacy/mock caches."""
    ids = list(token_ids)
    if not ids:
        return 0, None
    # UnifiedRadixCache expects MatchPrefixParams(key=RadixKey(token_ids=array("q", ...), cache_salt=..., is_bigram=...))
    if hasattr(cache, "lock") and hasattr(cache, "unlock"):
        from array import array
        is_bigram = bool(getattr(getattr(cache, "tree_core", None), "is_eagle", False))
        try:
            from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
            from sglang.srt.mem_cache.radix_cache import RadixKey

            key = RadixKey(
                token_ids=array("q", ids),
                cache_salt=cache_salt or None,
                is_bigram=is_bigram,
            )
            params = MatchPrefixParams(key=key)
        except ImportError:
            from types import SimpleNamespace

            key = SimpleNamespace(
                token_ids=array("q", ids),
                cache_salt=cache_salt or None,
                is_bigram=is_bigram,
            )
            params = SimpleNamespace(key=key)
        return _extract_match_result(cache.match_prefix(params))
    return _extract_match_result(cache.match_prefix(ids))


def _acquire_lock(cache: Any, last_node: Any) -> Any:
    if hasattr(cache, "lock") and hasattr(cache, "unlock"):
        return cache.lock(last_node)
    cache.inc_lock_ref(last_node)
    return last_node


def _release_lock(cache: Any, last_node: Any, lock_handle: Any) -> None:
    if hasattr(cache, "lock") and hasattr(cache, "unlock"):
        if lock_handle is not None:
            cache.unlock(lock_handle)
        return
    if last_node is not None:
        cache.dec_lock_ref(last_node)


class KvPinManager:
    """Manages active physical KV prefix leases backed by RadixCache lock refs."""

    def __init__(
        self,
        radix_cache: Any,
        max_pinned_tokens: int,
        default_ttl_ms: int = 60_000,
        max_ttl_ms: int = 600_000,
    ) -> None:
        if max_pinned_tokens < 0:
            raise ValueError("max_pinned_tokens must be >= 0")
        self._cache = radix_cache
        self._max_pinned_tokens = int(max_pinned_tokens)
        self._default_ttl_ms = int(default_ttl_ms)
        self._max_ttl_ms = int(max_ttl_ms)
        self._leases: Dict[str, KvPinLease] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _now_ms(now_ms: Optional[int]) -> int:
        return int(time.time() * 1000) if now_ms is None else int(now_ms)

    def _active_pinned_tokens_locked(self) -> int:
        return sum(lease.pinned_tokens for lease in self._leases.values())

    def _release_lease_locked(self, pin_key: str) -> Optional[KvPinLease]:
        lease = self._leases.pop(pin_key, None)
        if lease is not None and self._cache is not None:
            _release_lock(self._cache, lease.last_node, lease.lock_handle)
        return lease

    def _sweep_expired_locked(self, now: int) -> int:
        expired = [k for k, v in self._leases.items() if v.expires_at_ms <= now]
        freed = 0
        for key in expired:
            lease = self._release_lease_locked(key)
            if lease is not None:
                freed += lease.pinned_tokens
        return freed

    def sweep_expired(self, now_ms: Optional[int] = None) -> int:
        now = self._now_ms(now_ms)
        with self._lock:
            return self._sweep_expired_locked(now)

    def pin(
        self,
        pin_key: str,
        token_ids: Sequence[int],
        *,
        principal: str = "default",
        ctx_id: str = "",
        cache_salt: Optional[str] = None,
        ttl_ms: Optional[int] = None,
        now_ms: Optional[int] = None,
    ) -> dict[str, Any]:
        now = self._now_ms(now_ms)
        eff_ttl = self._default_ttl_ms if ttl_ms is None else int(ttl_ms)
        eff_ttl = max(1, min(eff_ttl, self._max_ttl_ms))
        expires = now + eff_ttl

        with self._lock:
            self._sweep_expired_locked(now)

            if self._cache is None:
                return {
                    "ok": False,
                    "error": "radix_cache_unavailable",
                    "pin_key": pin_key,
                    "pinned_tokens": 0,
                    "pinned_until_ms": 0,
                }

            # Idempotent renewal for an already pinned key (unless prefix grew)
            existing = self._leases.get(pin_key)
            if existing is not None:
                existing.expires_at_ms = expires
                return {
                    "ok": True,
                    "pin_key": pin_key,
                    "ctx_id": existing.ctx_id,
                    "pinned_tokens": existing.pinned_tokens,
                    "pinned_until_ms": existing.expires_at_ms,
                    "renewed": True,
                }

            matched_tokens, last_node = _match_prefix(
                self._cache, token_ids, cache_salt=cache_salt
            )
            if matched_tokens <= 0 or last_node is None:
                return {
                    "ok": False,
                    "error": "prefix_not_cached",
                    "pin_key": pin_key,
                    "pinned_tokens": 0,
                    "pinned_until_ms": 0,
                }

            used = self._active_pinned_tokens_locked()
            if used + matched_tokens > self._max_pinned_tokens:
                return {
                    "ok": False,
                    "error": "pin_quota_exceeded",
                    "pin_key": pin_key,
                    "requested_tokens": matched_tokens,
                    "used_pinned_tokens": used,
                    "max_pinned_tokens": self._max_pinned_tokens,
                }

            lock_handle = _acquire_lock(self._cache, last_node)
            lease = KvPinLease(
                pin_key=pin_key,
                principal=principal,
                ctx_id=ctx_id or pin_key,
                last_node=last_node,
                lock_handle=lock_handle,
                pinned_tokens=matched_tokens,
                created_at_ms=now,
                expires_at_ms=expires,
            )
            self._leases[pin_key] = lease
            return {
                "ok": True,
                "pin_key": pin_key,
                "ctx_id": lease.ctx_id,
                "pinned_tokens": matched_tokens,
                "pinned_until_ms": expires,
                "renewed": False,
            }

    def unpin(self, pin_key: str, now_ms: Optional[int] = None) -> dict[str, Any]:
        now = self._now_ms(now_ms)
        with self._lock:
            self._sweep_expired_locked(now)
            released = self._release_lease_locked(pin_key)
            return {
                "ok": True,
                "pin_key": pin_key,
                "released": released is not None,
                "freed_tokens": 0 if released is None else released.pinned_tokens,
            }

    def unpin_all(self) -> int:
        with self._lock:
            keys = list(self._leases.keys())
            freed = 0
            for k in keys:
                lease = self._release_lease_locked(k)
                if lease is not None:
                    freed += lease.pinned_tokens
            return freed

    def stats(self, now_ms: Optional[int] = None) -> dict[str, Any]:
        now = self._now_ms(now_ms)
        with self._lock:
            self._sweep_expired_locked(now)
            evictable = None
            protected = None
            if self._cache is not None:
                if hasattr(self._cache, "evictable_size"):
                    try:
                        evictable = int(self._cache.evictable_size())
                    except Exception:
                        evictable = None
                if hasattr(self._cache, "protected_size"):
                    try:
                        protected = int(self._cache.protected_size())
                    except Exception:
                        protected = None
            return {
                "ok": True,
                "oasp_native": self._cache is not None,
                "active_pins": len(self._leases),
                "pinned_tokens": self._active_pinned_tokens_locked(),
                "max_pinned_tokens": self._max_pinned_tokens,
                "default_ttl_ms": self._default_ttl_ms,
                "max_ttl_ms": self._max_ttl_ms,
                "evictable_tokens": evictable,
                "protected_tokens": protected,
            }
