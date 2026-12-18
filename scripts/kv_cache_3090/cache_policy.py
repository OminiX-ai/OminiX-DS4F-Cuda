"""Conservative reuse plan for a fixed causal full-attention cache.

Caller must bind cache_identity to model/tokenizer/adapter/cache format/position
semantics and isolation scope. This is a probe policy, not a production router.
"""


def plan_reuse(old_tokens, new_tokens, old_identity, new_identity, block_size=32, min_reuse_tokens=0):
    if block_size < 1 or not new_tokens or min_reuse_tokens < 0:
        raise ValueError('block_size must be positive and new prompt nonempty')
    if old_identity != new_identity:
        return {'reuse_tokens': 0, 'lcp_tokens': 0, 'reason': 'identity_mismatch'}
    lcp = 0
    for left, right in zip(old_tokens, new_tokens):
        if left != right:
            break
        lcp += 1
    # Always compute at least one new position to obtain next-token logits.
    reuse = (min(lcp, len(new_tokens)-1) // block_size) * block_size
    if 0 < reuse < min_reuse_tokens:
        return {'reuse_tokens':0,'lcp_tokens':lcp,'reason':'below_minimum_reuse'}
    return {'reuse_tokens': reuse, 'lcp_tokens': lcp,
            'reason': 'exact_prefix' if reuse else 'no_complete_prefix_block'}
