import unittest
from cache_policy import plan_reuse


class ReusePolicyTests(unittest.TestCase):
    def test_document_edit_invalidates_suffix(self):
        old=list(range(160)); new=old.copy(); new[79]=-1
        r=plan_reuse(old,new,'v1','v1')
        self.assertEqual((r['lcp_tokens'],r['reuse_tokens']),(79,64))

    def test_identity_mismatch_even_identical_tokens(self):
        self.assertEqual(plan_reuse(list(range(128)),list(range(128)),
            'model-a:scope-a','model-a:scope-b')['reuse_tokens'],0)

    def test_identical_prompt_keeps_tail_to_compute_logits(self):
        self.assertEqual(plan_reuse(list(range(128)),list(range(128)),
            'a','a')['reuse_tokens'],96)

    def test_shorter_new_prompt(self):
        self.assertEqual(plan_reuse(list(range(160)),list(range(64)),
            'a','a')['reuse_tokens'],32)

    def test_small_hit_bypass(self):
        old=list(range(160)); new=old.copy(); new[79]=-1
        r=plan_reuse(old,new,'a','a',min_reuse_tokens=128)
        self.assertEqual((r['reuse_tokens'],r['reason']),(0,'below_minimum_reuse'))

    def test_no_prefix_and_invalid_inputs(self):
        self.assertEqual(plan_reuse([1]*100,[2]*100,'a','a')['reuse_tokens'],0)
        with self.assertRaises(ValueError): plan_reuse([],[],'a','a')
        with self.assertRaises(ValueError): plan_reuse([1],[1],'a','a',0)


if __name__=='__main__': unittest.main()
