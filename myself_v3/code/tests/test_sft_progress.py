import unittest

from progress_console import progress
from selector_sft import PairMonitor


class ProgressTests(unittest.TestCase):
    def test_progress_filter(self):
        raw = ["[2026] [INFO] Setting ds_accelerator to cuda (auto detect)",
               "Sliding Window Attention is enabled but not implemented for sdpa"] * 8
        raw += ["[sft] epoch=4/15", "[rank1]: RuntimeError: OOM", "[rank2]: RuntimeError: OOM",
                "[val] epoch=3 F1=40.75"]
        self.assertEqual(list(progress(raw)), ["[sft] epoch=4/15", "[error] RuntimeError: OOM",
                                               "[val] epoch=3 F1=40.75"])

    def test_strict_pair_metric_and_ties(self):
        m = PairMonitor()
        for epoch in range(7):
            save = m.update(dict(epoch=epoch, both_correct=.6 if epoch else .9,
                                 accuracy=.75, val_loss=1-epoch/20))
            self.assertEqual(save, epoch > 0)
            self.assertEqual(m.stop, epoch == 6)
        self.assertEqual(m.stale, 5)
        self.assertEqual(m.best[1]["epoch"], 6)

    def test_strict_improvement_resets_patience(self):
        m = PairMonitor()
        for epoch, pairs in enumerate([0, 7, 6, 6, 7, 7, 8, 7, 7, 7, 7, 7]):
            m.update(dict(epoch=epoch, both_correct=pairs/42, accuracy=.5, val_loss=1))
            self.assertEqual(m.stop, epoch == 11)
        self.assertEqual(m.best[1]["epoch"], 6)

    def test_improving_all_fifteen(self):
        m = PairMonitor()
        for epoch in range(1, 16):
            m.update(dict(epoch=epoch, both_correct=epoch/42, accuracy=.8, val_loss=.3))
            self.assertFalse(m.stop)
        self.assertEqual(m.best[1]["epoch"], 15)
