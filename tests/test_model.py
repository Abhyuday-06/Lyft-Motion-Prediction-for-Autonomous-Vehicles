import copy
import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from model import LyftMultiModel, pytorch_neg_multi_log_likelihood_batch  # noqa: E402

BASE_CFG = {
    "model_params": {
        "model_architecture": "resnet18",
        "history_num_frames": 10,
        "future_num_frames": 50,
    }
}


def fused_cfg():
    cfg = copy.deepcopy(BASE_CFG)
    cfg["model_params"]["vector_history"] = True
    return cfg


class ModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(2, 25, 64, 64)

    def test_baseline_keys_and_shapes(self):
        model = LyftMultiModel(BASE_CFG, pretrained=False).eval()
        keys = model.state_dict().keys()
        self.assertIn("backbone.fc.weight", keys)
        self.assertFalse(any(k.startswith("history_mlp") for k in keys))
        self.assertFalse(model.uses_history)
        pred, conf = model(self.x)
        self.assertEqual(tuple(pred.shape), (2, 3, 50, 2))
        self.assertEqual(tuple(conf.shape), (2, 3))

    def test_fused_forward(self):
        model = LyftMultiModel(fused_cfg(), pretrained=False).eval()
        self.assertTrue(model.uses_history)
        pred, conf = model(self.x, torch.rand(2, 47))
        self.assertEqual(tuple(pred.shape), (2, 3, 50, 2))
        self.assertEqual(tuple(conf.shape), (2, 3))
        self.assertTrue(torch.allclose(conf.sum(dim=1), torch.ones(2), atol=1e-6))

    def test_fused_requires_history(self):
        model = LyftMultiModel(fused_cfg(), pretrained=False).eval()
        with self.assertRaises(ValueError):
            model(self.x)

    def test_loss_matches_l5kit(self):
        from l5kit.evaluation.metrics import neg_multi_log_likelihood

        rng = np.random.default_rng(0)
        b, m, t = 8, 3, 50
        gt = rng.normal(size=(b, t, 2))
        pred = gt[:, None] + rng.normal(scale=0.5, size=(b, m, t, 2))
        conf = rng.dirichlet(np.ones(m), size=b)
        avails = (rng.uniform(size=(b, t)) > 0.2).astype(np.float64)
        want = np.mean([neg_multi_log_likelihood(gt[i], pred[i], conf[i], avails[i]) for i in range(b)])
        got = pytorch_neg_multi_log_likelihood_batch(
            torch.from_numpy(gt), torch.from_numpy(pred), torch.from_numpy(conf), torch.from_numpy(avails)
        ).item()
        np.testing.assert_allclose(got, want, rtol=1e-4)

    @unittest.skipUnless(os.environ.get("LYFT_BASELINE_CKPT"), "set LYFT_BASELINE_CKPT to a baseline .pt")
    def test_baseline_checkpoint_loads_strict(self):
        ck = torch.load(os.environ["LYFT_BASELINE_CKPT"], map_location="cpu", weights_only=False)
        model = LyftMultiModel(ck["cfg"], pretrained=False)
        model.load_state_dict(ck["model"], strict=True)
        self.assertFalse(model.uses_history)


if __name__ == "__main__":
    unittest.main()
