import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import agent_to_world_offsets, history_vector  # noqa: E402


class HistoryVectorTest(unittest.TestCase):
    def test_shape_and_masking(self):
        rng = np.random.default_rng(0)
        bs, frames = 4, 11
        avail = np.ones((bs, frames), dtype=np.float32)
        avail[1, 5:] = 0.0
        batch = {
            "history_positions": torch.from_numpy(rng.normal(size=(bs, frames, 2)).astype(np.float32)),
            "history_yaws": torch.from_numpy(rng.normal(size=(bs, frames, 1)).astype(np.float32)),
            "history_availabilities": torch.from_numpy(avail),
            "extent": torch.from_numpy(rng.uniform(1, 5, size=(bs, 3)).astype(np.float32)),
        }
        vec = history_vector(batch)
        self.assertEqual(tuple(vec.shape), (bs, 4 * frames + 3))
        self.assertEqual(vec.dtype, torch.float32)
        pos = vec[:, : 2 * frames].reshape(bs, frames, 2)
        yaw = vec[:, 2 * frames : 3 * frames]
        self.assertTrue(torch.all(pos[1, 5:] == 0))
        self.assertTrue(torch.all(yaw[1, 5:] == 0))
        self.assertTrue(torch.allclose(pos[0], batch["history_positions"][0]))
        self.assertTrue(torch.equal(vec[:, 3 * frames : 4 * frames], batch["history_availabilities"]))
        self.assertTrue(torch.equal(vec[:, 4 * frames :], batch["extent"]))


class AgentToWorldOffsetsTest(unittest.TestCase):
    def test_matches_l5kit_ground_truth_formula(self):
        from l5kit.geometry import transform_points

        rng = np.random.default_rng(1)
        n, m, t = 5, 3, 50
        coords = rng.normal(scale=10.0, size=(n, m, t, 2))
        yaws = rng.uniform(-np.pi, np.pi, size=n)
        centroids = rng.uniform(-2000, 2000, size=(n, 2))
        world_from_agent = np.zeros((n, 3, 3))
        for i in range(n):
            c, s = np.cos(yaws[i]), np.sin(yaws[i])
            world_from_agent[i] = [[c, -s, centroids[i, 0]], [s, c, centroids[i, 1]], [0, 0, 1]]
        got = agent_to_world_offsets(coords, world_from_agent)
        for i in range(n):
            for j in range(m):
                want = transform_points(coords[i, j], world_from_agent[i]) - centroids[i]
                np.testing.assert_allclose(got[i, j], want, atol=1e-4)


class ChoppedAgentIndicesTest(unittest.TestCase):
    def test_picks_offset_frame_and_skips_short_scenes(self):
        from evaluate import chopped_agent_indices

        # 3 scenes: frames [0,5), [5,7), [7,12); frame f holds agents [2f, 2f+2).
        scenes = np.array([[0, 5], [5, 7], [7, 12]])
        frames = np.array([[2 * f, 2 * f + 2] for f in range(12)])
        got = chopped_agent_indices(scenes, frames, frame_offset=3)
        # scene 0 -> frame 3 -> agents 6,7; scene 1 too short; scene 2 -> frame 10 -> 20,21
        np.testing.assert_array_equal(got, [6, 7, 20, 21])
        self.assertEqual(got.dtype, np.int64)
        self.assertEqual(len(chopped_agent_indices(scenes, frames, frame_offset=5)), 0)


if __name__ == "__main__":
    unittest.main()
