"""Weight averaging (`average.py`) and training-health alarms (`health.py`)."""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import average  # noqa: E402
import health  # noqa: E402
from net import MlpNet, save_weights  # noqa: E402

ENC = {"vocab": 9, "f_obj": 3, "n_groups": 2, "f_global": 4, "n_kinds": 5, "f_arg": 2,
       "obj_scale": [1.0] * 3, "global_scale": [1.0] * 4, "arg_scale": [1.0] * 2}


def net(seed: int, encoding=None, **sizes) -> MlpNet:
    torch.manual_seed(seed)
    enc = ENC if encoding is None else {**ENC, "encoding": encoding}
    return MlpNet(enc, emb=4, obj=8, trunk=16, head=8, **sizes)


class AverageTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def export(self, name: str, model: MlpNet) -> Path:
        path = self.root / name
        save_weights(model, str(path))
        return path

    def test_round_trip_is_byte_identical(self):
        for sizes in ({}, {"attn": 1, "heads": 2}):
            path = self.export(f"a{len(sizes)}.bin", net(1, **sizes))
            header, tensors = average.read_weights(path)
            copy = self.root / "copy.bin"
            average.write_weights(copy, header, tensors)
            self.assertEqual(copy.read_bytes(), path.read_bytes())

    def test_mean_matches_torch_state_dicts(self):
        nets = [net(s, attn=1, heads=2) for s in (1, 2, 3)]
        paths = [self.export(f"n{k}.bin", n) for k, n in enumerate(nets)]
        header, mean = average.average(paths)
        self.assertEqual(header[:5], b"MLPW2")
        for name, array in mean:
            expected = torch.stack([n.state_dict()[name].double() for n in nets]).mean(0).float().numpy()
            np.testing.assert_allclose(array, expected, rtol=0, atol=1e-7)

    def test_average_of_copies_is_unchanged(self):
        path = self.export("one.bin", net(4))
        _, before = average.read_weights(path)
        _, mean = average.average([path, path, path])
        for (_, a), (_, b) in zip(before, mean):
            np.testing.assert_array_equal(a, b)

    def test_rejects_mismatched_layouts(self):
        plain = self.export("plain.bin", net(1))
        wider = path = self.root / "wide.bin"
        torch.manual_seed(1)
        save_weights(MlpNet(ENC, emb=4, obj=8, trunk=32, head=8), str(path))
        attended = self.export("attn.bin", net(1, attn=1, heads=2))
        for other in (wider, attended):
            with self.assertRaises(ValueError):
                average.average([plain, other])

    def test_rejects_corrupt_files(self):
        path = self.export("ok.bin", net(1))
        data = path.read_bytes()
        for name, bad in (("magic", b"NOPE!" + data[5:]), ("short", data[:-3]), ("trailing", data + b"\0")):
            target = self.root / f"{name}.bin"
            target.write_bytes(bad)
            with self.assertRaises(ValueError):
                average.read_weights(target)

    def test_current_swa_and_soup_preserve_encoder_and_attention_identity(self):
        for blocks in (0, 1):
            models = [net(seed, encoding="mlp-enc-v2", attn=blocks, heads=2) for seed in (1, 2)]
            paths = [self.export(f"current-{blocks}-{i}.bin", model) for i, model in enumerate(models)]
            header, mean = average.average(paths)
            self.assertEqual(header, b"MLPW3" + struct.pack("<III", 2, blocks, 2 if blocks else 0))
            for name, array in mean:
                expected = torch.stack([model.state_dict()[name].double() for model in models]).mean(0).float()
                np.testing.assert_allclose(array, expected.numpy(), rtol=0, atol=1e-7)
            swa = self.root / f"swa-{blocks}.bin"
            average.write_weights(swa, header, mean)
            loaded_header, loaded = average.read_weights(swa)
            self.assertEqual(loaded_header, header)
            for (name, a), (loaded_name, b) in zip(mean, loaded):
                self.assertEqual(name, loaded_name)
                np.testing.assert_array_equal(a, b)
            soup_header, soup = average.average([swa, swa])
            output = self.root / "soup.bin"
            average.write_weights(output, soup_header, soup)
            self.assertEqual(output.read_bytes(), swa.read_bytes())

    def test_same_tensor_shapes_and_values_cannot_mix_old_and_current_encoders(self):
        for blocks in (0, 1):
            old = self.export("old.bin", net(1, encoding="mlp-enc-v1", attn=blocks, heads=2))
            current = self.export("current.bin", net(1, encoding="mlp-enc-v2", attn=blocks, heads=2))
            old_header, old_tensors = average.read_weights(old)
            current_header, current_tensors = average.read_weights(current)
            self.assertNotEqual(old_header, current_header)
            for (name, a), (other_name, b) in zip(old_tensors, current_tensors):
                self.assertEqual(name, other_name)
                np.testing.assert_array_equal(a, b)
            for inputs in ([old, current], [current, old]):
                with self.assertRaisesRegex(ValueError, "header"):
                    average.average(inputs)
            legacy_header, legacy_mean = average.average([old, old])
            legacy_output = self.root / "legacy-mean.bin"
            average.write_weights(legacy_output, legacy_header, legacy_mean)
            self.assertEqual(legacy_output.read_bytes(), old.read_bytes())

    def test_current_header_refuses_unknown_encoder_and_truncation(self):
        path = self.export("current.bin", net(1, encoding="mlp-enc-v2"))
        data = path.read_bytes()
        for bad in (data[:5] + struct.pack("<I", 1) + data[9:],
                    data[:5] + struct.pack("<I", 4) + data[9:], data[:16]):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                average.read_weights(path)


def rows(n: int, **values) -> list[dict]:
    base = {"adv_std": 0.15, "explained_variance": 0.95, "entropy": 1.0}
    return [{**base, **values} for _ in range(n)]


def run(series: list[dict], state=None) -> list[list[str]]:
    state = state if state is not None else health.new_state()
    return [health.check(state, row, it)[0] for it, row in enumerate(series)]


class HealthTest(unittest.TestCase):
    warm = health.BASELINE_SKIP + health.BASELINE_UPDATES

    def test_steady_run_never_alarms(self):
        self.assertEqual(sum(map(len, run(rows(300)))), 0)

    def test_no_alarm_before_baseline(self):
        out = run(rows(self.warm - 1, adv_std=0.0, explained_variance=1.0, entropy=9.0))
        self.assertEqual(sum(map(len, out)), 0)

    def test_advantage_collapse_and_saturated_critic(self):
        out = run(rows(self.warm) + rows(60, adv_std=0.01, explained_variance=0.9995))
        self.assertIn("advantage_collapse", out[-1])
        self.assertIn("explained_variance_saturated", out[-1])
        self.assertNotIn("advantage_collapse", out[self.warm])  # the EMA takes a few updates

    def test_transient_entropy_rise_is_not_inflation(self):
        # Ten updates at 2x: the EMA is above 1.25x for about 16 updates, decay included.
        series = rows(self.warm) + rows(10, entropy=2.0) + rows(80)
        self.assertFalse(any("entropy_inflation" in a for a in run(series)))

    def test_sustained_entropy_rise_and_fall(self):
        up = run(rows(self.warm) + rows(80, entropy=1.6))
        self.assertIn("entropy_inflation", up[-1])
        down = run(rows(self.warm) + rows(80, entropy=0.3))
        self.assertIn("entropy_collapse", down[-1])
        self.assertFalse(any("entropy_inflation" in a for a in down))

    def test_nan_metrics_are_ignored(self):
        series = rows(self.warm) + [{"adv_std": float("nan"), "explained_variance": float("nan"),
                                     "entropy": float("nan")}] * 10 + rows(10)
        self.assertEqual(sum(map(len, run(series))), 0)

    def test_state_survives_a_json_resume(self):
        import json
        state = health.new_state()
        first = run(rows(self.warm) + rows(20, entropy=1.6), state)
        resumed = json.loads(json.dumps(state))
        later = [health.check(resumed, row, it)[0]
                 for it, row in enumerate(rows(40, entropy=1.6), start=len(first))]
        self.assertIn("entropy_inflation", later[-1])


if __name__ == "__main__":
    unittest.main()
