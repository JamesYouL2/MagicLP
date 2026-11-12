"""Standard-library checks for the kit builder's pure helpers."""
from pathlib import Path
import tempfile
import unittest

import kit as k


def manifest(**changes):
    base = {"magiclp": "m", "simulator": "s", "fingerprint_job": k.FINGERPRINT, "fingerprint": "f",
            "files": {k.ACTOR: "linux-build", **{name: k.digest(name.encode()) for name in k.DATA}}}
    return {**base, **changes}


class SimulatorTests(unittest.TestCase):
    def package(self, root, source="git+https://github.com/x/DeckLogic?rev=abc#abcdef"):
        return {"name": "decklogic-sim", "source": source,
                "manifest_path": str(root / "src-tauri/sim/Cargo.toml")}

    def test_finds_the_commit_and_the_checkout_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / k.DATA[0]).parent.mkdir(parents=True)
            (root / k.DATA[0]).write_bytes(b"pack")
            self.assertEqual(k.simulator({"packages": [self.package(root)]}), ("abcdef", root))

    def test_refuses_a_path_dependency(self):
        with self.assertRaises(RuntimeError):
            k.simulator({"packages": [self.package(Path("/nowhere"), source=None)]})

    def test_refuses_a_checkout_without_the_pack(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            k.simulator({"packages": [self.package(Path(tmp))]})


class CompareTests(unittest.TestCase):
    def test_kits_from_two_platforms_are_the_same(self):
        other = manifest()
        other["files"] = {**other["files"], k.ACTOR: "windows-build"}
        self.assertEqual(k.differences(manifest(), other), [])

    def test_names_what_differs(self):
        other = manifest(fingerprint="g")
        other["files"] = {**other["files"], k.DATA[1]: "edited"}
        self.assertEqual(k.differences(manifest(), other), ["fingerprint", k.DATA[1]])

    def test_data_is_checked_at_the_pinned_commit(self):
        seen = []

        def show(rev, name):
            seen.append(rev)
            return b"drifted" if name == k.DATA[2] else name.encode()

        self.assertEqual(k.data_differences(manifest(), show), [k.DATA[2]])
        self.assertEqual(set(seen), {"s"})


if __name__ == "__main__":
    unittest.main()
