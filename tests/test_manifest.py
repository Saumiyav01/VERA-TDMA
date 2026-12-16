import json
import os
import subprocess
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

from vera_tdma.cli import build_result, format_report
from vera_tdma.config import AppConfig
from vera_tdma.coordinates import Node, make_node
from vera_tdma.core.manifest import (
    build_manifest,
    canonical_sha256,
    decimal_string,
    git_sha,
)

NODES = [Node("A", 0, 0), Node("B", 100.5, 0)]

# NODES with the default config, commit 000..., version 0.1.0.
PINNED = "d221f2429226981c47f651c8097353833b4bdd68dc176c32cf4f0d6f0c8f3f1c"


def manifest_hash(nodes=NODES, **sections):
    config = AppConfig.from_mapping(sections)
    return build_result(nodes, config=config)["manifest_sha256"]


class ManifestTests(unittest.TestCase):
    def test_changing_the_range_changes_the_hash_even_if_the_schedule_is_the_same(self):
        results = [
            build_result(
                NODES,
                config=AppConfig.from_mapping({"network": {"communication_range_m": range_m}}),
            )
            for range_m in (500.0, 501.0)
        ]
        self.assertEqual(results[0]["schedule_hash"], results[1]["schedule_hash"])
        self.assertEqual(results[0]["input_hash"], results[1]["input_hash"])
        self.assertNotEqual(results[0]["manifest_sha256"], results[1]["manifest_sha256"])

    def test_other_settings_that_matter_change_the_hash(self):
        base = manifest_hash()
        self.assertNotEqual(base, manifest_hash(network={"inclusive_range": False}))
        self.assertNotEqual(
            base, manifest_hash(scheduling={"enable_kempe_refinement": False})
        )
        self.assertNotEqual(
            base, build_result(NODES, run_exact=True)["manifest_sha256"]
        )

    def test_equivalent_runs_share_a_hash(self):
        base = manifest_hash()
        self.assertEqual(base, manifest_hash(nodes=NODES[::-1]))
        self.assertEqual(base, manifest_hash(network={"communication_range_m": 500}))
        self.assertEqual(base, manifest_hash(paths={"input_nodes": "elsewhere.json"}))
        rewritten = [make_node("A", [0, Decimal("-0.0")]), make_node("B", [Decimal("1.0050e2"), 0])]
        self.assertEqual(base, manifest_hash(nodes=rewritten))

    def test_digits_beyond_float_precision_change_the_hash(self):
        nodes = [NODES[0], make_node("B", [Decimal("100.5" + "0" * 25 + "1"), 0])]
        self.assertEqual(nodes[1].x_m, NODES[1].x_m)
        self.assertNotEqual(manifest_hash(), manifest_hash(nodes=nodes))

    def test_code_version_is_bound(self):
        base = manifest_hash()
        with patch("vera_tdma.core.manifest.git_sha", return_value="0" * 40):
            self.assertNotEqual(base, manifest_hash())
        with patch("vera_tdma.core.manifest._version", return_value="9.9.9"):
            self.assertNotEqual(base, manifest_hash())

    def test_ortools_version_is_recorded_only_when_cp_sat_ran(self):
        with patch("vera_tdma.core.manifest._version", side_effect=lambda name: f"{name} 1"):
            without = build_manifest(NODES, AppConfig())
            with_cpsat = build_manifest(NODES, AppConfig(), cpsat_ran=True)
        self.assertIsNone(without["ortools_version"])
        self.assertEqual(with_cpsat["ortools_version"], "ortools 1")

    def test_hash_is_pinned_across_platforms(self):
        with (
            patch("vera_tdma.core.manifest.git_sha", return_value="0" * 40),
            patch("vera_tdma.core.manifest._version", return_value="0.1.0"),
        ):
            manifest = build_manifest(NODES, AppConfig())
        self.assertEqual(canonical_sha256(manifest), PINNED)

    def test_hash_does_not_depend_on_the_hash_seed(self):
        code = (
            "from vera_tdma.cli import build_result; from vera_tdma.coordinates import Node;"
            "print(build_result([Node('A', 0, 0), Node('B', 100.5, 0)])['manifest_sha256'])"
        )
        hashes = {
            subprocess.run(
                [sys.executable, "-c", code],
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            for seed in (0, 1)
        }
        self.assertEqual(hashes, {manifest_hash()})

    def test_result_lets_anyone_recompute_the_hash(self):
        result = json.loads(json.dumps(build_result(NODES)))
        self.assertEqual(canonical_sha256(result["manifest"]), result["manifest_sha256"])
        self.assertIn(result["manifest_sha256"], format_report(result))

    def test_decimal_strings_are_canonical(self):
        cases = {"1": "1", "1.50": "1.5", "15e-1": "1.5", "-0.0": "0", "-0.05": "-0.05",
                 "1e3": "1000", "0.125": "0.125", "100": "100"}  # fmt: skip
        for text, expected in cases.items():
            self.assertEqual(decimal_string(Fraction(Decimal(text))), expected)
        self.assertEqual(decimal_string(Fraction(1, 3)), "1/3")

    def test_git_sha_is_none_without_git(self):
        self.addCleanup(git_sha.cache_clear)
        git_sha.cache_clear()
        with patch("vera_tdma.core.manifest.subprocess.run", side_effect=FileNotFoundError):
            self.assertIsNone(git_sha())


if __name__ == "__main__":
    unittest.main()
