"""The verifier must stay independent of the code it checks."""

import ast
import random
import sys
import unittest
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import vera_tdma
from vera_tdma.verify.geometry_exact import derive_geometry

PACKAGE = Path(vera_tdma.__file__).parent
VERIFY = PACKAGE / "verify"

# Package modules that verify/ may import, besides its own.
ALLOWED = {
    "vera_tdma.coordinates",
    "vera_tdma.core.ids",
    "vera_tdma.rrm.channels",
    "vera_tdma.rrm.interference",
    "vera_tdma.rrm.model",
}
ALLOWED_PREFIXES = ("vera_tdma.io", "vera_tdma.verify")
# Nothing verify/ reaches, even indirectly, may be one of these.
FORBIDDEN = (
    "vera_tdma.bounds",
    "vera_tdma.cli",
    "vera_tdma.communication_graph",
    "vera_tdma.conflict_graph",
    "vera_tdma.core.delta",
    "vera_tdma.core.gate",
    "vera_tdma.core.indexed_graph",
    "vera_tdma.golden",
    "vera_tdma.optimization",
    "vera_tdma.rrm.objective",
    "vera_tdma.rrm.solvers",
    "vera_tdma.scheduling",
    "vera_tdma.tdma",
)


def module_file(name):
    path = PACKAGE.parent.joinpath(*name.split("."))
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def module_name(path):
    parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imports_of(path):
    """Absolute names of everything a file imports, at any nesting level."""
    package = module_name(path).split(".")
    if path.name != "__init__.py":
        package = package[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            base = ".".join([*base, *([node.module] if node.module else [])])
            submodules = [
                f"{base}.{alias.name}"
                for alias in node.names
                if base.startswith("vera_tdma") and module_file(f"{base}.{alias.name}").exists()
            ]
            yield from submodules or [base]


class ImportRuleTests(unittest.TestCase):
    def test_verify_imports_only_what_is_allowed(self):
        files = sorted(VERIFY.rglob("*.py"))
        self.assertGreaterEqual(len(files), 3)
        for path in files:
            for name in imports_of(path):
                top_level = name.split(".")[0]
                with self.subTest(file=path.name, imports=name):
                    if top_level == "vera_tdma":
                        self.assertTrue(name in ALLOWED or name.startswith(ALLOWED_PREFIXES))
                    else:
                        self.assertTrue(
                            top_level in sys.stdlib_module_names or top_level == "networkx"
                        )

    def test_verify_does_not_reach_solver_code_indirectly(self):
        todo = [module_name(path) for path in VERIFY.rglob("*.py")]
        reached = set()
        while todo:
            name = todo.pop()
            if name not in reached:
                reached.add(name)
                todo += [n for n in imports_of(module_file(name)) if n.startswith("vera_tdma")]
        self.assertIn("vera_tdma.core.node", reached)  # the walk does follow imports
        for name in sorted(reached):
            self.assertFalse(name.startswith(FORBIDDEN), name)

    def test_the_rule_would_notice_a_violation(self):
        found = set(imports_of(PACKAGE / "optimization" / "kempe.py"))
        self.assertIn("vera_tdma.core.delta", found)
        self.assertIn("vera_tdma.optimization.class_elimination", found)

    def test_exact_geometry_contains_no_floating_point(self):
        tree = ast.parse((VERIFY / "geometry_exact.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Div)
            if isinstance(node, ast.Constant):
                self.assertNotIsInstance(node.value, float)
            if isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "float")
            if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") == "math":
                self.assertEqual(node.attr, "lcm")


class ExactGeometryTests(unittest.TestCase):
    def test_matches_a_brute_force_definition(self):
        rng = random.Random(3)
        for _ in range(60):
            # A coarse decimal grid makes exact-boundary pairs common.
            points = [
                tuple(Decimal(rng.randint(0, 15)) * 100 + Decimal("0.1") for _ in "xy")
                for _ in range(rng.randint(1, 14))
            ]
            positions = [tuple(value.as_integer_ratio() for value in p) for p in points]
            inclusive = rng.random() < 0.5
            geometry = derive_geometry(positions, (500, 1), inclusive)

            def linked(i, j, points=points, inclusive=inclusive):
                squared = sum((Fraction(a) - Fraction(b)) ** 2 for a, b in zip(points[i], points[j], strict=True))
                return i != j and (squared <= 250000 if inclusive else squared < 250000)

            pairs = [(i, j) for j in range(len(points)) for i in range(j)]
            shared = {
                (i, j): [m for m in range(len(points)) if linked(i, m) and linked(m, j)]
                for i, j in pairs
            }
            links = sorted(pair for pair in pairs if linked(*pair))
            self.assertEqual(list(geometry.links), links)
            self.assertEqual(geometry.receivers, {p: m[0] for p, m in shared.items() if m})
            self.assertEqual(
                list(geometry.conflicts), sorted(p for p in pairs if linked(*p) or shared[p])
            )


if __name__ == "__main__":
    unittest.main()
