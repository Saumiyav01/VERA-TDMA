import tempfile
import unittest
import warnings
from fractions import Fraction
from pathlib import Path

import vera_tdma
from vera_tdma import cli, coordinates
from vera_tdma.core.node import Node
from vera_tdma.io import loaders
from vera_tdma.io.loaders import (
    CoLocatedNodesWarning,
    CoordinateLoadError,
    ImplausibleCoordinateWarning,
    load_cli_coordinates,
    load_coordinates,
)


class UnifiedLoaderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, text, encoding="utf-8"):
        path = self.folder / name
        path.write_text(text, encoding=encoding)
        return path

    def test_old_import_paths_are_the_same_objects(self):
        self.assertIs(vera_tdma.load_coordinates, loaders.load_coordinates)
        self.assertIs(coordinates.load_coordinates, loaders.load_coordinates)
        self.assertIs(cli.load_cli_coordinates, loaders.load_cli_coordinates)
        self.assertIs(coordinates.Node, Node)
        self.assertIs(cli.CoordinateLoadError, loaders.CoordinateLoadError)

    def test_both_json_forms_and_csv_give_equal_nodes(self):
        pairs = self.write("a.json", '{"A": [0.1, -2.50]}')
        objects = self.write("b.json", '{"A": {"y": -2.5, "x": 1e-1}}')
        table = self.write("c.csv", "node_id,x_coordinate,y_coordinate\nA,0.10,-2.5\n")
        expected = [Node("A", 0.1, -2.5, Fraction(1, 10), Fraction(-5, 2))]
        for path in (pairs, objects, table):
            self.assertEqual(load_coordinates(path), expected)
            self.assertEqual(load_cli_coordinates(path), expected)

    def test_byte_order_mark_is_accepted(self):
        path = self.write("bom.json", '{"A": [1, 2]}', encoding="utf-8-sig")
        self.assertEqual(load_coordinates(path)[0].coordinates_m, (1.0, 2.0))

    def test_both_warnings_come_from_the_one_loader(self):
        path = self.write("w.json", '{"N10": [1e9, 0], "N2": [1e9, 0]}')
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            load_coordinates(path)
        self.assertEqual(
            [w.category for w in emitted],
            [CoLocatedNodesWarning] + [ImplausibleCoordinateWarning] * 2,
        )
        self.assertIn("N2, N10", str(emitted[0].message))

    def test_unusable_numbers_are_load_errors(self):
        # The exponents must be rejected quickly, not expanded into digits.
        for number in ("1e999", "1e-999999999", "1e99999999999999999999", "Infinity", "NaN"):
            with self.subTest(number=number), self.assertRaises(CoordinateLoadError):
                load_coordinates(self.write("n.json", f'{{"A": [{number}, 0]}}'))
            table = f"node_id,x_coordinate,y_coordinate\nA,{number},0\n"
            with self.subTest(csv=number), self.assertRaises(CoordinateLoadError):
                load_coordinates(self.write("n.csv", table))

    def test_invalid_utf8_is_a_load_error(self):
        path = self.folder / "bad.json"
        path.write_bytes(b'{"\xff": [0, 0]}')
        with self.assertRaises(CoordinateLoadError):
            load_coordinates(path)

    def test_node_rejects_an_exact_value_that_contradicts_the_float(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            Node("A", 1.0, 0.0, x_exact=Fraction(2))


if __name__ == "__main__":
    unittest.main()
