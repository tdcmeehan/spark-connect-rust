#
# Licensed to the Apache Software Foundation (ASF) under one or more
# contributor license agreements. See the NOTICE file distributed with
# this work for additional information regarding copyright ownership.
# The ASF licenses this file to You under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests of the coverage table's generator, on small rustdoc JSON documents."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "gen_rust_api_coverage.py"
SPEC = importlib.util.spec_from_file_location("gen_rust_api_coverage", SCRIPT)
coverage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coverage)


class Doc:
    """The rustdoc JSON of one crate, built item by item. ``others`` names the crates it can
    re-export from, by crate id 1, 2, ..."""

    def __init__(self, name, others=()):
        self.name = name
        self.index = {}
        self.paths = {}
        self.crates = {str(n): {"name": other} for n, other in enumerate(others, 1)}
        self.root = self.module(None, name)

    def add(self, parent, inner, name, path=None, kind=None, attrs=(), visibility="public"):
        item_id = len(self.index)
        self.index[str(item_id)] = {
            "id": item_id,
            "name": name,
            "visibility": visibility,
            "attrs": list(attrs),
            "inner": inner,
        }
        if path is not None:
            self.paths[str(item_id)] = {"crate_id": 0, "path": path, "kind": kind}
        if parent is not None:
            self.index[str(parent)]["inner"]["module"]["items"].append(item_id)
        return item_id

    def module(self, parent, name, path=None):
        return self.add(parent, {"module": {"items": []}}, name, path or [self.name], "module")

    def function(self, parent, name, path, attrs=()):
        return self.add(parent, {"function": {}}, name, path, "function", attrs)

    def struct(self, parent, name, path):
        return self.add(parent, {"struct": {"impls": []}}, name, path, "struct")

    def impl(self, struct, methods, trait=None, attrs=(), blanket=False):
        impl_id = self.add(
            None,
            {
                "impl": {
                    "is_synthetic": False,
                    "blanket_impl": {"generic": "T"} if blanket else None,
                    "trait": None if trait is None else {"path": trait},
                    "items": [self.add(None, {"function": {}}, m) for m in methods],
                }
            },
            None,
            attrs=attrs,
        )
        self.index[str(struct)]["inner"]["struct"]["impls"].append(impl_id)

    def use(self, parent, name, target, glob=False):
        inner = {"use": {"name": name, "id": target, "is_glob": glob, "source": ""}}
        return self.add(parent, inner, None)

    def external(self, crate_id, path, kind):
        """The id by which this crate refers to the item ``path`` of another crate."""
        item_id = 1000 + len(self.paths)
        self.paths[str(item_id)] = {"crate_id": crate_id, "path": path, "kind": kind}
        return item_id

    def crate(self):
        return coverage.Crate(
            {
                "root": self.root,
                "index": self.index,
                "paths": self.paths,
                "external_crates": self.crates,
            }
        )


def core_and_old():
    """A core whose module `types` has a struct `T` with a method, and an old crate that
    re-exports that module, and `T` again at its root."""
    core = Doc("core")
    types = core.module(core.root, "types", ["core", "types"])
    t = core.struct(types, "T", ["core", "types", "T"])
    core.impl(t, ["name"])
    old = Doc("old", ["core"])
    old.use(old.root, "T", old.external(1, ["core", "types", "T"], "struct"))
    old.use(old.root, "types", old.external(1, ["core", "types"], "module"))
    return core, old


class WalkTests(unittest.TestCase):
    def test_items_reexported_from_the_core_are_listed_once_at_their_module_s_path(self):
        core, old = core_and_old()
        walk = coverage.Walk(old.crate(), [core.crate()])
        self.assertEqual(walk.items, {"old::types::T": "struct", "old::types::T::name": "method"})
        self.assertIn("old::T::name", walk.paths)

    def test_a_crate_that_is_not_followed_is_listed_as_reexports(self):
        _, old = core_and_old()
        walk = coverage.Walk(old.crate())
        self.assertEqual(walk.items, {"old::T": "reexport", "old::types": "reexport"})

    def test_a_glob_of_the_core_is_shadowed_by_the_module_s_own_items(self):
        core = Doc("core")
        functions = core.module(core.root, "functions", ["core", "functions"])
        core.function(functions, "abs", ["core", "functions", "abs"])
        shadowed = core.function(functions, "broadcast", ["core", "functions", "broadcast"])
        old = Doc("old", ["core"])
        module = old.module(old.root, "functions", ["old", "functions"])
        old.use(module, "*", old.external(1, ["core", "functions"], "module"), glob=True)
        old.function(module, "broadcast", ["old", "functions", "broadcast"])
        walk = coverage.Walk(old.crate(), [core.crate()])
        self.assertEqual(
            walk.items, {"old::functions::abs": "fn", "old::functions::broadcast": "fn"}
        )
        self.assertNotIn(("core", shadowed), walk.reached)

    def test_hidden_items_and_derived_impls_are_left_out_unless_asked_for(self):
        doc = Doc("c")
        s = doc.struct(doc.root, "S", ["c", "S"])
        doc.impl(s, ["shown"])
        doc.impl(s, ["secret"], attrs=["#[doc(hidden)]"])
        doc.impl(s, ["clone"], trait="Clone", attrs=["automatically_derived"])
        doc.impl(s, ["from"], trait="From", blanket=True)
        doc.function(doc.root, "helper", ["c", "helper"], attrs=["#[doc(hidden)]"])
        self.assertEqual(
            sorted(coverage.Walk(doc.crate()).items),
            ["c::S", "c::S::secret", "c::S::shown", "c::helper"],
        )
        self.assertEqual(
            sorted(coverage.Walk(doc.crate(), hidden=False, derived=True).items),
            ["c::S", "c::S::<Clone>::clone", "c::S::shown"],
        )

    def test_a_trait_method_is_named_by_the_last_segment_of_the_trait_s_path(self):
        doc = Doc("c")
        s = doc.struct(doc.root, "S", ["c", "S"])
        doc.impl(s, ["add"], trait="std::ops::Add")
        self.assertIn("c::S::<Add>::add", coverage.Walk(doc.crate()).items)


class RuleTests(unittest.TestCase):
    def decide(self, items, rules, functions=None, async_paths=()):
        parsed = [coverage.Rule(n, *rule) for n, rule in enumerate(rules, 1)]
        rows = coverage.coverage("old", items, set(async_paths), parsed, functions or {})
        return rows, coverage.problems(rows, set(async_paths), parsed)

    def test_the_first_rule_that_matches_decides_and_a_map_needs_its_async_item(self):
        items = {"old::a::X::f": "method", "old::a::Y::g": "method", "old::a::Z": "struct"}
        rules = [("a::X::*", "excluded: why"), ("a::*", "b::*"), ("*", "*")]
        rows, found = self.decide(items, rules, async_paths={"b::Y::g", "b::X::f"})
        self.assertEqual(
            rows,
            [
                ["a::X::f", "method", "", "excluded: why"],
                ["a::Y::g", "method", "b::Y::g", "mapped"],
                ["a::Z", "struct", "", ""],
            ],
        )
        self.assertEqual(
            found, ["no rule decides a::Z (struct)", "the rule of line 3 decides no item: *"]
        )

    def test_a_fixed_target_that_the_async_crate_lacks_is_a_problem(self):
        _, found = self.decide({"old::a": "fn"}, [("a", "b")])
        self.assertEqual(found, ["a is mapped to b, which the async crate doesn't have"])

    def test_a_sql_function_gets_the_async_function_of_its_row_before_any_rule(self):
        items = {"old::functions::round_scale": "fn", "old::functions::other": "fn"}
        rows, _ = self.decide(
            items,
            [("functions::*", "excluded: why")],
            functions={"round_scale": "round"},
            async_paths={"functions::round"},
        )
        self.assertEqual(rows[1], ["functions::round_scale", "fn", "functions::round", "mapped"])
        self.assertEqual(rows[0][3], "excluded: why")

    def test_a_map_whose_target_has_other_stars_than_its_pattern_is_refused(self):
        with self.assertRaises(ValueError):
            coverage.Rule(1, "a::*", "b::*::*")

    def test_the_rules_file_skips_comments_and_refuses_a_line_without_a_target(self):
        with tempfile.TemporaryDirectory() as td:
            rules = Path(td) / "rules.tsv"
            rules.write_text("# a comment\n\na::*\tb::*\n")
            self.assertEqual([r.pattern for r in coverage.load_rules(rules)], ["a::*"])
            rules.write_text("a::*\n")
            with self.assertRaises(ValueError):
                coverage.load_rules(rules)


class CheckTests(unittest.TestCase):
    ROWS = [["a", "fn", "b", "mapped"], ["c", "fn", "", "excluded: why"]]

    def check(self, committed):
        with tempfile.TemporaryDirectory() as td:
            table = Path(td) / "table.csv"
            table.write_text(committed)
            return coverage.check(self.ROWS, coverage.render(self.ROWS), table, {"b"})

    def test_a_table_as_generated_passes(self):
        self.assertEqual(self.check(coverage.render(self.ROWS)), [])

    def test_a_missing_row_is_reported(self):
        found = self.check(coverage.render(self.ROWS[1:]))
        self.assertIn("no row for a", found)

    def test_a_row_naming_an_item_the_async_crate_lacks_is_reported(self):
        found = self.check(coverage.render([["a", "fn", "gone", "mapped"], self.ROWS[1]]))
        self.assertIn("the row of a names gone, which the async crate doesn't have", found)

    def test_a_changed_row_is_reported_as_a_stale_table(self):
        found = self.check(coverage.render([self.ROWS[0], ["c", "fn", "", "excluded: other"]]))
        self.assertEqual(
            found, [f"{coverage.TABLE} differs from a fresh run of this script, from line 3"]
        )


if __name__ == "__main__":
    unittest.main()
