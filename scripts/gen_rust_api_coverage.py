#!/usr/bin/env python3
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

"""Generate, or check, the table of what the async API has for each item of the Rust API.

dev/parity/rust-api-coverage.csv has one row for each public item of ``apache-spark-connect``:
its path in ``spark_connect``, its kind, and either the item of ``spark_connect_async`` that
does the same (status ``mapped``) or the reason the async API has none (status
``excluded: <reason>``). The items are read from the rustdoc JSON of the crates: from each
crate's root through its public modules and re-exports, into those of
``apache-spark-connect-core`` that it re-exports. Each item is listed once, at the public path
that ends like its defining path does; the free functions, inherent methods, methods of trait
impls (named by the last segment of the trait's path), types, constants and re-exports of
other crates, as scripts/gen_rust_api_inventory.py lists them.

A SQL function with a row in scripts/async_functions/functions.tsv gets the async function of
that row. Any other item gets what scripts/rust_api_coverage.tsv says, whose lines are
``<pattern>\\t<target>``: a ``*`` of a pattern matches any text, and the first rule whose pattern
matches an item decides it. A target is ``excluded: <reason>``, an item of the async crate, or
such an item with ``*``s, which stand for what the pattern's ``*``s matched; a rule of that last
form decides only the items whose async item exists. The async items include the methods of
derived trait impls, which the table's items don't.

Generate the JSON with a nightly toolchain. The async crate's is built without its hidden
items, so that the table names only documented items of it:

    cargo +nightly rustdoc -p apache-spark-connect --lib --all-features -- \\
        -Z unstable-options --output-format json --document-hidden-items
    cargo +nightly rustdoc -p apache-spark-connect-core --lib --all-features -- \\
        -Z unstable-options --output-format json --document-hidden-items
    cargo +nightly rustdoc -p apache-spark-connect-async --lib --all-features -- \\
        -Z unstable-options --output-format json
    python3 scripts/gen_rust_api_coverage.py
    python3 scripts/gen_rust_api_coverage.py --check

It exits nonzero if no rule decides an item, if an item is mapped to one that the async crate
doesn't have, or if a rule decides no item. With --check it writes nothing, and also fails if
an item has no row in the table, if a row names an item that the async crate doesn't have, or
if the table differs from what it would write.
"""

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OLD_JSON = "target/doc/spark_connect.json"
CORE_JSON = "target/doc/spark_connect_core.json"
ASYNC_JSON = "target/doc/spark_connect_async.json"
RULES = "scripts/rust_api_coverage.tsv"
FUNCTIONS = "scripts/async_functions/functions.tsv"
TABLE = "dev/parity/rust-api-coverage.csv"
HEADER = ["spark_connect", "kind", "spark_connect_async", "status"]
MAPPED = "mapped"
EXCLUDED = "excluded: "


def _inner_kind(item):
    return next(iter(item["inner"]))


def _hidden(item):
    return any("doc(hidden)" in str(attr).replace(" ", "") for attr in item.get("attrs", ()))


class Crate:
    """The rustdoc JSON of one crate."""

    def __init__(self, doc):
        self.index = doc["index"]
        self.paths = doc["paths"]
        self.root = self.index[str(doc["root"])]
        self.name = self.root["name"]
        self.crate_names = {key: value["name"] for key, value in doc["external_crates"].items()}
        self.by_path = {
            (tuple(entry["path"]), entry["kind"]): item_id
            for item_id, entry in self.paths.items()
            if entry["crate_id"] == 0
        }

    def item(self, item_id):
        return None if item_id is None else self.index.get(str(item_id))

    def defining_path(self, item):
        entry = self.paths.get(str(item["id"]))
        return entry["path"] if entry else []


class Walk:
    """The public items of ``crate``: ``items`` maps the path of each to its kind, and ``paths``
    holds every public path of an item, re-exports included. Re-exports of the crates
    ``through`` are followed into them. Hidden items are left out unless ``hidden``, and the
    methods of derived trait impls unless ``derived``."""

    def __init__(self, crate, through=(), hidden=True, derived=False):
        self.through = {other.name: other for other in through}
        self.hidden = hidden
        self.derived = derived
        self.items = {}
        self.paths = set()
        self.modules = set()
        self.globs = set()
        self.reached = {}
        self.discover(crate, crate.root, crate.name, frozenset())
        for other, item, paths in self.reached.values():
            canonical = _canonical(paths, other.defining_path(item))
            for path in sorted(set(paths)):
                self.emit(other, item, path, path == canonical)

    def shown(self, item):
        return self.hidden or not _hidden(item)

    def resolve(self, crate, item_id):
        item = crate.item(item_id)
        if item is not None:
            return crate, item
        entry = crate.paths.get(str(item_id))
        if entry is None:
            return None, None
        other = self.through.get(crate.crate_names.get(str(entry["crate_id"])))
        if other is None:
            return None, None
        target = other.item(other.by_path.get((tuple(entry["path"]), entry["kind"])))
        return (other, target) if target is not None else (None, None)

    def discover(self, crate, module, prefix, shadowed):
        children = [crate.item(child_id) for child_id in module["inner"]["module"]["items"]]
        children = [
            child
            for child in children
            if child is not None and child["visibility"] == "public" and self.shown(child)
        ]
        named = {_name(child) for child in children} - {None}
        # A module's items are reached through it before any re-export of them elsewhere.
        children.sort(key=lambda child: not self.is_module(crate, child))
        for child in children:
            kind = _inner_kind(child)
            if kind == "use" and child["inner"]["use"]["is_glob"]:
                self.glob(crate, child, prefix, shadowed | named)
            elif _name(child) is not None and _name(child) not in shadowed:
                self.reach(crate, child, f"{prefix}::{_name(child)}")

    def is_module(self, crate, child):
        kind = _inner_kind(child)
        if kind != "use":
            return kind == "module"
        _, target = self.resolve(crate, child["inner"]["use"]["id"])
        return child["inner"]["use"]["is_glob"] or (
            target is not None and _inner_kind(target) == "module"
        )

    def glob(self, crate, use, prefix, shadowed):
        other, target = self.resolve(crate, use["inner"]["use"]["id"])
        if target is None or _inner_kind(target) != "module":
            self.add(f"{prefix}::*", "reexport", True)
            return
        key = (other.name, target["id"], prefix)
        if key not in self.globs:
            self.globs.add(key)
            self.discover(other, target, prefix, shadowed)

    def reach(self, crate, item, path):
        if _inner_kind(item) == "use":
            other, target = self.resolve(crate, item["inner"]["use"]["id"])
            if target is None:
                self.add(path, "reexport", True)
                return
            if not self.shown(target):
                return
            crate, item = other, target
        if _inner_kind(item) == "module":
            if (crate.name, item["id"]) not in self.modules:
                self.modules.add((crate.name, item["id"]))
                self.discover(crate, item, path, frozenset())
            return
        self.reached.setdefault((crate.name, item["id"]), (crate, item, []))[2].append(path)

    def emit(self, crate, item, path, canonical):
        kind = _inner_kind(item)
        if kind == "function":
            self.add(path, "fn", canonical)
        elif kind in ("struct", "enum", "union", "trait"):
            self.add(path, kind, canonical)
            if kind != "trait":
                self.emit_impls(crate, item["inner"][kind]["impls"], path, canonical)
        elif kind in ("constant", "static", "type_alias", "macro"):
            self.add(path, kind, canonical)

    def emit_impls(self, crate, impl_ids, type_path, canonical):
        for impl_id in impl_ids:
            imp = crate.item(impl_id)
            if imp is None or not self.shown(imp):
                continue
            inner = imp["inner"]["impl"]
            if inner["is_synthetic"] or inner["blanket_impl"] is not None:
                continue
            if not self.derived and any("automatically_derived" in str(a) for a in imp["attrs"]):
                continue
            trait = inner["trait"]
            for method_id in inner["items"]:
                method = crate.item(method_id)
                if method is None or _inner_kind(method) != "function" or not self.shown(method):
                    continue
                if trait is None:
                    if method["visibility"] == "public":
                        self.add(f"{type_path}::{method['name']}", "method", canonical)
                else:
                    trait_name = trait["path"].split("::")[-1]
                    path = f"{type_path}::<{trait_name}>::{method['name']}"
                    self.add(path, "trait-method", canonical)

    def add(self, path, kind, canonical):
        self.paths.add(path)
        if canonical:
            self.items.setdefault(path, kind)


def _name(item):
    if _inner_kind(item) == "use":
        use = item["inner"]["use"]
        return None if use["is_glob"] else use["name"]
    return item["name"]


def _canonical(paths, defining):
    # The path that ends like the defining path does, in the most segments; then the longest.
    def rank(path):
        segments = path.split("::")
        same = 0
        for ours, theirs in zip(reversed(segments), reversed(defining)):
            if ours != theirs:
                break
            same += 1
        return (-same, -len(segments), path)

    return min(paths, key=rank)


def _relative(path, crate):
    return path[len(crate) + 2 :] if path.startswith(crate + "::") else path


class Rule:
    def __init__(self, line, pattern, target):
        self.line = line
        self.pattern = pattern
        self.target = target
        self.regex = re.compile(
            "".join(
                "(.*)" if part == "*" else re.escape(part) for part in re.split(r"(\*)", pattern)
            )
        )
        self.excluded = target.startswith(EXCLUDED)
        self.pieces = None if self.excluded or "*" not in target else target.split("*")
        if self.pieces is not None and len(self.pieces) != pattern.count("*") + 1:
            raise ValueError(f"line {line}: the target and the pattern have different numbers of *")
        self.used = 0

    def decide(self, item, async_paths):
        match = self.regex.fullmatch(item)
        if match is None:
            return None
        if self.excluded:
            return "", self.target
        if self.pieces is None:
            return self.target, MAPPED
        target = self.pieces[0] + "".join(
            matched + piece for matched, piece in zip(match.groups(), self.pieces[1:])
        )
        return (target, MAPPED) if target in async_paths else None


def load_rules(path):
    rules = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 2 or not all(fields):
                raise ValueError(f"{path}:{number}: expected <pattern>\\t<target>")
            rules.append(Rule(number, *fields))
    return rules


def load_functions(path):
    """The async function of each core builder, by the core and function columns of
    functions.tsv."""
    with open(path) as f:
        rows = [line.rstrip("\n").split("\t") for line in f if not line.startswith("#")]
    core, function = rows[0].index("core"), rows[0].index("function")
    return {row[core]: row[function] for row in rows[1:] if len(row) > function}


def decide(item, kind, rules, functions, async_paths):
    if kind == "fn" and item.startswith("functions::"):
        function = functions.get(item[len("functions::") :])
        if function is not None:
            return f"functions::{function}", MAPPED
    for rule in rules:
        decision = rule.decide(item, async_paths)
        if decision is not None:
            rule.used += 1
            return decision
    return "", ""


def coverage(old_crate, old_items, async_paths, rules, functions):
    rows = []
    for path in sorted(old_items):
        item = _relative(path, old_crate)
        kind = old_items[path]
        rows.append([item, kind, *decide(item, kind, rules, functions, async_paths)])
    return rows


def problems(rows, async_paths, rules):
    found = []
    for item, kind, target, status in rows:
        if not status:
            found.append(f"no rule decides {item} ({kind})")
        elif status == MAPPED and target not in async_paths:
            found.append(f"{item} is mapped to {target}, which the async crate doesn't have")
    found.extend(
        f"the rule of line {rule.line} decides no item: {rule.pattern}"
        for rule in rules
        if not rule.used
    )
    return found


def render(rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
    return out.getvalue()


def check(rows, text, table, async_paths):
    """The ways the committed ``table`` falls short of ``rows``, whose rendering is ``text``."""
    with open(table, newline="") as f:
        committed = list(csv.reader(f))[1:]
    found = []
    listed = {row[0] for row in committed if row}
    found.extend(f"no row for {row[0]}" for row in rows if row[0] not in listed)
    found.extend(
        f"the row of {row[0]} names {row[2]}, which the async crate doesn't have"
        for row in committed
        if len(row) == len(HEADER) and row[3] == MAPPED and row[2] not in async_paths
    )
    with open(table, newline="") as f:
        current = f.read()
    if current != text:
        line = next(
            (n for n, (a, b) in enumerate(zip(current.split("\n"), text.split("\n")), 1) if a != b),
            min(current.count("\n"), text.count("\n")) + 1,
        )
        found.append(f"{TABLE} differs from a fresh run of this script, from line {line}")
    return found


def summary(rows):
    excluded = {}
    for _, _, _, status in rows:
        if status.startswith(EXCLUDED):
            excluded[status] = excluded.get(status, 0) + 1
    mapped = sum(1 for row in rows if row[3] == MAPPED)
    undecided = sum(1 for row in rows if not row[3])
    lines = [
        f"{len(rows)} items: {mapped} mapped, {sum(excluded.values())} excluded, "
        f"{undecided} undecided"
    ]
    lines.extend(f"  {count} {status}" for status, count in sorted(excluded.items()))
    return "\n".join(lines)


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--old", default=REPO / OLD_JSON, help="rustdoc JSON of apache-spark-connect"
    )
    parser.add_argument("--core", default=REPO / CORE_JSON, help="rustdoc JSON of the core")
    parser.add_argument(
        "--async",
        dest="async_json",
        default=REPO / ASYNC_JSON,
        help="rustdoc JSON of the async crate",
    )
    parser.add_argument("--rules", default=REPO / RULES)
    parser.add_argument("--functions", default=REPO / FUNCTIONS)
    parser.add_argument("--table", default=REPO / TABLE)
    parser.add_argument(
        "--check", action="store_true", help="check the table instead of writing it"
    )
    parser.add_argument(
        "--list-async", metavar="FILE", help="also write the async crate's items, for writing rules"
    )
    args = parser.parse_args(argv)

    crates = {}
    for name, path in (("old", args.old), ("core", args.core), ("async", args.async_json)):
        with open(path) as f:
            crates[name] = Crate(json.load(f))
    old_items = Walk(crates["old"], [crates["core"]]).items
    async_walk = Walk(crates["async"], [crates["core"]], hidden=False, derived=True)
    async_paths = {_relative(path, crates["async"].name) for path in async_walk.paths}
    if args.list_async:
        Path(args.list_async).write_text(
            "".join(
                f"{_relative(path, crates['async'].name)}\t{kind}\n"
                for path, kind in sorted(async_walk.items.items())
            )
        )
    rules = load_rules(args.rules)
    functions = load_functions(args.functions)
    rows = coverage(crates["old"].name, old_items, async_paths, rules, functions)
    text = render(rows)
    found = problems(rows, async_paths, rules)
    if args.check:
        found.extend(check(rows, text, args.table, async_paths))
    else:
        Path(args.table).write_text(text)
    for problem in found:
        print(problem)
    print(summary(rows), file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
