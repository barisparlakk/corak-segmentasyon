"""Shared test helpers. The pipeline scripts load git-ignored data when imported, so the data-free tests take only
the definitions they need from a script (its imports, and the named functions, classes and constants)."""
import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

HAS_DATA = (ROOT / "data" / "dl" / "corak_dl.npz").exists() and (ROOT / "data" / "features" / "features.csv.gz").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="needs the git-ignored data (data/dl, data/features)")


def _targets(node):
    for t in node.targets:
        yield from ([e.id for e in t.elts if isinstance(e, ast.Name)] if isinstance(t, ast.Tuple)
                    else [t.id] if isinstance(t, ast.Name) else [])


def load_defs(script, names):
    """Run only the imports (not of other pipeline scripts) and the named top-level definitions of src/<script>."""
    tree = ast.parse((SRC / script).read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, ast.Import) and not any(a.name.startswith("s2") for a in node.names):
            keep.append(node)
        elif isinstance(node, ast.ImportFrom) and not (node.module or "").startswith("s2"):
            keep.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            keep.append(node)
        elif isinstance(node, ast.Assign) and set(_targets(node)) & set(names):
            keep.append(node)
    ns = {"__name__": f"defs_of_{script}"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(SRC / script), "exec"), ns)
    missing = [n for n in names if n not in ns]
    assert not missing, f"{script}: not found {missing}"
    return ns
