"""Static AST and text guard test enforcing `docs/RULES.md` §2.1 library restrictions (T-007).

Scans all Python files under `src/uie/` (excluding `baselines.py` for `cv2.createCLAHE`
which is explicitly permitted as a labelled library reference baseline) to ensure no
forbidden deep-learning libraries or off-the-shelf image-enhancement shortcuts are used.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC_UIE_DIR = Path(__file__).resolve().parent.parent / "src" / "uie"

# Top-level module prefixes forbidden everywhere in `src/uie/`
FORBIDDEN_MODULE_PREFIXES = (
    "torch",
    "torchvision",
    "tensorflow",
    "keras",
    "onnx",
    "onnxruntime",
    "skimage",
)

# Forbidden OpenCV / library attributes across `src/uie/`
# Note: `createCLAHE` is permitted ONLY in `src/uie/baselines.py` (labelled library reference).
FORBIDDEN_ATTRS_ALL = {
    "equalizeHist",
    "pyrDown",
    "pyrUp",
    "ximgproc",
    "xphoto",
    "dnn",
    "equalize_adapthist",
}

FORBIDDEN_ATTRS_PIPELINE = FORBIDDEN_ATTRS_ALL | {"createCLAHE"}


def scan_file_for_violations(py_path: Path) -> list[str]:
    """Scan a single Python source file via AST for forbidden imports or attribute calls."""
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    violations: list[str] = []
    is_baselines = py_path.name == "baselines.py"
    forbidden_attrs = FORBIDDEN_ATTRS_ALL if is_baselines else FORBIDDEN_ATTRS_PIPELINE

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if any(
                    mod == prefix or mod.startswith(f"{prefix}.")
                    for prefix in FORBIDDEN_MODULE_PREFIXES
                ):
                    violations.append(f"{py_path.name}:{node.lineno} forbidden import '{mod}'")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(
                mod == prefix or mod.startswith(f"{prefix}.")
                for prefix in FORBIDDEN_MODULE_PREFIXES
            ):
                violations.append(f"{py_path.name}:{node.lineno} forbidden from-import '{mod}'")
            for alias in node.names:
                if alias.name in forbidden_attrs:
                    violations.append(
                        f"{py_path.name}:{node.lineno} forbidden symbol import '{alias.name}'"
                    )
        elif isinstance(node, ast.Attribute):
            if node.attr in forbidden_attrs:
                violations.append(
                    f"{py_path.name}:{node.lineno} forbidden attribute access '.{node.attr}'"
                )
        elif isinstance(node, ast.Name):
            if node.id in forbidden_attrs:
                violations.append(f"{py_path.name}:{node.lineno} forbidden identifier '{node.id}'")

    return violations


def scan_directory_for_violations(root_dir: Path) -> list[str]:
    """Scan all `.py` files under `root_dir` and return any rule violations found."""
    all_violations: list[str] = []
    for py_file in sorted(root_dir.rglob("*.py")):
        all_violations.extend(scan_file_for_violations(py_file))
    return all_violations


def test_no_forbidden_imports_or_calls_in_src_uie() -> None:
    """Clean repository under `src/uie/` has zero forbidden imports or calls."""
    assert SRC_UIE_DIR.exists(), f"Package directory missing: {SRC_UIE_DIR}"
    py_files = list(SRC_UIE_DIR.rglob("*.py"))
    assert len(py_files) > 0
    violations = scan_directory_for_violations(SRC_UIE_DIR)
    assert violations == [], "Forbidden library usage detected:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("bad_code", "filename", "expected_substr"),
    [
        ("import torch\n", "bad_dl.py", "forbidden import 'torch'"),
        ("from skimage.exposure import equalize_adapthist\n", "bad_sk.py", "skimage"),
        ("import cv2\nclahe = cv2.createCLAHE()\n", "clahe.py", "createCLAHE"),
        ("import cv2\nout = cv2.pyrDown(img)\n", "pyramids.py", "pyrDown"),
        ("import cv2\ng = cv2.ximgproc.guidedFilter(I, p, 4, 0.01)\n", "gf.py", "ximgproc"),
    ],
)
def test_rules_scanner_catches_injected_forbidden_calls(
    tmp_path: Path,
    bad_code: str,
    filename: str,
    expected_substr: str,
) -> None:
    """Verify the AST scanner fails when a temporary file contains a forbidden import or call."""
    temp_file = tmp_path / filename
    temp_file.write_text(bad_code, encoding="utf-8")
    violations = scan_file_for_violations(temp_file)
    assert len(violations) > 0
    assert any(expected_substr in v for v in violations)


def test_rules_scanner_allows_opencv_clahe_only_in_baselines(tmp_path: Path) -> None:
    """`cv2.createCLAHE` is permitted in `baselines.py` as the labelled library reference."""
    baselines_file = tmp_path / "baselines.py"
    baselines_file.write_text(
        "import cv2\nref = cv2.createCLAHE(clipLimit=2.0)\n",
        encoding="utf-8",
    )
    assert scan_file_for_violations(baselines_file) == []
