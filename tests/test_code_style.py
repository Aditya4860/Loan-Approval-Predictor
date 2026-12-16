import ast
import io
import tokenize
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKED_FOLDERS = ["src", "api", "app", "tests", "scripts"]
PYTHON_FILES = sorted(
    path
    for folder in CHECKED_FOLDERS
    if (PROJECT_ROOT / folder).exists()
    for path in (PROJECT_ROOT / folder).rglob("*.py")
)
MAX_DOCSTRING_LINES = 2


def comment_lines(path: Path) -> list[int]:
    source = path.read_text(encoding="utf-8")
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    return [token.start[0] for token in tokens if token.type == tokenize.COMMENT]


def long_docstrings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = [tree, *ast.walk(tree)]
    offenders = []
    for node in nodes:
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        docstring = ast.get_docstring(node)
        if docstring is None:
            continue
        name = getattr(node, "name", "<module>")
        if isinstance(node, ast.Module) or name.startswith("_"):
            offenders.append(f"{name}: docstring not allowed here")
        elif len(docstring.strip().splitlines()) > MAX_DOCSTRING_LINES:
            offenders.append(f"{name}: docstring longer than {MAX_DOCSTRING_LINES} lines")
    return offenders


def test_python_files_were_found() -> None:
    assert len(PYTHON_FILES) >= 5


@pytest.mark.parametrize(
    "path", PYTHON_FILES, ids=lambda path: path.relative_to(PROJECT_ROOT).as_posix()
)
def test_no_comments_in_python_files(path: Path) -> None:
    assert comment_lines(path) == [], f"{path} has comments on lines {comment_lines(path)}"


@pytest.mark.parametrize(
    "path", PYTHON_FILES, ids=lambda path: path.relative_to(PROJECT_ROOT).as_posix()
)
def test_docstrings_are_short_and_only_on_public_definitions(path: Path) -> None:
    assert long_docstrings(path) == []
