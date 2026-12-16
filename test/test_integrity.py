"""Reject tests with no observable check or literal boolean assertions."""

import ast
from pathlib import Path


def audit_test_source(source: str) -> list[str]:
    tree = ast.parse(source)
    errors = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.name.startswith("test_"):
            continue
        checks = False
        for child in ast.walk(node):
            if isinstance(child, ast.Assert):
                checks = True
                if isinstance(child.test, ast.Constant) and isinstance(child.test.value, bool):
                    errors.append(f"{node.name}:{child.lineno}: literal boolean assertion")
            elif isinstance(child, ast.Call):
                name = child.func.attr if isinstance(child.func, ast.Attribute) else (
                    child.func.id if isinstance(child.func, ast.Name) else ""
                )
                checks |= name.startswith("assert") or name in {"raises", "fail"}
        if not checks:
            errors.append(f"{node.name}:{node.lineno}: no observable check")
    return errors


def test_integrity_guard_detects_empty_and_literal_tests():
    source = """
def test_empty():
    pass
def test_always_true():
    assert True
def test_always_false():
    assert False
def test_behavior(value):
    assert value == 3
"""
    errors = audit_test_source(source)
    assert len(errors) == 3
    assert any("no observable check" in error for error in errors)
    assert sum("literal boolean assertion" in error for error in errors) == 2


def test_repository_tests_have_nontrivial_check_syntax():
    test_dir = Path(__file__).parent
    violations = []
    for path in sorted(test_dir.glob("test_*.py")):
        violations.extend(f"{path.name}: {error}" for error in audit_test_source(path.read_text()))
    assert not violations, "\n".join(violations)
