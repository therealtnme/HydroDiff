"""Reject tests with no observable check or literal boolean assertions."""

import ast
import operator
from pathlib import Path


def _constant_result(node):
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        known, value = _constant_result(node.operand)
        return (True, not value) if known else (False, None)
    if isinstance(node, ast.BoolOp):
        values = [_constant_result(value) for value in node.values]
        if any(not known for known, _ in values):
            return False, None
        return True, all(value for _, value in values) if isinstance(node.op, ast.And) else any(
            value for _, value in values
        )
    if isinstance(node, ast.Compare):
        values = [_constant_result(node.left), *(_constant_result(value) for value in node.comparators)]
        operations = {
            ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
            ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
        }
        if any(not known for known, _ in values) or any(type(op) not in operations for op in node.ops):
            return False, None
        values = [value for _, value in values]
        return True, all(operations[type(op)](left, right) for op, left, right in zip(node.ops, values, values[1:]))
    return False, None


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
                if _constant_result(child.test)[0]:
                    errors.append(f"{node.name}:{child.lineno}: constant assertion")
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
def test_literal_tautology():
    assert 1 == 1
def test_literal_contradiction():
    assert 2 == 3
def test_behavior(value):
    assert value == 3
"""
    errors = audit_test_source(source)
    assert len(errors) == 5
    assert any("no observable check" in error for error in errors)
    assert sum("constant assertion" in error for error in errors) == 4


def test_repository_tests_have_nontrivial_check_syntax():
    test_dir = Path(__file__).parent
    violations = []
    for path in sorted(test_dir.glob("test_*.py")):
        violations.extend(f"{path.name}: {error}" for error in audit_test_source(path.read_text()))
    assert not violations, "\n".join(violations)
