"""ASTExtractor (CS1): Deterministic static analysis via Python's ast.parse without executing code."""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.seed_db import SHORT_CONCEPT_NAMES

PYTHON_BUILTINS_TO_GUARD = {
    "list", "dict", "set", "tuple", "str", "int", "float", "bool",
    "sum", "len", "min", "max", "range", "input", "print", "type", "id",
}

INPLACE_LIST_METHODS = {"append", "extend", "insert", "remove", "sort", "reverse", "clear"}
MUTATING_LIST_METHODS = {"append", "extend", "insert", "remove", "pop", "clear"}
IMMUTABLE_STR_METHODS = {
    "upper", "lower", "strip", "lstrip", "rstrip", "replace",
    "title", "capitalize", "swapcase", "split",
}


@dataclass
class DetectedFeature:
    """Single structural misconception signature extracted from the AST."""

    pattern: str
    line: int
    detail: str
    symbols: list[str] = field(default_factory=list)


@dataclass
class ExtractionResult:
    """Complete deterministic extraction output from ASTExtractor."""

    syntax_valid: bool
    syntax_error: str | None = None
    syntax_error_line: int | None = None
    feature_vectors: list[DetectedFeature] = field(default_factory=list)
    metrics: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "syntax_valid": self.syntax_valid,
            "syntax_error": self.syntax_error,
            "syntax_error_line": self.syntax_error_line,
            "feature_vectors": [asdict(f) for f in self.feature_vectors],
            "metrics": self.metrics,
        }


class _MisconceptionVisitor(ast.NodeVisitor):
    """Multi-rule AST visitor detecting structural CS1 Python misconceptions."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.features: list[DetectedFeature] = []
        self.seen_keys: set[tuple[str, int]] = set()
        self.var_types: dict[str, str] = {}
        self.input_vars: set[str] = set()
        self.list_vars: set[str] = set()
        self.str_vars: set[str] = set()
        self.module_assigned: set[str] = set()
        self.print_only_funcs: set[str] = set()
        self.loop_stack: list[str] = []
        self.metrics: dict[str, int] = {
            "statements": 0,
            "assignments": 0,
            "conditionals": 0,
            "loops": 0,
            "functions": 0,
        }

    def _add(self, pattern: str, line: int, detail: str, symbols: list[str] | None = None) -> None:
        key = (pattern, line)
        if key not in self.seen_keys:
            self.seen_keys.add(key)
            self.features.append(
                DetectedFeature(
                    pattern=pattern,
                    line=line,
                    detail=detail,
                    symbols=symbols or [],
                )
            )

    def analyze(self) -> None:
        for stmt in self.tree.body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        self.module_assigned.add(t.id)
                        self._record_var_type(t.id, stmt.value)
            elif isinstance(stmt, ast.FunctionDef):
                has_return_val = any(
                    isinstance(n, ast.Return) and n.value is not None
                    for n in ast.walk(stmt)
                )
                has_print = any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Name)
                    and n.func.id == "print"
                    for n in ast.walk(stmt)
                )
                if has_print and not has_return_val:
                    self.print_only_funcs.add(stmt.name)

        self._check_statement_sequence(self.tree.body)
        self.visit(self.tree)

    def _record_var_type(self, name: str, value: ast.AST) -> None:
        if isinstance(value, ast.Constant):
            if isinstance(value.value, str):
                self.var_types[name] = "str"
                self.str_vars.add(name)
            elif isinstance(value.value, (int, float)) and not isinstance(value.value, bool):
                self.var_types[name] = "num"
        elif isinstance(value, ast.List):
            self.var_types[name] = "list"
            self.list_vars.add(name)
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            if value.func.id == "input":
                self.var_types[name] = "str"
                self.str_vars.add(name)
                self.input_vars.add(name)
            elif value.func.id in {"int", "float"}:
                self.var_types[name] = "num"
            elif value.func.id == "str":
                self.var_types[name] = "str"
                self.str_vars.add(name)
            elif value.func.id == "list":
                self.var_types[name] = "list"
                self.list_vars.add(name)

    def _check_statement_sequence(self, stmts: list[ast.stmt]) -> None:
        """Detect multi-statement sequential patterns (swaps, dead overwrites, aliasing, overlapping ifs, unreachable code)."""
        n = len(stmts)
        for i, stmt in enumerate(stmts):
            # 1. Unreachable code after unconditional return
            if isinstance(stmt, ast.Return) and i < n - 1:
                next_line = getattr(stmts[i + 1], "lineno", stmt.lineno + 1)
                self._add(
                    "unreachable_code_after_return",
                    next_line,
                    f"Statement on line {next_line} follows an unconditional return on line {stmt.lineno}.",
                )

            # 2. Direct swap overwrite: a = b; b = a
            if (
                i + 1 < n
                and isinstance(stmt, ast.Assign)
                and isinstance(stmts[i + 1], ast.Assign)
                and len(stmt.targets) == 1
                and len(stmts[i + 1].targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Name)
                and isinstance(stmts[i + 1].targets[0], ast.Name)
                and isinstance(stmts[i + 1].value, ast.Name)
            ):
                a1, b1 = stmt.targets[0].id, stmt.value.id
                a2, b2 = stmts[i + 1].targets[0].id, stmts[i + 1].value.id
                if a1 == b2 and b1 == a2 and a1 != b1:
                    self._add(
                        "swap_overwrite_without_temp",
                        stmt.lineno,
                        f"Variables '{a1}' and '{b1}' are swapped sequentially across lines {stmt.lineno}-{stmts[i+1].lineno} without temporary storage.",
                        [a1, b1],
                    )

            # 3. Sequential dead overwrite: x = <expr1>; x = <expr2> where expr2 doesn't reference x
            if (
                i + 1 < n
                and isinstance(stmt, ast.Assign)
                and isinstance(stmts[i + 1], ast.Assign)
                and len(stmt.targets) == 1
                and len(stmts[i + 1].targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmts[i + 1].targets[0], ast.Name)
            ):
                t1 = stmt.targets[0].id
                t2 = stmts[i + 1].targets[0].id
                rhs_names = {node.id for node in ast.walk(stmts[i + 1].value) if isinstance(node, ast.Name)}
                if t1 == t2 and t1 not in rhs_names:
                    self._add(
                        "sequential_dead_overwrite",
                        stmts[i + 1].lineno,
                        f"Variable '{t1}' is reassigned on line {stmts[i+1].lineno} immediately after line {stmt.lineno} without using its prior value.",
                        [t1],
                    )

            # 4. Consecutive independent if statements testing the same variable & writing same target
            if (
                i + 1 < n
                and isinstance(stmt, ast.If)
                and isinstance(stmts[i + 1], ast.If)
                and not stmt.orelse
            ):
                names1 = {nd.id for nd in ast.walk(stmt.test) if isinstance(nd, ast.Name)}
                names2 = {nd.id for nd in ast.walk(stmts[i + 1].test) if isinstance(nd, ast.Name)}
                assigned1 = {
                    t.id
                    for s in stmt.body
                    if isinstance(s, ast.Assign)
                    for t in s.targets
                    if isinstance(t, ast.Name)
                }
                assigned2 = {
                    t.id
                    for s in stmts[i + 1].body
                    if isinstance(s, ast.Assign)
                    for t in s.targets
                    if isinstance(t, ast.Name)
                }
                shared_test = names1 & names2
                shared_target = assigned1 & assigned2
                if shared_test and shared_target:
                    self._add(
                        "consecutive_overlapping_ifs",
                        stmts[i + 1].lineno,
                        f"Back-to-back independent 'if' statements on lines {stmt.lineno} and {stmts[i+1].lineno} test {sorted(shared_test)} and both write to {sorted(shared_target)}.",
                        sorted(shared_test | shared_target),
                    )

            # 5. Mutable list aliasing followed by mutation: b = a; b.append(...)
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Name)
            ):
                alias_var = stmt.targets[0].id
                orig_var = stmt.value.id
                if orig_var in self.list_vars:
                    self.list_vars.add(alias_var)
                    for later in stmts[i + 1 :]:
                        for sub in ast.walk(later):
                            if (
                                isinstance(sub, ast.Call)
                                and isinstance(sub.func, ast.Attribute)
                                and isinstance(sub.func.value, ast.Name)
                                and sub.func.value.id in {alias_var, orig_var}
                                and sub.func.attr in MUTATING_LIST_METHODS
                            ) or (
                                isinstance(sub, ast.Assign)
                                and any(
                                    isinstance(t, ast.Subscript)
                                    and isinstance(t.value, ast.Name)
                                    and t.value.id in {alias_var, orig_var}
                                    for t in sub.targets
                                )
                            ):
                                self._add(
                                    "mutable_list_aliasing",
                                    stmt.lineno,
                                    f"'{alias_var} = {orig_var}' on line {stmt.lineno} creates an alias to the same list object, which is later mutated.",
                                    [alias_var, orig_var],
                                )
                                break

    def visit_Assign(self, node: ast.Assign) -> None:
        self.metrics["assignments"] += 1
        self.metrics["statements"] += 1

        for target in node.targets:
            if isinstance(target, ast.Name):
                self._record_var_type(target.id, node.value)
                if target.id in PYTHON_BUILTINS_TO_GUARD:
                    self._add(
                        "shadowing_builtin_name",
                        node.lineno,
                        f"Variable name '{target.id}' on line {node.lineno} shadows Python's built-in '{target.id}'.",
                        [target.id],
                    )

        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in INPLACE_LIST_METHODS
        ):
            self._add(
                "assign_inplace_list_method",
                node.lineno,
                f"In-place list method '.{node.value.func.attr}()' on line {node.lineno} returns None and is assigned to a variable.",
                [node.value.func.attr],
            )

        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id in self.print_only_funcs
        ):
            self._add(
                "function_prints_instead_of_returns",
                node.lineno,
                f"Function '{node.value.func.id}' prints instead of returning a value, yet its result is captured on line {node.lineno}.",
                [node.value.func.id],
            )

        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        self.metrics["statements"] += 1
        val = node.value

        if isinstance(val, ast.Compare) and any(isinstance(op, ast.Eq) for op in val.ops):
            self._add(
                "standalone_equality_statement",
                node.lineno,
                f"Standalone '==' comparison on line {node.lineno} evaluates to a boolean and is discarded.",
            )

        if isinstance(val, ast.BinOp) and isinstance(val.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)):
            self._add(
                "unused_arithmetic_expression",
                node.lineno,
                f"Arithmetic expression on line {node.lineno} computes a value without assigning or using it.",
            )

        if (
            isinstance(val, ast.Call)
            and isinstance(val.func, ast.Attribute)
            and val.func.attr in IMMUTABLE_STR_METHODS
        ):
            target_is_str = (
                isinstance(val.func.value, ast.Constant) and isinstance(val.func.value.value, str)
            ) or (
                isinstance(val.func.value, ast.Name) and val.func.value.id in self.str_vars
            ) or val.func.attr in {"upper", "lower", "strip", "replace", "title", "capitalize"}
            if target_is_str:
                self._add(
                    "ignored_string_method_call",
                    node.lineno,
                    f"String method '.{val.func.attr}()' on line {node.lineno} returns a new string that is not assigned.",
                    [val.func.attr],
                )

        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Div, ast.FloorDiv)):
            left_t = self._infer_expr_type(node.left)
            right_t = self._infer_expr_type(node.right)
            uses_input = self._contains_input(node.left) or self._contains_input(node.right)
            if uses_input and (left_t == "num" or right_t == "num" or not isinstance(node.op, ast.Add)):
                self._add(
                    "raw_input_arithmetic",
                    node.lineno,
                    f"Arithmetic on line {node.lineno} operates directly on an unconverted input() string.",
                )
            elif isinstance(node.op, ast.Add) and {left_t, right_t} == {"str", "num"}:
                self._add(
                    "mixed_str_num_addition",
                    node.lineno,
                    f"Addition on line {node.lineno} mixes string and numeric types.",
                )
        self.generic_visit(node)

    def _infer_expr_type(self, expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Constant):
            if isinstance(expr.value, str):
                return "str"
            if isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
                return "num"
        if isinstance(expr, ast.Name):
            return self.var_types.get(expr.id)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            if expr.func.id == "input":
                return "str"
            if expr.func.id in {"int", "float"}:
                return "num"
            if expr.func.id == "str":
                return "str"
        return None

    def _contains_input(self, expr: ast.AST) -> bool:
        # If wrapped directly in int(...) or float(...), it IS converted
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in {"int", "float"}:
            return False
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "input":
                return True
            if isinstance(sub, ast.Name) and sub.id in self.input_vars:
                return True
        return False

    def visit_If(self, node: ast.If) -> None:
        self.metrics["conditionals"] += 1
        self.metrics["statements"] += 1

        if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.Or):
            has_compare = any(isinstance(v, ast.Compare) for v in node.test.values)
            has_truthy_const = any(
                isinstance(v, ast.Constant) and bool(v.value) is True
                for v in node.test.values
            )
            if has_compare and has_truthy_const:
                self._add(
                    "boolean_or_constant_trap",
                    node.lineno,
                    f"Condition on line {node.lineno} combines a comparison with a bare truthy constant via 'or'.",
                )

        if node.orelse and len(node.body) == len(node.orelse):
            if [ast.dump(s) for s in node.body] == [ast.dump(s) for s in node.orelse]:
                self._add(
                    "identical_if_else_branches",
                    node.lineno,
                    f"Both 'if' and 'else' branches on line {node.lineno} execute identical statements.",
                )

        self._check_statement_sequence(node.body)
        self._check_statement_sequence(node.orelse)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.metrics["loops"] += 1
        self.metrics["statements"] += 1

        for stmt in node.body:
            if isinstance(stmt, (ast.Break, ast.Return)):
                self._add(
                    "loop_unconditional_exit",
                    stmt.lineno,
                    f"Unconditional '{type(stmt).__name__.lower()}' on line {stmt.lineno} exits the while-loop on its first iteration.",
                )
                break

        cond_names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
        has_break = any(isinstance(n, (ast.Break, ast.Return)) for n in ast.walk(node))
        mutated_names: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign):
                for t in sub.targets:
                    if isinstance(t, ast.Name):
                        mutated_names.add(t.id)
            elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                mutated_names.add(sub.target.id)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                mutated_names.add(sub.func.value.id)

        if cond_names and not (cond_names & mutated_names) and not has_break:
            self._add(
                "while_missing_state_update",
                node.lineno,
                f"While loop on line {node.lineno} tests {sorted(cond_names)}, which are never updated inside the loop body.",
                sorted(cond_names),
            )

        self._check_statement_sequence(node.body)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.metrics["loops"] += 1
        self.metrics["statements"] += 1

        target_name = node.target.id if isinstance(node.target, ast.Name) else None

        if target_name and target_name in self.loop_stack:
            self._add(
                "nested_loop_same_target_var",
                node.lineno,
                f"Inner for-loop on line {node.lineno} reuses outer loop variable '{target_name}'.",
                [target_name],
            )

        for stmt in node.body:
            if isinstance(stmt, (ast.Break, ast.Return)):
                self._add(
                    "loop_unconditional_exit",
                    stmt.lineno,
                    f"Unconditional '{type(stmt).__name__.lower()}' on line {stmt.lineno} exits the for-loop on its first iteration.",
                )
                break

        # Accumulator initialized inside loop body (e.g. total = 0, password = '', items = [])
        for idx, stmt in enumerate(node.body):
            is_zero_init = (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and (
                    (isinstance(stmt.value, ast.Constant) and stmt.value.value in (0, 1, ""))
                    or (isinstance(stmt.value, ast.List) and len(stmt.value.elts) == 0)
                )
            )
            if is_zero_init:
                acc = stmt.targets[0].id
                for later in node.body[idx + 1 :]:
                    is_aug = (
                        isinstance(later, ast.AugAssign)
                        and isinstance(later.target, ast.Name)
                        and later.target.id == acc
                    )
                    is_self_assign = (
                        isinstance(later, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == acc for t in later.targets)
                        and any(isinstance(nd, ast.Name) and nd.id == acc for nd in ast.walk(later.value))
                    )
                    is_append = (
                        isinstance(later, ast.Expr)
                        and isinstance(later.value, ast.Call)
                        and isinstance(later.value.func, ast.Attribute)
                        and isinstance(later.value.func.value, ast.Name)
                        and later.value.func.value.id == acc
                        and later.value.func.attr in {"append", "extend"}
                    )
                    if is_aug or is_self_assign or is_append:
                        self._add(
                            "accumulator_initialized_inside_loop",
                            stmt.lineno,
                            f"Accumulator '{acc}' is reset inside the loop body on line {stmt.lineno} before being updated.",
                            [acc],
                        )
                        break

        if target_name:
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.AugAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == target_name
                ) or (
                    isinstance(stmt, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == target_name for t in stmt.targets)
                ):
                    self._add(
                        "for_loop_manual_target_mutation",
                        stmt.lineno,
                        f"Loop variable '{target_name}' is manually reassigned inside the for-loop on line {stmt.lineno}.",
                        [target_name],
                    )
                    break

        if isinstance(node.iter, ast.Name):
            iter_name = node.iter.id
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == iter_name
                    and sub.func.attr in MUTATING_LIST_METHODS
                ):
                    self._add(
                        "mutate_list_during_iteration",
                        sub.lineno,
                        f"List '{iter_name}' is mutated via '.{sub.func.attr}()' on line {sub.lineno} while being iterated over.",
                        [iter_name, sub.func.attr],
                    )
                    break

        # Flag range(1, 5) specifically (off-by-one when summing 1..5 inclusive) without blocking range(1, 6)
        if (
            isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
            and len(node.iter.args) == 2
            and isinstance(node.iter.args[0], ast.Constant)
            and node.iter.args[0].value == 1
            and isinstance(node.iter.args[1], ast.Constant)
            and node.iter.args[1].value == 5
        ):
            self._add(
                "range_inclusive_expectation",
                node.lineno,
                f"range(1, 5) on line {node.lineno} stops at 4 rather than 5.",
            )

        if target_name:
            self.loop_stack.append(target_name)
        self._check_statement_sequence(node.body)
        self.generic_visit(node)
        if target_name:
            self.loop_stack.pop()

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.value, ast.Name)
            and isinstance(node.slice, ast.Call)
            and isinstance(node.slice.func, ast.Name)
            and node.slice.func.id == "len"
            and len(node.slice.args) == 1
            and isinstance(node.slice.args[0], ast.Name)
            and node.slice.args[0].id == node.value.id
        ):
            self._add(
                "index_at_exact_length",
                node.lineno,
                f"Indexing '{node.value.id}[len({node.value.id})]' on line {node.lineno} exceeds the last valid index (len - 1).",
                [node.value.id],
            )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.metrics["functions"] += 1
        self.metrics["statements"] += 1

        for default in node.args.defaults + [d for d in node.args.kw_defaults if d is not None]:
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                self._add(
                    "mutable_default_argument",
                    node.lineno,
                    f"Function '{node.name}' on line {node.lineno} uses a mutable default argument ({type(default).__name__}).",
                    [node.name],
                )
                break

        param_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
        global_decls: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                global_decls.update(sub.names)

        assigned_locals: set[str] = set()
        for stmt in node.body:
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                name = stmt.target.id
                if name in self.module_assigned and name not in param_names and name not in global_decls and name not in assigned_locals:
                    self._add(
                        "unbound_local_reassignment",
                        stmt.lineno,
                        f"Function '{node.name}' updates outer variable '{name}' on line {stmt.lineno} without passing it as a parameter or declaring global.",
                        [node.name, name],
                    )
            elif isinstance(stmt, ast.Assign):
                rhs_names = {nd.id for nd in ast.walk(stmt.value) if isinstance(nd, ast.Name)}
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        name = t.id
                        if (
                            name in rhs_names
                            and name in self.module_assigned
                            and name not in param_names
                            and name not in global_decls
                            and name not in assigned_locals
                        ):
                            self._add(
                                "unbound_local_reassignment",
                                stmt.lineno,
                                f"Function '{node.name}' reads and reassigns outer variable '{name}' on line {stmt.lineno}, triggering UnboundLocalError.",
                                [node.name, name],
                            )
                        assigned_locals.add(name)

        self_calls = [
            sub
            for sub in ast.walk(node)
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == node.name
        ]
        if self_calls:
            has_branch = any(isinstance(sub, (ast.If, ast.IfExp, ast.Match)) for sub in ast.walk(node))
            if not has_branch:
                self._add(
                    "recursion_missing_base_case",
                    node.lineno,
                    f"Recursive function '{node.name}' on line {node.lineno} calls itself without any conditional base case.",
                    [node.name],
                )

        if node.name in self.print_only_funcs:
            called_in_assign = any(
                isinstance(sub, ast.Assign)
                and isinstance(sub.value, ast.Call)
                and isinstance(sub.value.func, ast.Name)
                and sub.value.func.id == node.name
                for sub in ast.walk(self.tree)
            )
            if called_in_assign:
                self._add(
                    "function_prints_instead_of_returns",
                    node.lineno,
                    f"Function '{node.name}' prints its output instead of returning a value.",
                    [node.name],
                )

        self._check_statement_sequence(node.body)
        self.generic_visit(node)


class ASTExtractor:
    """Algorithm I: Safe, zero-execution structural misconception and concept extractor using ast.parse."""

    def extract(self, raw_code: str) -> ExtractionResult:
        if not raw_code or not raw_code.strip():
            return ExtractionResult(
                syntax_valid=False,
                syntax_error="No Python code submitted.",
                syntax_error_line=1,
            )

        try:
            tree = ast.parse(raw_code)
        except SyntaxError as exc:
            features = self._diagnose_syntax_error(raw_code, exc)
            return ExtractionResult(
                syntax_valid=False,
                syntax_error=f"{exc.msg} (line {exc.lineno or 1})",
                syntax_error_line=exc.lineno or 1,
                feature_vectors=features,
            )

        visitor = _MisconceptionVisitor(tree)
        visitor.analyze()
        return ExtractionResult(
            syntax_valid=True,
            feature_vectors=visitor.features,
            metrics=visitor.metrics,
        )

    def extract_concepts(self, raw_code: str) -> dict[str, Any]:
        """Map all Python constructs present in arbitrary code onto CURRICULUM_DAG nodes + stdlib imports."""
        try:
            tree = ast.parse(raw_code or "")
        except SyntaxError:
            return {"syntax_valid": False, "dag_nodes": [], "imports": []}

        found: dict[str, str] = {}
        imports: list[str] = []
        list_vars: set[str] = set()
        module_vars: set[str] = set()

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        module_vars.add(t.id)
                        if isinstance(stmt.value, ast.List):
                            list_vars.add(t.id)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name not in imports:
                        imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module not in imports:
                    imports.append(node.module)
            elif isinstance(node, (ast.Assign, ast.AugAssign)):
                found.setdefault("N01_VARS_ASSIGN", "Variable assignment")
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    if isinstance(node.value, ast.Name) and node.value.id in list_vars:
                        found.setdefault("N07_ALIASING_MUTABILITY", "Reference aliasing between list names")
                    elif isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr in {"copy", "deepcopy"}:
                        found.setdefault("N07_ALIASING_MUTABILITY", "Explicit object copy")
                    elif isinstance(node.value, ast.Subscript) and isinstance(node.value.slice, ast.Slice):
                        found.setdefault("N07_ALIASING_MUTABILITY", "Slice copy of sequence")
            elif isinstance(node, ast.BinOp):
                found.setdefault("N02_TYPES_EXPRESSIONS", "Expressions & operators")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"int", "float", "str", "bool", "input"}:
                found.setdefault("N02_TYPES_EXPRESSIONS", f"Type conversion / {node.func.id}()")
            elif isinstance(node, (ast.If, ast.IfExp, ast.BoolOp, ast.Compare)):
                found.setdefault("N03_BOOLEAN_CONDITIONALS", "Conditional logic & comparisons")
            elif isinstance(node, ast.While):
                found.setdefault("N04_WHILE_LOOPS", "Condition-controlled while loop")
            elif isinstance(node, ast.For):
                found.setdefault("N05_FOR_LOOPS_RANGE", "Count/sequence for loop")
            elif isinstance(node, (ast.List, ast.ListComp, ast.Subscript)):
                found.setdefault("N06_LISTS_INDEXING", "Lists & indexing")
            elif isinstance(node, ast.FunctionDef):
                found.setdefault("N08_FUNCTIONS_RETURN", f"Function definition ({node.name})")
                # Check scope usage
                param_names = {a.arg for a in node.args.args}
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Global, ast.Nonlocal)):
                        found.setdefault("N09_SCOPE_LEGB", "Explicit global/nonlocal scope")
                    elif isinstance(sub, ast.Name) and sub.id in module_vars and sub.id not in param_names:
                        found.setdefault("N09_SCOPE_LEGB", "Outer scope reference inside function")
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == node.name:
                        found.setdefault("N10_RECURSION_BASE", f"Recursive call to {node.name}")

        ordered_ids = [
            "N01_VARS_ASSIGN",
            "N02_TYPES_EXPRESSIONS",
            "N03_BOOLEAN_CONDITIONALS",
            "N04_WHILE_LOOPS",
            "N05_FOR_LOOPS_RANGE",
            "N06_LISTS_INDEXING",
            "N07_ALIASING_MUTABILITY",
            "N08_FUNCTIONS_RETURN",
            "N09_SCOPE_LEGB",
            "N10_RECURSION_BASE",
        ]
        dag_nodes = [
            {
                "node_id": nid,
                "short_name": SHORT_CONCEPT_NAMES[nid],
                "evidence": found[nid],
            }
            for nid in ordered_ids
            if nid in found
        ]
        return {"syntax_valid": True, "dag_nodes": dag_nodes, "imports": imports}

    def _diagnose_syntax_error(self, raw_code: str, exc: SyntaxError) -> list[DetectedFeature]:
        """Map common novice SyntaxErrors to known CS1 misconceptions safely."""
        features: list[DetectedFeature] = []
        line_no = exc.lineno or 1
        lines = raw_code.splitlines()
        offending = lines[line_no - 1].strip() if 0 <= line_no - 1 < len(lines) else ""
        msg_lower = (exc.msg or "").lower()

        if "cannot assign to literal" in msg_lower or "cannot assign to expression" in msg_lower:
            features.append(
                DetectedFeature(
                    pattern="syntax_assign_to_literal",
                    line=line_no,
                    detail=f"Line {line_no} attempts to assign to a literal or expression ('{offending}').",
                )
            )
        elif re.match(r"^(if|elif|while)\b.*[^=!<>]=[^=]", offending):
            features.append(
                DetectedFeature(
                    pattern="syntax_assign_in_condition",
                    line=line_no,
                    detail=f"Line {line_no} uses '=' instead of '==' inside a conditional header ('{offending}').",
                )
            )
        return features
