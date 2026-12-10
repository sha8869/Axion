"""MissionValidator: Pure static AST verification for all 10 Core CS1 curriculum missions."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
from typing import Any

INPLACE_LIST_METHODS = {"append", "extend", "insert", "remove", "sort", "reverse", "clear", "pop"}


@dataclass
class MissionCheckResult:
    """Outcome of verifying whether submitted Python code satisfies a CS1 node's mission."""

    satisfied: bool
    node_id: str
    missing_requirements: list[str] = field(default_factory=list)
    socratic_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MissionValidator:
    """
    Pure static Python AST validator (zero code execution) ensuring learners actually
    implement the required CS1 construct for each of the 10 curriculum nodes before
    mastery advancement is granted.
    """

    def validate(self, raw_code: str, node_id: str) -> MissionCheckResult:
        if not raw_code or not raw_code.strip():
            return MissionCheckResult(
                satisfied=False,
                node_id=node_id,
                missing_requirements=["No code submitted."],
                socratic_hint="Your workbench is empty. Start by writing a short solution that directly addresses the mission prompt.",
            )

        try:
            tree = ast.parse(raw_code)
        except SyntaxError:
            return MissionCheckResult(
                satisfied=False,
                node_id=node_id,
                missing_requirements=["Code has a syntax error."],
                socratic_hint="Fix the syntax issue first so Python can parse your solution structure.",
            )

        handlers = {
            "N01_VARS_ASSIGN": self._check_n01_vars_assign,
            "N02_TYPES_EXPRESSIONS": self._check_n02_types_expressions,
            "N03_BOOLEAN_CONDITIONALS": self._check_n03_boolean_conditionals,
            "N04_WHILE_LOOPS": self._check_n04_while_loops,
            "N05_FOR_LOOPS_RANGE": self._check_n05_for_loops_range,
            "N06_LISTS_INDEXING": self._check_n06_lists_indexing,
            "N07_ALIASING_MUTABILITY": self._check_n07_aliasing_mutability,
            "N08_FUNCTIONS_RETURN": self._check_n08_functions_return,
            "N09_SCOPE_LEGB": self._check_n09_scope_legb,
            "N10_RECURSION_BASE": self._check_n10_recursion_base,
        }
        handler = handlers.get(node_id)
        if not handler:
            return MissionCheckResult(satisfied=True, node_id=node_id)
        return handler(tree)

    # ------------------------------------------------------------------
    # N01: Variables — Symbolic data-flow verification of a true swap
    # ------------------------------------------------------------------
    def _check_n01_vars_assign(self, tree: ast.Module) -> MissionCheckResult:
        """
        Verify at least two distinct variables are initialized AND swapped via:
        - Idiomatic Python tuple unpacking (a, b = b, a), OR
        - A mathematically valid 3-step temporary-variable swap (tmp = a; a = b; b = tmp)
          verified via symbolic data-flow across statements.
        """
        initial_symbol: dict[str, str] = {}
        current_val: dict[str, str] = {}
        seq_counter = 0

        def next_sym(name: str) -> str:
            nonlocal seq_counter
            seq_counter += 1
            return f"__INIT_{name}_{seq_counter}"

        for stmt in tree.body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                continue
            target = stmt.targets[0]
            value = stmt.value

            # Tuple/list unpacking: x, y = v1, v2
            if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
                if len(target.elts) == len(value.elts) and all(isinstance(e, ast.Name) for e in target.elts):
                    rhs_resolved: list[str] = []
                    for v in value.elts:
                        if isinstance(v, ast.Name) and v.id in current_val:
                            rhs_resolved.append(current_val[v.id])
                        else:
                            rhs_resolved.append(next_sym("expr"))
                    for t_node, sym in zip(target.elts, rhs_resolved):
                        assert isinstance(t_node, ast.Name)
                        if t_node.id not in initial_symbol and not sym.startswith("__INIT_"):
                            initial_symbol[t_node.id] = sym
                        elif t_node.id not in initial_symbol:
                            initial_symbol[t_node.id] = sym
                        current_val[t_node.id] = sym
            elif isinstance(target, ast.Name):
                t_name = target.id
                if isinstance(value, ast.Name) and value.id in current_val:
                    current_val[t_name] = current_val[value.id]
                else:
                    sym = next_sym(t_name)
                    if t_name not in initial_symbol:
                        initial_symbol[t_name] = sym
                    current_val[t_name] = sym

        # Check if any pair of distinct initialized variables (x, y) swapped their initial values
        init_vars = list(initial_symbol.keys())
        swapped = False
        for i in range(len(init_vars)):
            for j in range(i + 1, len(init_vars)):
                v1, v2 = init_vars[i], init_vars[j]
                if (
                    initial_symbol[v1] != initial_symbol[v2]
                    and current_val.get(v1) == initial_symbol[v2]
                    and current_val.get(v2) == initial_symbol[v1]
                ):
                    swapped = True
                    break
            if swapped:
                break

        if swapped:
            return MissionCheckResult(satisfied=True, node_id="N01_VARS_ASSIGN")

        if len(init_vars) < 2:
            return MissionCheckResult(
                satisfied=False,
                node_id="N01_VARS_ASSIGN",
                missing_requirements=["Initialize at least two distinct variables and swap their values."],
                socratic_hint=(
                    "Your code parses cleanly, but it hasn't initialized two variables and exchanged their values yet. "
                    "After giving two variables starting values, how can you preserve one value while updating the other?"
                ),
            )

        return MissionCheckResult(
            satisfied=False,
            node_id="N01_VARS_ASSIGN",
            missing_requirements=["Variables are initialized but their values have not been swapped."],
            socratic_hint=(
                "You initialized your variables cleanly, but their values never actually trade places by the end of the program. "
                "How could you hold onto one value temporarily—or swap both bindings simultaneously—so neither original value is lost?"
            ),
        )

    # ------------------------------------------------------------------
    # N02: Data Types — Explicit type conversion used in an expression
    # ------------------------------------------------------------------
    def _check_n02_types_expressions(self, tree: ast.Module) -> MissionCheckResult:
        conv_funcs = {"int", "float", "str"}
        converted_vars: set[str] = set()
        used_in_expr = False
        has_conversion = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in conv_funcs
                    and len(node.value.args) >= 1
                ):
                    has_conversion = True
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            converted_vars.add(t.id)
                elif any(
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id in conv_funcs
                    and len(sub.args) >= 1
                    for sub in ast.walk(node.value)
                ):
                    has_conversion = True
                    if isinstance(node.value, (ast.BinOp, ast.JoinedStr, ast.Call)):
                        if isinstance(node.value, (ast.BinOp, ast.JoinedStr)):
                            used_in_expr = True

        # Check if any converted_var is used in a BinOp, AugAssign, JoinedStr, or another expression/call
        if converted_vars and not used_in_expr:
            for node in ast.walk(tree):
                if isinstance(node, (ast.BinOp, ast.JoinedStr)):
                    if any(isinstance(sub, ast.Name) and sub.id in converted_vars for sub in ast.walk(node)):
                        used_in_expr = True
                        break
                elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id in converted_vars:
                    used_in_expr = True
                    break

        if has_conversion and used_in_expr:
            return MissionCheckResult(satisfied=True, node_id="N02_TYPES_EXPRESSIONS")

        return MissionCheckResult(
            satisfied=False,
            node_id="N02_TYPES_EXPRESSIONS",
            missing_requirements=["Perform explicit type conversion and use the converted value in an expression."],
            socratic_hint=(
                "Your code has no syntax errors, but this mission asks you to convert a value's data type explicitly "
                "and then use that converted value in a calculation or expression. Which built-in conversion turns text digits into a number before you add to it?"
            ),
        )

    # ------------------------------------------------------------------
    # N03: Conditionals — ast.If with genuine Compare/BoolOp & body
    # ------------------------------------------------------------------
    def _check_n03_boolean_conditionals(self, tree: ast.Module) -> MissionCheckResult:
        for node in ast.walk(tree):
            if not isinstance(node, ast.If):
                continue
            test = node.test
            has_valid_test = False
            if isinstance(test, ast.Compare):
                has_valid_test = True
            elif isinstance(test, ast.BoolOp):
                # Ensure no truthy constant trap
                has_truthy_const = any(
                    isinstance(v, ast.Constant) and bool(v.value) is True
                    for v in test.values
                )
                if not has_truthy_const and any(isinstance(v, (ast.Compare, ast.Name, ast.UnaryOp)) for v in test.values):
                    has_valid_test = True
            elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                has_valid_test = True

            has_meaningful_body = any(
                isinstance(s, (ast.Assign, ast.AugAssign, ast.Return, ast.Expr))
                and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
                for s in node.body
            )
            if has_valid_test and has_meaningful_body:
                return MissionCheckResult(satisfied=True, node_id="N03_BOOLEAN_CONDITIONALS")

        return MissionCheckResult(
            satisfied=False,
            node_id="N03_BOOLEAN_CONDITIONALS",
            missing_requirements=["Include an if-statement with a valid comparison/boolean condition and an executable body."],
            socratic_hint=(
                "Your submission doesn't yet include a conditional branch testing a comparison or boolean expression. "
                "How would you structure an `if` check so Python only enters the branch when the variable genuinely matches one of the allowed values?"
            ),
        )

    # ------------------------------------------------------------------
    # N04: While Loops — Initialized condition var + mutation or guarded break
    # ------------------------------------------------------------------
    def _check_n04_while_loops(self, tree: ast.Module) -> MissionCheckResult:
        assigned_before: set[str] = set()

        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        assigned_before.add(t.id)
            elif isinstance(stmt, ast.While):
                cond_names = {n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)}
                mutated: set[str] = set()
                has_guarded_break = False
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign):
                        for t in sub.targets:
                            if isinstance(t, ast.Name):
                                mutated.add(t.id)
                    elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                        mutated.add(sub.target.id)
                    elif isinstance(sub, ast.If) and any(isinstance(x, ast.Break) for x in ast.walk(sub)):
                        has_guarded_break = True

                if cond_names and (cond_names & assigned_before) and ((cond_names & mutated) or has_guarded_break):
                    return MissionCheckResult(satisfied=True, node_id="N04_WHILE_LOOPS")
                if not cond_names and has_guarded_break:
                    return MissionCheckResult(satisfied=True, node_id="N04_WHILE_LOOPS")

        # Also check inside functions if the user wrapped it in a function
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            local_init = {a.arg for a in fn.args.args}
            for stmt in fn.body:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            local_init.add(t.id)
                elif isinstance(stmt, ast.While):
                    cond_names = {n.id for n in ast.walk(stmt.test) if isinstance(n, ast.Name)}
                    mutated = set()
                    has_guarded_break = False
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Assign):
                            for t in sub.targets:
                                if isinstance(t, ast.Name):
                                    mutated.add(t.id)
                        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
                            mutated.add(sub.target.id)
                        elif isinstance(sub, ast.If) and any(isinstance(x, ast.Break) for x in ast.walk(sub)):
                            has_guarded_break = True
                    if cond_names and (cond_names & local_init) and ((cond_names & mutated) or has_guarded_break):
                        return MissionCheckResult(satisfied=True, node_id="N04_WHILE_LOOPS")

        return MissionCheckResult(
            satisfied=False,
            node_id="N04_WHILE_LOOPS",
            missing_requirements=["Write a while loop whose condition variable is initialized before the loop and updated inside it."],
            socratic_hint=(
                "This mission requires a condition-controlled `while` loop that initializes its control variable beforehand "
                "and updates it inside the loop so it can eventually terminate. What starting value and update step will guide your loop to stop?"
            ),
        )

    # ------------------------------------------------------------------
    # N05: For Loops & Range — for over range(...) + pre-initialized accumulator
    # ------------------------------------------------------------------
    def _check_n05_for_loops_range(self, tree: ast.Module) -> MissionCheckResult:
        def check_block(stmts: list[ast.stmt]) -> tuple[bool, str | None]:
            init_before: set[str] = set()
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            init_before.add(t.id)
                elif isinstance(stmt, ast.For):
                    is_range = (
                        isinstance(stmt.iter, ast.Call)
                        and isinstance(stmt.iter.func, ast.Name)
                        and stmt.iter.func.id == "range"
                    )
                    if not is_range:
                        continue
                    # Reject unfixed range(1, 5) when summing 1..5 inclusive
                    if (
                        len(stmt.iter.args) == 2
                        and isinstance(stmt.iter.args[0], ast.Constant)
                        and stmt.iter.args[0].value == 1
                        and isinstance(stmt.iter.args[1], ast.Constant)
                        and stmt.iter.args[1].value == 5
                    ):
                        return False, (
                            "Your accumulator structure is close, but check the upper bound of your range call. "
                            "Does Python include the stop number itself, or stop one value short?"
                        )

                    # Verify an accumulator initialized BEFORE the loop is updated inside
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name) and sub.target.id in init_before:
                            return True, None
                        if isinstance(sub, ast.Assign):
                            rhs_names = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                            for t in sub.targets:
                                if isinstance(t, ast.Name) and t.id in init_before and t.id in rhs_names:
                                    return True, None
            return False, None

        ok, custom_hint = check_block(tree.body)
        if ok:
            return MissionCheckResult(satisfied=True, node_id="N05_FOR_LOOPS_RANGE")

        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            ok_fn, hint_fn = check_block(fn.body)
            if ok_fn:
                return MissionCheckResult(satisfied=True, node_id="N05_FOR_LOOPS_RANGE")
            if hint_fn:
                custom_hint = hint_fn

        return MissionCheckResult(
            satisfied=False,
            node_id="N05_FOR_LOOPS_RANGE",
            missing_requirements=["Use a for loop over range(...) with an accumulator initialized before the loop and updated inside."],
            socratic_hint=custom_hint
            or (
                "This mission asks for a `for` loop iterating over `range` while updating an accumulator variable "
                "that was initialized before the loop began. Where should your running total start so each pass builds on the previous one?"
            ),
        )

    # ------------------------------------------------------------------
    # N06: Lists — Initialize list + valid list operation (append/index/comp)
    # ------------------------------------------------------------------
    def _check_n06_lists_indexing(self, tree: ast.Module) -> MissionCheckResult:
        list_vars: set[str] = set()
        has_list_init = False
        has_valid_op = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if isinstance(node.value, ast.List) or (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "list"
                ):
                    has_list_init = True
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            list_vars.add(t.id)
                elif isinstance(node.value, ast.ListComp):
                    has_list_init = True
                    has_valid_op = True

        # Check standalone in-place method call (not assigned to a variable) or subscript indexing
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id in list_vars
                and node.value.func.attr in INPLACE_LIST_METHODS
            ):
                has_valid_op = True
                break
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in list_vars
            ):
                has_valid_op = True
                break

        if has_list_init and has_valid_op:
            return MissionCheckResult(satisfied=True, node_id="N06_LISTS_INDEXING")

        return MissionCheckResult(
            satisfied=False,
            node_id="N06_LISTS_INDEXING",
            missing_requirements=["Initialize a list and perform a valid in-place method call, indexing, or list filtering operation."],
            socratic_hint=(
                "Your code doesn't yet create a list and apply a valid list operation to it. "
                "How can you add a new item to a list in place without accidentally replacing the list variable with `None`?"
            ),
        )

    # ------------------------------------------------------------------
    # N07: Aliasing — Create list, make independent copy, mutate copy
    # ------------------------------------------------------------------
    def _check_n07_aliasing_mutability(self, tree: ast.Module) -> MissionCheckResult:
        list_vars: set[str] = set()
        copy_vars: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id
                val = node.value
                if isinstance(val, ast.List):
                    list_vars.add(tname)
                # .copy()
                elif (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Attribute)
                    and val.func.attr == "copy"
                    and isinstance(val.func.value, ast.Name)
                    and val.func.value.id in list_vars
                ):
                    copy_vars.add(tname)
                # list(orig)
                elif (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Name)
                    and val.func.id == "list"
                    and len(val.args) == 1
                    and isinstance(val.args[0], ast.Name)
                    and val.args[0].id in list_vars
                ):
                    copy_vars.add(tname)
                # orig[:]
                elif (
                    isinstance(val, ast.Subscript)
                    and isinstance(val.value, ast.Name)
                    and val.value.id in list_vars
                    and isinstance(val.slice, ast.Slice)
                ):
                    copy_vars.add(tname)
                # copy.deepcopy(orig) or copy.copy(orig) or deepcopy(orig)
                elif (
                    isinstance(val, ast.Call)
                    and len(val.args) == 1
                    and isinstance(val.args[0], ast.Name)
                    and val.args[0].id in list_vars
                    and (
                        (isinstance(val.func, ast.Attribute) and val.func.attr in {"copy", "deepcopy"})
                        or (isinstance(val.func, ast.Name) and val.func.id in {"copy", "deepcopy"})
                    )
                ):
                    copy_vars.add(tname)

        mutated_copy = False
        if copy_vars:
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in copy_vars
                    and node.func.attr in INPLACE_LIST_METHODS
                ):
                    mutated_copy = True
                    break
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id in copy_vars:
                            mutated_copy = True
                            break

        if list_vars and copy_vars and mutated_copy:
            return MissionCheckResult(satisfied=True, node_id="N07_ALIASING_MUTABILITY")

        return MissionCheckResult(
            satisfied=False,
            node_id="N07_ALIASING_MUTABILITY",
            missing_requirements=["Create a list, make an independent copy, and mutate the copy without aliasing."],
            socratic_hint=(
                "This mission requires starting with a list, creating a genuinely separate copy of it in memory, "
                "and then modifying that copy while leaving the original untouched. What operation creates a fresh list copy instead of a second name pointing to the same list?"
            ),
        )

    # ------------------------------------------------------------------
    # N08: Functions — FunctionDef with non-None Return AND call in module
    # ------------------------------------------------------------------
    def _check_n08_functions_return(self, tree: ast.Module) -> MissionCheckResult:
        returning_funcs: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                has_return_val = any(
                    isinstance(sub, ast.Return) and sub.value is not None
                    for sub in ast.walk(node)
                )
                if has_return_val:
                    returning_funcs.add(node.name)

        called_funcs: set[str] = set()
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in returning_funcs:
                    called_funcs.add(sub.func.id)

        if returning_funcs and called_funcs:
            return MissionCheckResult(satisfied=True, node_id="N08_FUNCTIONS_RETURN")

        if returning_funcs and not called_funcs:
            return MissionCheckResult(
                satisfied=False,
                node_id="N08_FUNCTIONS_RETURN",
                missing_requirements=["Invoke your defined function to use its returned value."],
                socratic_hint=(
                    "You defined a function that returns a value, which is half the mission! "
                    "Now how do you invoke that function from your program so its returned value is actually produced?"
                ),
            )

        return MissionCheckResult(
            satisfied=False,
            node_id="N08_FUNCTIONS_RETURN",
            missing_requirements=["Define a function with a non-None return value and call it."],
            socratic_hint=(
                "This mission requires defining a function that hands a computed value back to its caller using a return statement, "
                "and then calling that function. How does sending a value back differ from displaying it?"
            ),
        )

    # ------------------------------------------------------------------
    # N09: Scope — FunctionDef accepting parameter (or global) returning updated value
    # ------------------------------------------------------------------
    def _check_n09_scope_legb(self, tree: ast.Module) -> MissionCheckResult:
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            has_params = len(node.args.args) + len(node.args.kwonlyargs) >= 1
            has_global = any(isinstance(sub, ast.Global) for sub in ast.walk(node))
            has_return_val = any(
                isinstance(sub, ast.Return) and sub.value is not None
                for sub in ast.walk(node)
            )
            if (has_params or has_global) and has_return_val:
                return MissionCheckResult(satisfied=True, node_id="N09_SCOPE_LEGB")

        return MissionCheckResult(
            satisfied=False,
            node_id="N09_SCOPE_LEGB",
            missing_requirements=["Define a function that accepts a parameter (or declares global) and returns an updated value."],
            socratic_hint=(
                "This mission focuses on variable scope inside function call frames. "
                "How can you pass the value into your function cleanly as an input parameter—or explicitly declare its scope—and return the updated result?"
            ),
        )

    # ------------------------------------------------------------------
    # N10: Recursion — Self-calling FunctionDef + conditional non-recursive base case
    # ------------------------------------------------------------------
    def _check_n10_recursion_base(self, tree: ast.Module) -> MissionCheckResult:
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            fn_name = node.name

            def calls_self(sub: ast.AST) -> bool:
                return any(
                    isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id == fn_name
                    for c in ast.walk(sub)
                )

            if not calls_self(node):
                continue

            has_base_case = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.If):
                    # Check if either if-body or orelse has a non-recursive return
                    for branch in (sub.body, sub.orelse):
                        for b_stmt in branch:
                            if isinstance(b_stmt, ast.Return) and b_stmt.value is not None and not calls_self(b_stmt):
                                has_base_case = True
                                break
                elif isinstance(sub, ast.IfExp):
                    if not calls_self(sub.body) or not calls_self(sub.orelse):
                        has_base_case = True

            if has_base_case:
                return MissionCheckResult(satisfied=True, node_id="N10_RECURSION_BASE")

        return MissionCheckResult(
            satisfied=False,
            node_id="N10_RECURSION_BASE",
            missing_requirements=["Define a recursive function with a conditional non-recursive base case return."],
            socratic_hint=(
                "This mission requires a recursive function that calls itself for smaller inputs AND has a conditional base case "
                "that returns directly without making another recursive call. At what input should the recursion stop?"
            ),
        )
