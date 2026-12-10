"""Seed script populating CURRICULUM_DAG and AST_TAXONOMY with research-backed CS1 Python misconceptions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.database import db_session, init_db

SHORT_CONCEPT_NAMES: dict[str, str] = {
    "N01_VARS_ASSIGN": "Variables",
    "N02_TYPES_EXPRESSIONS": "Data Types",
    "N03_BOOLEAN_CONDITIONALS": "Conditionals",
    "N04_WHILE_LOOPS": "While Loops",
    "N05_FOR_LOOPS_RANGE": "For Loops",
    "N06_LISTS_INDEXING": "Lists",
    "N07_ALIASING_MUTABILITY": "Aliasing",
    "N08_FUNCTIONS_RETURN": "Functions",
    "N09_SCOPE_LEGB": "Scope",
    "N10_RECURSION_BASE": "Recursion",
}

CURRICULUM_NODES: list[dict[str, Any]] = [
    {
        "node_id": "N01_VARS_ASSIGN",
        "concept_name": "Variables & Assignment Semantics",
        "prerequisite_node_id": None,
        "difficulty_order": 1,
        "learning_objective": "Understand that assignment binds a name to an evaluated value on the right-hand side and overwrites prior bindings sequentially.",
        "starter_prompt": "Swap the values of two initialized variables `a = 10` and `b = 20` without losing either value.",
        "starter_code": "a = 10\nb = 20\na = b\nb = a\n",
        "target_concepts": "variable binding, sequential execution, value overwrite, right-to-left evaluation",
    },
    {
        "node_id": "N02_TYPES_EXPRESSIONS",
        "concept_name": "Data Types & Expression Evaluation",
        "prerequisite_node_id": "N01_VARS_ASSIGN",
        "difficulty_order": 2,
        "learning_objective": "Distinguish numeric vs. string types, integer vs. float division, and operator precedence.",
        "starter_prompt": "Convert `age_text = '19'` to a numeric type and calculate `next_age` in 5 years.",
        "starter_code": "age_text = '19'\nnext_age = age_text + 5\n",
        "target_concepts": "type coercion, int vs str, input() return type, expression evaluation",
    },
    {
        "node_id": "N03_BOOLEAN_CONDITIONALS",
        "concept_name": "Boolean Logic & Conditional Branching",
        "prerequisite_node_id": "N02_TYPES_EXPRESSIONS",
        "difficulty_order": 3,
        "learning_objective": "Write mutually exclusive branches with `if/elif/else` and properly structured compound boolean predicates.",
        "starter_prompt": "Check whether `choice` is either `'yes'` or `'y'` using a valid comparison expression, and set `status` accordingly.",
        "starter_code": "choice = 'no'\nif choice == 'yes' or 'y':\n    status = 'accepted'\n",
        "target_concepts": "boolean short-circuiting, chained vs compound comparisons, if-elif mutual exclusion",
    },
    {
        "node_id": "N04_WHILE_LOOPS",
        "concept_name": "Condition-Controlled Iteration (while)",
        "prerequisite_node_id": "N03_BOOLEAN_CONDITIONALS",
        "difficulty_order": 4,
        "learning_objective": "Ensure loop control variables are initialized before the loop and updated inside the loop body so termination is guaranteed.",
        "starter_prompt": "Count down from `n = 5` to `1` using a `while` loop that updates `n` inside the body so it terminates cleanly.",
        "starter_code": "n = 5\nwhile n > 0:\n    print(n)\n",
        "target_concepts": "loop invariant, termination condition, state update inside loop",
    },
    {
        "node_id": "N05_FOR_LOOPS_RANGE",
        "concept_name": "Count-Controlled Iteration (for & range)",
        "prerequisite_node_id": "N04_WHILE_LOOPS",
        "difficulty_order": 5,
        "learning_objective": "Understand half-open `range(start, stop)` bounds, accumulator initialization outside loops, and `break`/`continue` semantics.",
        "starter_prompt": "Sum the integers from 1 through 5 inclusive using a `for` loop over `range(...)` and an accumulator initialized before the loop.",
        "starter_code": "for i in range(1, 5):\n    total = 0\n    total = total + i\n",
        "target_concepts": "range stop exclusion, accumulator pattern, loop variable binding",
    },
    {
        "node_id": "N06_LISTS_INDEXING",
        "concept_name": "Lists, Indexing & In-Place Mutation",
        "prerequisite_node_id": "N05_FOR_LOOPS_RANGE",
        "difficulty_order": 6,
        "learning_objective": "Use 0-based indexing safely, avoid mutating a list while iterating over it, and distinguish in-place methods from value-returning functions.",
        "starter_prompt": "Append `40` to `scores = [10, 20, 30]` in place without overwriting `scores` with `None`.",
        "starter_code": "scores = [10, 20, 30]\nscores = scores.append(40)\n",
        "target_concepts": "0-based indexing, in-place None return, safe list filtering",
    },
    {
        "node_id": "N07_ALIASING_MUTABILITY",
        "concept_name": "Object References, Aliasing & Mutability",
        "prerequisite_node_id": "N06_LISTS_INDEXING",
        "difficulty_order": 7,
        "learning_objective": "Recognize that assigning a mutable object binds two names to the same heap object rather than copying it.",
        "starter_prompt": "Create an independent copy of `original = [1, 2, 3]` named `backup`, then mutate `backup` without altering `original`.",
        "starter_code": "original = [1, 2, 3]\nbackup = original\nbackup.append(99)\n",
        "target_concepts": "heap references, aliasing vs shallow copy, mutable vs immutable objects",
    },
    {
        "node_id": "N08_FUNCTIONS_RETURN",
        "concept_name": "Functions, Parameters & Return Values",
        "prerequisite_node_id": "N05_FOR_LOOPS_RANGE",
        "difficulty_order": 8,
        "learning_objective": "Distinguish `return` (sending a value back to the caller) from `print` (displaying text), and avoid mutable default parameters.",
        "starter_prompt": "Write a function `double_value(x)` that returns twice `x`, then call it and capture the returned value.",
        "starter_code": "def double_value(x):\n    print(x * 2)\n\nresult = double_value(7)\n",
        "target_concepts": "return vs print, None return value, default argument evaluation time",
    },
    {
        "node_id": "N09_SCOPE_LEGB",
        "concept_name": "Variable Scope & Call Frames (LEGB)",
        "prerequisite_node_id": "N08_FUNCTIONS_RETURN",
        "difficulty_order": 9,
        "learning_objective": "Understand local vs. global frames, parameter passing, and why reassigning a variable inside a function creates a local binding.",
        "starter_prompt": "Write a function `increment(count)` that accepts a parameter (or declares `global`) and returns the incremented value without raising `UnboundLocalError`.",
        "starter_code": "count = 0\ndef increment():\n    count = count + 1\n    return count\n",
        "target_concepts": "LEGB lookup, UnboundLocalError, pure functions vs global state",
    },
    {
        "node_id": "N10_RECURSION_BASE",
        "concept_name": "Recursion & Base-Case Termination",
        "prerequisite_node_id": "N09_SCOPE_LEGB",
        "difficulty_order": 10,
        "learning_objective": "Structure recursive functions with an explicit base case and a recursive call that moves strictly toward that base case.",
        "starter_prompt": "Write a recursive `factorial(n)` function with an explicit conditional base case that terminates cleanly when `n <= 1`.",
        "starter_code": "def factorial(n):\n    return n * factorial(n - 1)\n",
        "target_concepts": "base case, call stack unwinding, structural progress toward termination",
    },
]


AST_TAXONOMY_SEED: list[dict[str, Any]] = [
    # --- N01: Variables & Assignment ---
    {
        "misconception_id": "M01_SWAP_OVERWRITE",
        "node_id": "N01_VARS_ASSIGN",
        "category": "Variables & Assignment",
        "title": "Direct Swap Without Temporary Storage",
        "ast_target_pattern": "swap_overwrite_without_temp",
        "misconception_description": "Assumes assigning `a = b` followed by `b = a` exchanges both values simultaneously rather than overwriting `a` first.",
        "correct_mental_model": "Python executes statements strictly top-to-bottom. Once `a = b` runs, `a`'s original value is lost unless preserved first (or unpacked simultaneously via a tuple).",
        "socratic_baseline": "Trace your two assignment lines one at a time on paper. Right after the first assignment finishes, what value is stored in the first variable, and is its original value still anywhere in memory?",
        "visual_trigger": "memory_swap_overwrite",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon (AssignCompares / Sequential Overwrite)",
    },
    {
        "misconception_id": "M02_REVERSE_ASSIGNMENT",
        "node_id": "N01_VARS_ASSIGN",
        "category": "Variables & Assignment",
        "title": "Reversed Assignment Direction (Value on Left)",
        "ast_target_pattern": "syntax_assign_to_literal",
        "misconception_description": "Treats `=` as symmetric mathematical equality (e.g., `5 = x` or `a + b = c`) instead of directional binding from right to left.",
        "correct_mental_model": "In Python, `=` evaluates the expression on the right-hand side and binds the resulting object to the target name on the left-hand side.",
        "socratic_baseline": "In math, equations work equally well from left to right or right to left, but Python's assignment operator has a strict direction. Which side must hold the variable name receiving the new value?",
        "visual_trigger": "assignment_direction_arrow",
        "severity": 3,
        "source_reference": "PD4CS (M&C2, M&C6); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M03_DEAD_OVERWRITE",
        "node_id": "N01_VARS_ASSIGN",
        "category": "Variables & Assignment",
        "title": "Sequential Variable Overwrite (Multiple History Belief)",
        "ast_target_pattern": "sequential_dead_overwrite",
        "misconception_description": "Believes a variable retains a history of previous values when reassigned consecutively without reading the prior value.",
        "correct_mental_model": "A variable name points to only one object at a time; reassigning it immediately replaces the previous binding unless the old value was used or stored elsewhere.",
        "socratic_baseline": "You assigned a value to the same variable twice in a row without using the first value in between. What happens to the earlier value in memory when a variable is reassigned?",
        "visual_trigger": "memory_single_binding",
        "severity": 2,
        "source_reference": "ProgMiscon (VarHoldsMultipleValues); Sorva (2012)",
    },
    {
        "misconception_id": "M04_EQUALITY_FOR_ASSIGN",
        "node_id": "N01_VARS_ASSIGN",
        "category": "Variables & Assignment",
        "title": "Using `==` Comparison Instead of `=` Assignment",
        "ast_target_pattern": "standalone_equality_statement",
        "misconception_description": "Writes a bare comparison statement like `x == 5` expecting it to store a value into `x`.",
        "correct_mental_model": "`==` only tests whether two values are equal and produces a boolean (`True`/`False`) that is discarded unless used; `=` performs variable assignment.",
        "socratic_baseline": "Look closely at the operator you used on that standalone line. Does that symbol store a new value into the variable, or does it merely ask a yes-or-no question and throw away the answer?",
        "visual_trigger": "operator_assign_vs_compare",
        "severity": 3,
        "source_reference": "ProgMiscon (AssignCompares); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M05_FORMULA_STORAGE",
        "node_id": "N01_VARS_ASSIGN",
        "category": "Variables & Assignment",
        "title": "Self-Referential Update Omitted (Unused Expression)",
        "ast_target_pattern": "unused_arithmetic_expression",
        "misconception_description": "Writes a bare expression such as `x + 1` expecting `x` to update automatically in place without reassigning it.",
        "correct_mental_model": "Evaluating an arithmetic expression computes a new value, but it does not modify any existing variable unless you bind that result back to a variable name.",
        "socratic_baseline": "Your line computes a new number, but notice nothing is capturing that result. After Python evaluates that expression, does the original variable's stored value actually change?",
        "visual_trigger": "expression_vs_binding",
        "severity": 2,
        "source_reference": "PD4CS (M&C3, M&C5); ProgMiscon",
    },

    # --- N02: Types & Expressions ---
    {
        "misconception_id": "M06_STR_INT_MIX",
        "node_id": "N02_TYPES_EXPRESSIONS",
        "category": "Types & Expressions",
        "title": "Mixing String Literals and Numbers with `+`",
        "ast_target_pattern": "mixed_str_num_addition",
        "misconception_description": "Assumes Python automatically coerces strings and numbers together when using `+` (e.g., `'19' + 5`).",
        "correct_mental_model": "Python is strongly typed: `+` concatenates strings with strings or adds numbers with numbers, so you must explicitly convert types before combining them.",
        "socratic_baseline": "Check the data types on both sides of the plus operator. One side is text and the other is a number—how does Python decide whether `+` means addition or joining text?",
        "visual_trigger": "type_box_mismatch",
        "severity": 3,
        "source_reference": "PD4CS (M&C7); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M07_INPUT_AS_NUMBER",
        "node_id": "N02_TYPES_EXPRESSIONS",
        "category": "Types & Expressions",
        "title": "Assuming `input()` Returns a Number",
        "ast_target_pattern": "raw_input_arithmetic",
        "misconception_description": "Performs numeric arithmetic directly on the result of `input()` without converting it from a string.",
        "correct_mental_model": "`input()` always returns a string (`str`), even if the user types digits. Explicit conversion to an integer or float is required before arithmetic.",
        "socratic_baseline": "Even if a user types digits at the keyboard, what exact data type does Python's input function always hand back to your program before you do math on it?",
        "visual_trigger": "input_str_pipeline",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon",
    },
    {
        "misconception_id": "M08_SHADOW_BUILTIN",
        "node_id": "N02_TYPES_EXPRESSIONS",
        "category": "Types & Expressions",
        "title": "Shadowing Python Built-in Names",
        "ast_target_pattern": "shadowing_builtin_name",
        "misconception_description": "Assigns values to built-in names like `list`, `str`, `int`, `sum`, or `len`, breaking later calls to those built-in functions.",
        "correct_mental_model": "Built-in names live in Python's built-in namespace and can be accidentally masked by local variables of the same name, making the original built-in inaccessible.",
        "socratic_baseline": "Take a look at the variable name you chose—it matches a built-in Python tool. What might happen later in your program if you try to call that built-in tool after binding a value to its name?",
        "visual_trigger": "namespace_shadow_layers",
        "severity": 2,
        "source_reference": "ProgMiscon (Python Builtin Shadowing); CS1 Empirical Studies",
    },

    # --- N03: Boolean Logic & Conditionals ---
    {
        "misconception_id": "M09_OR_TRUTHY_TRAP",
        "node_id": "N03_BOOLEAN_CONDITIONALS",
        "category": "Boolean Logic & Conditionals",
        "title": "Natural-Language `or` Compound Comparison Trap",
        "ast_target_pattern": "boolean_or_constant_trap",
        "misconception_description": "Writes `if choice == 'yes' or 'y':` assuming `or` distributes the equality check across both literals.",
        "correct_mental_model": "`or` separates full boolean expressions. A non-empty string or non-zero number on the right side of `or` is always truthy, making the condition permanently `True`.",
        "socratic_baseline": "Python splits your condition around the word `or` into two separate tests. Look at the right-hand side all by itself: is it comparing your variable, or is it just a non-empty constant value?",
        "visual_trigger": "boolean_tree_truthy",
        "severity": 3,
        "source_reference": "ProgMiscon (ComparisonWithOr); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M10_ASSIGN_IN_COND",
        "node_id": "N03_BOOLEAN_CONDITIONALS",
        "category": "Boolean Logic & Conditionals",
        "title": "Assignment Operator `=` Inside Conditional Test",
        "ast_target_pattern": "syntax_assign_in_condition",
        "misconception_description": "Uses single `=` instead of `==` inside an `if` or `while` condition.",
        "correct_mental_model": "Conditional headers require an expression that evaluates to a boolean truth value; equality checks use `==`, whereas `=` is reserved for assignment statements.",
        "socratic_baseline": "Inside your condition header, are you trying to assign a new value to the variable or test whether it matches a target value? Which operator performs a comparison?",
        "visual_trigger": "condition_operator_check",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon",
    },
    {
        "misconception_id": "M11_INDEPENDENT_IFS",
        "node_id": "N03_BOOLEAN_CONDITIONALS",
        "category": "Boolean Logic & Conditionals",
        "title": "Independent `if` Chain Instead of Mutually Exclusive `elif`",
        "ast_target_pattern": "consecutive_overlapping_ifs",
        "misconception_description": "Uses multiple back-to-back `if` statements testing the same variable and assigning the same output variable, expecting only one branch to execute.",
        "correct_mental_model": "Separate `if` statements are evaluated independently in sequence, so later matching conditions can overwrite earlier results; `elif` enforces mutual exclusion.",
        "socratic_baseline": "Suppose your variable satisfies the first condition—will Python skip the next `if` statement below it, or will it check that condition too and potentially overwrite your result?",
        "visual_trigger": "branch_flow_if_vs_elif",
        "severity": 2,
        "source_reference": "Conditionals & Loops Taxonomy (2026); Sleeman et al. (1986)",
    },
    {
        "misconception_id": "M12_REDUNDANT_BOOL_COMPARE",
        "node_id": "N03_BOOLEAN_CONDITIONALS",
        "category": "Boolean Logic & Conditionals",
        "title": "Testing `if flag == True` or Identical Branches",
        "ast_target_pattern": "identical_if_else_branches",
        "misconception_description": "Writes conditional branches whose `if` and `else` bodies perform the exact same action, indicating confusion about how branching alters control flow.",
        "correct_mental_model": "A conditional statement should execute distinct logic paths depending on whether its boolean predicate evaluates to `True` or `False`.",
        "socratic_baseline": "Compare what happens when your condition is true versus when it is false. If both branches perform the exact same action, what decision is the conditional actually making?",
        "visual_trigger": "branch_path_comparison",
        "severity": 2,
        "source_reference": "Conditionals & Loops Taxonomy (2026)",
    },

    # --- N04: While Loops ---
    {
        "misconception_id": "M13_INFINITE_WHILE",
        "node_id": "N04_WHILE_LOOPS",
        "category": "While Loops",
        "title": "Missing Loop Variable Update (Infinite `while` Loop)",
        "ast_target_pattern": "while_missing_state_update",
        "misconception_description": "Writes a `while` condition using a variable that is never modified inside the loop body (and has no `break`), assuming the condition updates automatically.",
        "correct_mental_model": "A `while` loop re-evaluates its condition before every iteration; unless the loop body changes the state referenced in the condition (or breaks out), the loop runs forever.",
        "socratic_baseline": "Look at the variable being tested in your `while` header, then scan every line indented inside the loop. What changes that variable's value so the condition can eventually become false?",
        "visual_trigger": "while_loop_state_cycle",
        "severity": 3,
        "source_reference": "Conditionals & Loops Taxonomy (2026); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M14_WHILE_LOOP_AS_IF",
        "node_id": "N04_WHILE_LOOPS",
        "category": "While Loops",
        "title": "Unconditional `break` or `return` on First Iteration (Loop-as-If)",
        "ast_target_pattern": "loop_unconditional_exit",
        "misconception_description": "Places an unconditional `break` or `return` directly inside a loop body, causing it to execute at most once like an `if` statement.",
        "correct_mental_model": "An unconditional `break` or `return` immediately exits the loop on the very first pass. Exit statements inside loops almost always belong inside a conditional guard.",
        "socratic_baseline": "Trace the very first pass through your loop body from top to bottom. When Python hits the exit statement unconditionally at the end of pass one, can the loop ever reach a second iteration?",
        "visual_trigger": "loop_early_exit_trace",
        "severity": 3,
        "source_reference": "Conditionals & Loops Taxonomy (2026) ('loop is if'); ProgMiscon",
    },

    # --- N05: For Loops & Range ---
    {
        "misconception_id": "M15_ACCUMULATOR_RESET",
        "node_id": "N05_FOR_LOOPS_RANGE",
        "category": "For Loops & Range",
        "title": "Resetting Accumulator Inside the Loop Body",
        "ast_target_pattern": "accumulator_initialized_inside_loop",
        "misconception_description": "Initializes a sum or counter variable (e.g., `total = 0` or `password = ''`) inside the loop body, wiping out accumulated progress on every iteration.",
        "correct_mental_model": "An accumulator must be initialized once *before* the loop begins so each iteration builds on the value carried forward from the previous iteration.",
        "socratic_baseline": "Trace what happens to your accumulator variable at the start of the second and third loop iterations. If it gets set back to its starting value inside the loop, what will it hold when the loop finishes?",
        "visual_trigger": "loop_accumulator_trace",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon (LoopAccumulatorReset)",
    },
    {
        "misconception_id": "M16_RANGE_OFF_BY_ONE",
        "node_id": "N05_FOR_LOOPS_RANGE",
        "category": "For Loops & Range",
        "title": "Assuming `range(start, stop)` Includes `stop`",
        "ast_target_pattern": "range_inclusive_expectation",
        "misconception_description": "Treats `range(1, N)` as inclusive of `N`, missing the final boundary value (off-by-one misconception).",
        "correct_mental_model": "Python's `range(start, stop)` generates integers starting at `start` and stopping at `stop - 1` (half-open interval `[start, stop)`).",
        "socratic_baseline": "List the exact numbers Python produces for your `range` call from first to last. Does the second number inside `range` actually appear in that sequence, or does Python stop just before it?",
        "visual_trigger": "range_number_line",
        "severity": 2,
        "source_reference": "ProgMiscon (RangeIncludesStop); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M17_OVERWRITE_LOOP_VAR",
        "node_id": "N05_FOR_LOOPS_RANGE",
        "category": "For Loops & Range",
        "title": "Manually Incrementing `for` Loop Target Variable",
        "ast_target_pattern": "for_loop_manual_target_mutation",
        "misconception_description": "Reassigns or increments the `for`-loop control variable inside the body expecting it to skip or advance the iterator.",
        "correct_mental_model": "On every iteration, Python's `for` loop automatically rebinds the loop variable to the next item from the iterable, discarding any manual reassignment made during the previous pass.",
        "socratic_baseline": "In a Python `for` loop, who is in charge of picking the next value of the loop variable at the top of each round—your assignment inside the body, or the sequence itself?",
        "visual_trigger": "for_iterator_rebinding",
        "severity": 2,
        "source_reference": "Conditionals & Loops Taxonomy (2026); ProgMiscon",
    },
    {
        "misconception_id": "M18_SHADOW_OUTER_LOOP_VAR",
        "node_id": "N05_FOR_LOOPS_RANGE",
        "category": "For Loops & Range",
        "title": "Nested Loops Reusing the Same Loop Variable Name",
        "ast_target_pattern": "nested_loop_same_target_var",
        "misconception_description": "Uses the same control variable name (e.g., `i`) in both an outer and inner `for` loop, causing the inner loop to overwrite the outer variable.",
        "correct_mental_model": "Nested loops share the same scope in Python; each loop level needs a distinct target variable name so the inner loop does not clobber the outer loop's current value.",
        "socratic_baseline": "Both your outer and inner loops use the exact same variable name. After the inner loop finishes its run, what value is left inside that variable if the outer loop tries to use it afterward?",
        "visual_trigger": "nested_loop_frame_clash",
        "severity": 3,
        "source_reference": "Conditionals & Loops Taxonomy (2026); Bastian & Mühling (2025)",
    },

    # --- N06: Lists & Indexing ---
    {
        "misconception_id": "M19_INPLACE_NONE_ASSIGN",
        "node_id": "N06_LISTS_INDEXING",
        "category": "Lists & Mutability",
        "title": "Assigning Result of In-Place List Method (`append`/`sort`/`reverse`)",
        "ast_target_pattern": "assign_inplace_list_method",
        "misconception_description": "Writes `lst = lst.append(x)` or `lst = lst.sort()` believing the method returns the modified list rather than mutating it in place and returning `None`.",
        "correct_mental_model": "Mutating list methods like `append`, `extend`, `sort`, and `reverse` modify the list object directly in memory and return `None`. Assigning their return value replaces your variable with `None`.",
        "socratic_baseline": "That list method changes the list directly in memory, so what value does it actually return to the left-hand side of your assignment? What will your variable point to right after that line runs?",
        "visual_trigger": "heap_inplace_none_return",
        "severity": 3,
        "source_reference": "ProgMiscon (Python In-Place Method Return); CS1 Python Misconceptions",
    },
    {
        "misconception_id": "M20_MUTATE_WHILE_ITERATING",
        "node_id": "N06_LISTS_INDEXING",
        "category": "Lists & Mutability",
        "title": "Mutating a List While Iterating Over It",
        "ast_target_pattern": "mutate_list_during_iteration",
        "misconception_description": "Calls `.remove()`, `.pop()`, or `.append()` on the same list currently being traversed by a `for` loop, causing skipped elements or infinite growth.",
        "correct_mental_model": "A list iterator advances by internal index position; removing items shifts remaining elements leftward so the next element gets skipped. Build a new list or iterate over a copy instead.",
        "socratic_baseline": "Imagine pointing at slot 1 of a list and removing the item there—every item after it slides one slot to the left. When the loop moves on to slot 2, which item did it just jump right over?",
        "visual_trigger": "list_index_shift_skip",
        "severity": 3,
        "source_reference": "ProgMiscon; CS1 Python Misconceptions",
    },
    {
        "misconception_id": "M21_INDEX_LEN_OOB",
        "node_id": "N06_LISTS_INDEXING",
        "category": "Lists & Mutability",
        "title": "1-Based Indexing Assumption (`lst[len(lst)]`)",
        "ast_target_pattern": "index_at_exact_length",
        "misconception_description": "Accesses `lst[len(lst)]` expecting the last element, forgetting that Python indices start at `0` and end at `len(lst) - 1`.",
        "correct_mental_model": "A list of length `N` has valid positive indices from `0` through `N - 1` (or negative index `-1` for the final element). Indexing at `N` raises `IndexError`.",
        "socratic_baseline": "If a list has 3 elements and Python starts counting positions at 0, what are the exact position numbers of the first and last elements? Is the length itself a valid position?",
        "visual_trigger": "list_zero_based_slots",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon",
    },

    # --- N07: Aliasing & Mutability ---
    {
        "misconception_id": "M22_LIST_ALIASING",
        "node_id": "N07_ALIASING_MUTABILITY",
        "category": "Aliasing & Mutability",
        "title": "Treating Mutable Assignment (`b = a`) as an Independent Copy",
        "ast_target_pattern": "mutable_list_aliasing",
        "misconception_description": "Assigns `b = a` for a list or dict and then mutates `b`, assuming `a` remains untouched.",
        "correct_mental_model": "Assignment in Python never copies objects—it binds another name to the exact same object in heap memory. Mutating through either alias changes the shared object.",
        "socratic_baseline": "When you wrote `b = a`, did Python build a second separate list in memory, or did it attach a second nametag to the very same list? What happens to `a` when you mutate `b`?",
        "visual_trigger": "heap_aliasing_pointers",
        "severity": 3,
        "source_reference": "ProgMiscon (AssignCopiesObject); Kaczmarczyk et al.; PD4CS (M&C4)",
    },
    {
        "misconception_id": "M23_STRING_IMMUTABLE_MUTATE",
        "node_id": "N07_ALIASING_MUTABILITY",
        "category": "Aliasing & Mutability",
        "title": "Ignoring Return Value of String Method (Mutability Assumption)",
        "ast_target_pattern": "ignored_string_method_call",
        "misconception_description": "Calls a string method like `s.upper()` or `s.replace(...)` as a standalone statement expecting it to modify `s` in place.",
        "correct_mental_model": "Strings are immutable in Python: string methods never alter the original string object; they create and return a brand-new string that must be assigned if you want to keep it.",
        "socratic_baseline": "Because Python strings cannot be changed in place, what does calling that string method actually produce—and where does that new text go if you don't assign it to a variable?",
        "visual_trigger": "immutable_string_copy",
        "severity": 2,
        "source_reference": "ProgMiscon (StringsAreMutable); CS1 Python Misconceptions",
    },

    # --- N08: Functions & Return ---
    {
        "misconception_id": "M24_PRINT_VS_RETURN",
        "node_id": "N08_FUNCTIONS_RETURN",
        "category": "Functions & Return",
        "title": "Confusing `print()` Output with `return` Value",
        "ast_target_pattern": "function_prints_instead_of_returns",
        "misconception_description": "Uses `print()` inside a function without a `return` statement, then assigns the function call to a variable expecting the printed value.",
        "correct_mental_model": "`print()` only writes text to the console for a human to read; a function without `return` hands back `None` to the caller.",
        "socratic_baseline": "Your function displays the answer on the screen, and your caller tries to save the function's result in a variable. If a function has no `return` statement, what value does the caller actually receive?",
        "visual_trigger": "function_console_vs_return_pipe",
        "severity": 3,
        "source_reference": "ProgMiscon (PrintReturnsValue); Qian & Lehman (2017)",
    },
    {
        "misconception_id": "M25_MUTABLE_DEFAULT_ARG",
        "node_id": "N08_FUNCTIONS_RETURN",
        "category": "Functions & Return",
        "title": "Using a Mutable Default Argument (`def f(items=[]):`)",
        "ast_target_pattern": "mutable_default_argument",
        "misconception_description": "Uses a mutable literal (`[]`, `{}`) as a default parameter value, assuming a fresh empty container is created on every function call.",
        "correct_mental_model": "Default argument values in Python are evaluated only *once* when the `def` statement runs, so every call that omits that argument shares and mutates the exact same container.",
        "socratic_baseline": "When does Python create that default container—every time you call the function, or just once when the function is defined? What happens if you call the function twice in a row?",
        "visual_trigger": "default_arg_shared_heap",
        "severity": 3,
        "source_reference": "ProgMiscon (Python MutableDefaultArg); Python Official FAQ",
    },
    {
        "misconception_id": "M26_UNREACHABLE_AFTER_RETURN",
        "node_id": "N08_FUNCTIONS_RETURN",
        "category": "Functions & Return",
        "title": "Code Placed After Unconditional `return`",
        "ast_target_pattern": "unreachable_code_after_return",
        "misconception_description": "Writes additional statements below an unconditional `return` inside the same block, expecting the function to keep executing.",
        "correct_mental_model": "Executing `return` immediately terminates the current function call and hands control back to the caller; any statements beneath it in the same block are unreachable.",
        "socratic_baseline": "Look at the lines placed below your `return` statement. As soon as Python reaches `return`, where does execution jump next—to the next line in the function, or back to whoever called it?",
        "visual_trigger": "call_frame_immediate_exit",
        "severity": 2,
        "source_reference": "ProgMiscon (ReturnContinuesExecution)",
    },

    # --- N09: Scope & LEGB ---
    {
        "misconception_id": "M27_UNBOUND_LOCAL_GLOBAL",
        "node_id": "N09_SCOPE_LEGB",
        "category": "Scope & LEGB",
        "title": "Reassigning an Outer Variable Inside a Function Without Parameter/Global",
        "ast_target_pattern": "unbound_local_reassignment",
        "misconception_description": "Reads and reassigns an outer module variable inside a function (`count = count + 1`), assuming it updates the outer variable seamlessly.",
        "correct_mental_model": "Any variable assigned inside a function body is treated as local throughout that entire function unless declared `global` or passed in as a parameter and returned. Reading it before local binding raises `UnboundLocalError`.",
        "socratic_baseline": "Because you assign to that variable inside the function, Python treats it as a brand-new local variable for the whole function. When Python tries to read its current value on the right-hand side first, does that local variable exist yet?",
        "visual_trigger": "scope_legb_frame_isolation",
        "severity": 3,
        "source_reference": "ProgMiscon (Python UnboundLocal); Qian & Lehman (2017)",
    },

    # --- N10: Recursion ---
    {
        "misconception_id": "M28_RECURSION_NO_BASE",
        "node_id": "N10_RECURSION_BASE",
        "category": "Recursion",
        "title": "Recursive Function Missing a Base Case",
        "ast_target_pattern": "recursion_missing_base_case",
        "misconception_description": "Defines a function that calls itself unconditionally without a terminating base case, leading to infinite recursion and `RecursionError`.",
        "correct_mental_model": "Every recursive function needs at least one conditional base case that returns directly without making another recursive call, plus a recursive step that moves closer to that base case.",
        "socratic_baseline": "Trace what happens if you call your recursive function with `n = 1`, then `0`, then `-1`. Which condition tells the function to stop calling itself and start returning answers back up the stack?",
        "visual_trigger": "recursion_call_stack_overflow",
        "severity": 3,
        "source_reference": "Qian & Lehman (2017); ProgMiscon (MissingBaseCase)",
    },
]


def seed_database(db_path: Path | str | None = None) -> dict[str, int]:
    """Initialize schema and upsert all CURRICULUM_DAG nodes and AST_TAXONOMY records."""
    resolved = init_db(db_path)
    with db_session(resolved) as conn:
        for node in CURRICULUM_NODES:
            conn.execute(
                """
                INSERT INTO CURRICULUM_DAG (
                    node_id, concept_name, prerequisite_node_id, difficulty_order,
                    learning_objective, starter_prompt, starter_code, target_concepts
                )
                VALUES (
                    :node_id, :concept_name, :prerequisite_node_id, :difficulty_order,
                    :learning_objective, :starter_prompt, :starter_code, :target_concepts
                )
                ON CONFLICT(node_id) DO UPDATE SET
                    concept_name = excluded.concept_name,
                    prerequisite_node_id = excluded.prerequisite_node_id,
                    difficulty_order = excluded.difficulty_order,
                    learning_objective = excluded.learning_objective,
                    starter_prompt = excluded.starter_prompt,
                    starter_code = excluded.starter_code,
                    target_concepts = excluded.target_concepts
                """,
                node,
            )

        for item in AST_TAXONOMY_SEED:
            conn.execute(
                """
                INSERT INTO AST_TAXONOMY (
                    misconception_id, node_id, category, title, ast_target_pattern,
                    misconception_description, correct_mental_model, socratic_baseline,
                    visual_trigger, severity, source_reference
                )
                VALUES (
                    :misconception_id, :node_id, :category, :title, :ast_target_pattern,
                    :misconception_description, :correct_mental_model, :socratic_baseline,
                    :visual_trigger, :severity, :source_reference
                )
                ON CONFLICT(misconception_id) DO UPDATE SET
                    node_id = excluded.node_id,
                    category = excluded.category,
                    title = excluded.title,
                    ast_target_pattern = excluded.ast_target_pattern,
                    misconception_description = excluded.misconception_description,
                    correct_mental_model = excluded.correct_mental_model,
                    socratic_baseline = excluded.socratic_baseline,
                    visual_trigger = excluded.visual_trigger,
                    severity = excluded.severity,
                    source_reference = excluded.source_reference
                """,
                item,
            )

        node_count = conn.execute("SELECT COUNT(*) FROM CURRICULUM_DAG").fetchone()[0]
        tax_count = conn.execute("SELECT COUNT(*) FROM AST_TAXONOMY").fetchone()[0]

    return {"curriculum_nodes": node_count, "taxonomy_entries": tax_count}


if __name__ == "__main__":
    counts = seed_database()
    print(f"Seeded MisTrack DB: {counts['curriculum_nodes']} DAG nodes, {counts['taxonomy_entries']} AST misconceptions.")
