#!/usr/bin/env python3
"""
main.py -- A complete command-line calculator.

Features
--------
- Safe evaluation: expressions are parsed with Python's `ast` module and only
  a whitelist of operators and math functions is allowed. It never calls the
  built-in eval(), so there is no arbitrary-code-execution risk.
- Arithmetic:  + - * / // % **  and unary minus, correct precedence, parentheses.
- Scientific functions: sin, cos, tan, asin, acos, atan, atan2, sinh, cosh,
  tanh, sqrt, cbrt, exp, log, log2, log10, pow, hypot, abs, round, floor, ceil,
  trunc, factorial, gcd, degrees, radians, max, min, velocity.
- Constants: pi, e, tau, inf.
- Memory: `ans` holds the last result; define your own with `x = 3`.
- Two modes:
      Interactive REPL:     python main.py
      One-shot evaluation:  python main.py "2 + 2 * 3"

Type `help` inside the REPL for the command list.
"""

import ast
import math
import operator
import sys


# --------------------------------------------------------------------------
# Whitelisted operators
# --------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


# --------------------------------------------------------------------------
# Whitelisted names: constants and functions
# --------------------------------------------------------------------------

def _cbrt(x):
    """Real cube root that also works for negative numbers."""
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _velocity(distance, time):
    """Speed as distance / time (unit-agnostic); time must be non-zero."""
    if time == 0:
        raise ValueError("time must be non-zero to compute velocity")
    return distance / time


_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}

_FUNCTIONS = {
    # trigonometry
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    # powers / roots / exponentials / logs
    "sqrt": math.sqrt, "cbrt": _cbrt, "exp": math.exp,
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "pow": math.pow, "hypot": math.hypot,
    # rounding and misc
    "abs": abs, "round": round,
    "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc,
    "factorial": math.factorial, "gcd": math.gcd,
    "degrees": math.degrees, "radians": math.radians,
    "max": max, "min": min,
    # physics
    "velocity": _velocity,
}


# --------------------------------------------------------------------------
# Core evaluator
# --------------------------------------------------------------------------

class Calculator:
    """Evaluates arithmetic expressions and simple `name = expr` assignments."""

    def __init__(self):
        # user-assignable variables, seeded with the constants and `ans`
        self.vars = dict(_CONSTANTS)
        self.vars["ans"] = 0.0

    def evaluate(self, expression):
        """Evaluate one expression/assignment string and return a number.

        Returns None for a blank line.
        """
        expression = expression.strip()
        if not expression:
            return None

        tree = ast.parse(expression, mode="exec")
        if len(tree.body) != 1:
            raise ValueError("Enter one expression at a time.")
        stmt = tree.body[0]

        # Assignment:  name = expression
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                value = self._eval_node(stmt.value)
                self.vars[stmt.targets[0].id] = value
                self.vars["ans"] = value
                return value
            raise ValueError("Only simple `name = expression` assignments are allowed.")

        # Plain expression
        if isinstance(stmt, ast.Expr):
            value = self._eval_node(stmt.value)
            self.vars["ans"] = value
            return value

        raise ValueError("Only expressions and simple assignments are supported.")

    def _eval_node(self, node):
        # Numeric literal
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Booleans are not valid input.")
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")

        # Binary operation:  a + b, a ** b, ...
        if isinstance(node, ast.BinOp):
            op = _BIN_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op(self._eval_node(node.left), self._eval_node(node.right))

        # Unary operation:  -a, +a
        if isinstance(node, ast.UnaryOp):
            op = _UNARY_OPS.get(type(node.op))
            if op is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op(self._eval_node(node.operand))

        # Variable / constant reference
        if isinstance(node, ast.Name):
            if node.id in self.vars:
                return self.vars[node.id]
            raise NameError(f"Unknown name: {node.id!r}")

        # Function call:  sqrt(2), log(8, 2), ...
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls are allowed.")
            func = _FUNCTIONS.get(node.func.id)
            if func is None:
                raise NameError(f"Unknown function: {node.func.id!r}")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")
            args = [self._eval_node(a) for a in node.args]
            return func(*args)

        raise ValueError(f"Unsupported expression element: {type(node).__name__}")


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------

HELP_TEXT = """\
Calculator commands
--------------------
  <expression>          Evaluate, e.g.  2 + 3*4 ,  sqrt(2) ,  sin(pi/2)
  name = <expression>   Assign a variable, e.g.  x = 10   then use x
  ans                   Result of your last calculation
  vars                  Show all defined variables
  funcs                 List available functions
  help                  Show this help
  quit / exit           Leave the calculator

Operators:  + - * / // % **   and parentheses ( )
Constants:  pi  e  tau  inf
"""


def _format(value):
    """Show whole-number floats without a trailing .0."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


_CALC_ERRORS = (ValueError, NameError, SyntaxError, TypeError,
                OverflowError, ZeroDivisionError)


def _error_message(exc):
    if isinstance(exc, ZeroDivisionError):
        return "Error: division by zero"
    return f"Error: {exc}"


# --------------------------------------------------------------------------
# Interactive REPL
# --------------------------------------------------------------------------

def repl():
    calc = Calculator()
    print("Calculator -- type 'help' for commands, 'quit' to exit.")
    while True:
        try:
            line = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        low = line.lower()
        if low in ("quit", "exit", "q"):
            break
        if low == "help":
            print(HELP_TEXT)
            continue
        if low == "vars":
            for name, val in calc.vars.items():
                print(f"  {name} = {_format(val)}")
            continue
        if low == "funcs":
            print("  " + ", ".join(sorted(_FUNCTIONS)))
            continue

        try:
            result = calc.evaluate(line)
            if result is not None:
                print(_format(result))
        except _CALC_ERRORS as exc:
            print(_error_message(exc))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main(argv):
    # One-shot mode: everything after the script name is the expression,
    # so quoting is optional (python main.py 2 + 2  also works).
    if len(argv) > 1:
        expression = " ".join(argv[1:])
        try:
            result = Calculator().evaluate(expression)
            print(_format(result))
            return 0
        except _CALC_ERRORS as exc:
            print(_error_message(exc), file=sys.stderr)
            return 1

    repl()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))