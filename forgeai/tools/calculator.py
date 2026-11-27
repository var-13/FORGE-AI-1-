"""Safe AST-based arithmetic calculator tool (no eval/exec)."""

from __future__ import annotations

import ast
import json
import operator
from typing import Any

from forgeai.core.exceptions import ToolExecutionError
from forgeai.tools.base import BaseTool, ToolContext, ToolSpec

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


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolExecutionError("Exponent too large in calculator.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolExecutionError("Division by zero.")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ToolExecutionError(f"Unsupported expression element: {type(node).__name__}")


class CalculatorTool(BaseTool):
    spec = ToolSpec(
        name="calculator",
        description="Safely evaluate arithmetic expressions (+, -, *, /, //, %, **) for prices, totals, quantities, or leave balances.",
        when_to_use="Attach when the brief involves numerical calculations, pricing totals, lead times, quantities, or quotas.",
        parameters_schema={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Arithmetic expression like '1250 * 4 + 150'."},
            },
            "required": ["expression"],
        },
    )

    def execute(self, arguments: dict[str, Any], context: ToolContext) -> str:
        expr = str(arguments.get("expression", "")).strip()
        if not expr or len(expr) > 200:
            raise ToolExecutionError("Calculator expression must be 1-200 characters.")
        try:
            tree = ast.parse(expr, mode="eval")
            result = _safe_eval_node(tree)
        except ToolExecutionError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Invalid arithmetic expression '{expr}': {exc}") from exc

        formatted = int(result) if result.is_integer() else round(result, 6)
        return json.dumps({"expression": expr, "result": formatted})
