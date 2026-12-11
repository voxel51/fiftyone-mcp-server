"""
Parser for the ``F()`` expression strings accepted by view stage tools.

Filters are written as Python source, e.g. ``F("confidence") > 0.9``.
The string is parsed into a syntax tree and translated node by node into
a :class:`fiftyone.core.expressions.ViewExpression`. The supported
grammar is ``F(...)``, public ``ViewExpression`` methods, operators,
indexing and JSON-like literals; anything else gets an error message
that names the unsupported syntax.

| Copyright 2017-2026, Voxel51, Inc.
| `voxel51.com <https://voxel51.com/>`_
|
"""

import ast
import inspect
import operator
import re

_FIELD_NAME = "F"
_MAX_SOURCE_CHARS = 10_000

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}

_UNARY_OPERATORS = {
    ast.Invert: operator.invert,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_COMPARISONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_LITERAL_TYPES = (str, int, float, bool, type(None))

# ``ViewExpression`` functions that are not part of the string grammar.
# ``from_ast`` takes a serialized syntax tree rather than ``F()`` source
_EXCLUDED_METHODS = frozenset({"from_ast"})

# ``sort(key=...)`` takes a field name or ``embedded.field.name``
_SORT_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")

# Methods with an argument that names a field, as (keyword, position)
_FIELD_PATH_ARGUMENTS = {"sort": ("key", 0), "set_field": ("field", 0)}

# Operators that are only available through ``sort()``
_JS_OPERATORS = frozenset({"$function", "$accumulator", "$where"})

# The ``$function`` body that ``sort()`` generates
_SORT_FUNCTION = re.compile(
    r"function\(array\) \{ array\.sort\((?:"
    r"|\(a, b\) => a - b"
    r"|\(a, b\) => a\.(?P<k1>[A-Za-z_][A-Za-z0-9_.]*) - b\.(?P=k1)"
    r"|\(a, b\) => \('' \+ a\.(?P<k2>[A-Za-z_][A-Za-z0-9_.]*)\)"
    r"\.localeCompare\(b\.(?P=k2)\)"
    r")\)(?:\.reverse\(\))?; return array; \}"
)


class _Unsupported(ValueError):
    """The source uses syntax outside the expression grammar."""


def parse_view_expression(source):
    """Builds a ``ViewExpression`` from an ``F()`` expression string.

    Args:
        source: Python source for one expression, e.g.
            ``F("label") == "cat"``

    Returns:
        a :class:`fiftyone.core.expressions.ViewExpression`

    Raises:
        ValueError: if ``source`` is not a string, does not parse, uses
            anything outside the expression grammar, or does not produce
            an expression
    """
    if not isinstance(source, str):
        raise ValueError(
            "Expected an F() expression string, got %s" % type(source).__name__
        )

    source = source.strip()
    if source.startswith("`"):
        source = source.strip("`").strip()

    if len(source) > _MAX_SOURCE_CHARS:
        raise ValueError("F() expression is too long")

    from fiftyone.core.expressions import ViewExpression

    try:
        tree = ast.parse(source, mode="eval")
        value = _Interpreter().visit(tree.body)
    except _Unsupported as e:
        raise ValueError("Invalid F() expression '%s': %s" % (source, e))
    except (SyntaxError, RecursionError, MemoryError) as e:
        raise ValueError(
            "Invalid F() expression '%s': %s" % (source, type(e).__name__)
        )
    except Exception as e:
        raise ValueError("Invalid F() expression '%s': %s" % (source, e))

    if not isinstance(value, ViewExpression):
        raise ValueError(
            "Invalid F() expression '%s': it must produce an expression"
            % source
        )

    _check_operators(value, source)
    return value


def check_operators(value, name):
    """Checks the operators in a view input, such as a match dict, a list
    of stage specifications or a list of serialized view stages.

    ``$function`` is supported only as ``sort()`` generates it;
    ``$accumulator`` and ``$where`` are not supported.

    Args:
        value: a JSON-like value
        name: the name of the input, for the error message

    Raises:
        ValueError: if ``value`` uses an unsupported operator
    """
    key = _unsupported_operator(value)
    if key is not None:
        raise ValueError("Invalid %s: %s is not supported" % (name, key))


def check_view_operators(view):
    """Checks the operators in the pipeline of a built view.

    Views are built from several kinds of input. This checks the result,
    whichever input it came from.

    Args:
        view: a :class:`fiftyone.core.view.DatasetView`

    Raises:
        ValueError: if the view uses an unsupported operator
    """
    key = _unsupported_operator(view._pipeline())
    if key is not None:
        raise ValueError("Invalid view: %s is not supported" % key)


def _check_operators(expr, source):
    """Checks the operators in a built expression."""
    try:
        pipeline = expr.to_mongo()
    except Exception as e:
        raise ValueError("Invalid F() expression '%s': %s" % (source, e))

    key = _unsupported_operator(pipeline)
    if key is not None:
        raise ValueError(
            "Invalid F() expression '%s': %s is not supported" % (source, key)
        )


def _unsupported_operator(value):
    """Returns the first unsupported operator in ``value``, or ``None``."""
    stack = [value]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            for key, inner in value.items():
                if key in _JS_OPERATORS and not _is_sort_function(key, inner):
                    return key
                stack.append(inner)
        elif isinstance(value, (list, tuple, set, frozenset)):
            stack.extend(value)

    return None


def _is_sort_function(key, spec):
    if key != "$function" or not isinstance(spec, dict):
        return False
    body = spec.get("body")
    return (
        set(spec) == {"body", "args", "lang"}
        and spec.get("lang") == "js"
        and isinstance(body, str)
        and _SORT_FUNCTION.fullmatch(" ".join(body.split())) is not None
    )


class _Interpreter:
    """Interprets the expression grammar over a parsed syntax tree.

    Every supported node type has a handler. The only name is ``F``, and
    the only attributes are public ``ViewExpression`` methods.
    """

    def __init__(self):
        from fiftyone.core.expressions import ViewExpression, ViewField

        self._expression = ViewExpression
        self._field = ViewField

    def visit(self, node):
        handler = getattr(self, "_visit_%s" % type(node).__name__, None)
        if handler is None:
            raise _Unsupported("%s is not supported" % type(node).__name__)
        return handler(node)

    def _is_expression(self, value):
        return isinstance(value, self._expression)

    def _visit_Constant(self, node):
        if type(node.value) not in _LITERAL_TYPES:
            raise _Unsupported(
                "%s literals are not supported" % type(node.value).__name__
            )
        return node.value

    def _visit_List(self, node):
        return [self._element(e) for e in node.elts]

    def _visit_Tuple(self, node):
        return tuple(self._element(e) for e in node.elts)

    def _visit_Dict(self, node):
        out = {}
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or not isinstance(
                key.value, str
            ):
                raise _Unsupported("dict keys must be string literals")
            # Operators are written with ``F()`` methods, not as raw
            # ``$`` keys
            if key.value.startswith("$"):
                raise _Unsupported(
                    "dict keys can't start with '$'; build operators with "
                    "F() methods"
                )
            out[key.value] = self.visit(value)
        return out

    def _element(self, node):
        if isinstance(node, ast.Starred):
            raise _Unsupported("unpacking is not supported")
        return self.visit(node)

    def _visit_UnaryOp(self, node):
        fcn = _UNARY_OPERATORS.get(type(node.op))
        if fcn is None:
            raise _Unsupported(
                "use ~ rather than 'not' to negate an expression"
            )
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.Invert) and not self._is_expression(
            operand
        ):
            raise _Unsupported("~ applies only to an expression")
        if not self._is_expression(operand) and not _is_number(operand):
            raise _Unsupported("a sign applies only to a number or expression")
        return fcn(operand)

    def _visit_BinOp(self, node):
        fcn = _BINARY_OPERATORS.get(type(node.op))
        if fcn is None:
            raise _Unsupported("operator is not supported")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if not self._is_expression(left) and not self._is_expression(right):
            # Plain arithmetic between numbers, such as ``1024 * 1024``,
            # is folded here; everything else needs an expression operand
            if isinstance(node.op, ast.Pow) or not (
                _is_number(left) and _is_number(right)
            ):
                raise _Unsupported("an operator needs an expression operand")
        return fcn(left, right)

    def _visit_Compare(self, node):
        if len(node.ops) != 1:
            raise _Unsupported("chained comparisons are not supported; use &")
        fcn = _COMPARISONS.get(type(node.ops[0]))
        if fcn is None:
            raise _Unsupported("comparison is not supported; use .is_in()")
        left = self.visit(node.left)
        right = self.visit(node.comparators[0])
        self._require_expression_operand(left, right)
        return fcn(left, right)

    def _require_expression_operand(self, left, right):
        if not self._is_expression(left) and not self._is_expression(right):
            raise _Unsupported("an operator needs an expression operand")

    def _visit_Subscript(self, node):
        target = self.visit(node.value)
        if not self._is_expression(target):
            raise _Unsupported("only an expression can be indexed")
        return target[self._index(node.slice)]

    def _index(self, node):
        if isinstance(node, ast.Slice):
            return slice(
                self._slice_bound(node.lower),
                self._slice_bound(node.upper),
                self._slice_bound(node.step),
            )
        return self._slice_bound(node)

    def _slice_bound(self, node):
        if node is None:
            return None
        value = self.visit(node)
        if isinstance(value, bool) or not (
            isinstance(value, int) or self._is_expression(value)
        ):
            raise _Unsupported("an index must be an integer or expression")
        return value

    def _visit_Call(self, node):
        fcn = self._callable(node.func)
        args = [self._element(a) for a in node.args]
        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                raise _Unsupported("unpacking is not supported")
            kwargs[keyword.arg] = self.visit(keyword.value)
        if isinstance(node.func, ast.Attribute):
            self._check_field_path_argument(node.func.attr, args, kwargs)
        return fcn(*args, **kwargs)

    @staticmethod
    def _check_field_path_argument(name, args, kwargs):
        spec = _FIELD_PATH_ARGUMENTS.get(name)
        if spec is None:
            return
        keyword, position = spec
        value = kwargs.get(
            keyword, args[position] if len(args) > position else None
        )
        if value is None:
            return
        if not isinstance(value, str) or not _SORT_KEY.fullmatch(value):
            raise _Unsupported(
                "%s(%s=...) must be a field name or embedded.field.name"
                % (name, keyword)
            )

    def _callable(self, node):
        """Resolves what a call invokes: ``F`` or an expression method."""
        if isinstance(node, ast.Name):
            if node.id != _FIELD_NAME:
                raise _Unsupported("'%s' is not defined" % node.id)
            return self._field

        if not isinstance(node, ast.Attribute):
            raise _Unsupported("only F() and expression methods can be called")

        if isinstance(node.value, ast.Name):
            if node.value.id != _FIELD_NAME:
                raise _Unsupported("'%s' is not defined" % node.value.id)
            target = self._field
        else:
            target = self.visit(node.value)
            if not self._is_expression(target):
                raise _Unsupported(
                    "methods can be called only on an expression"
                )

        return self._method(target, node.attr)

    def _method(self, target, name: str):
        if name.startswith("_") or name in _EXCLUDED_METHODS:
            raise _Unsupported("'%s' is not an expression method" % name)

        # Resolve the method on ``ViewExpression`` itself
        try:
            static = inspect.getattr_static(self._expression, name)
        except AttributeError:
            raise _Unsupported("'%s' is not an expression method" % name)

        if isinstance(static, staticmethod):
            return static.__func__

        if not inspect.isfunction(static):
            raise _Unsupported("'%s' is not an expression method" % name)

        if target is self._field:
            raise _Unsupported(
                "'%s' needs an expression, e.g. F('field')" % name
            )

        # Bind the receiver's own implementation, as Python dispatch does
        # (``ViewField`` overrides ``to_mongo()``, for one)
        impl = inspect.getattr_static(type(target), name, static)
        if not inspect.isfunction(impl):
            raise _Unsupported("'%s' is not an expression method" % name)
        return impl.__get__(target, type(target))

    def _visit_Name(self, node):
        if node.id == _FIELD_NAME:
            raise _Unsupported("F must be called, e.g. F('field')")
        raise _Unsupported("'%s' is not defined" % node.id)

    def _visit_Attribute(self, node):
        raise _Unsupported(
            "attribute access is not supported; call a method, or use "
            "F('a.b') for an embedded field"
        )


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)
