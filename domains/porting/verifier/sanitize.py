"""Prepares the candidate code for get_state.

Keeps only definitions: imports, functions, classes and constants. Drops everything else (print, cudaq.sample,
set_target), because the target and the execution belong to the verifier. Removes calls to mz: get_state on a kernel
with mz returns a collapsed, random state, so a correct kernel could fail by chance.
"""
import ast


def _calls(node, name):
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def _uses_cudaq(node):
    return any(isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
               and n.value.id == "cudaq" and n.attr in ("sample", "observe", "get_state", "run")
               for n in ast.walk(node))


class _StripMz(ast.NodeTransformer):
    def visit_Expr(self, node):
        return None if _calls(node.value, "mz") else node

    def visit_Assign(self, node):
        return None if _calls(node.value, "mz") else node

    def generic_visit(self, node):
        super().generic_visit(node)
        if isinstance(node, (ast.FunctionDef, ast.For, ast.While, ast.If, ast.With)) and not node.body:
            node.body = [ast.Pass()]
        return node


def sanitize(source):
    """Returns the cleaned source. Raises SyntaxError if the code is not valid Python."""
    tree = ast.parse(source)
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
            kept.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and not _uses_cudaq(node):
            kept.append(node)
    tree.body = [_StripMz().visit(node) for node in kept]
    return ast.unparse(tree) + "\n"
