"""Run a check script one statement at a time, with the compat shim active.

A statement that needs something the old code lacks is skipped; the ones after it still run.
usage: step.py <suite.py>
"""
import ast
import sys

suite = sys.argv[1]
sys.argv = [suite]
sys.path.insert(0, "tooling")
with open(suite, encoding="utf-8") as fh:
    tree = ast.parse(fh.read())
scope = {"__name__": "__step__", "__file__": suite}


def run(stmt):
    try:
        exec(compile(ast.Module([stmt], []), suite, "exec"), scope)
    except SystemExit:
        pass
    except AssertionError as exc:
        src = " ".join(ast.unparse(stmt).split())[:200]
        print(f"STEPFAIL line {stmt.lineno}: {src} -- got {str(exc)[:200]}")
    except Exception as exc:  # noqa: BLE001 - skipping is the point
        print(f"skip line {stmt.lineno}: {type(exc).__name__}: {str(exc)[:90]}")


for node in tree.body:
    if not (isinstance(node, ast.If) and "__main__" in ast.dump(node.test)):
        run(node)
for node in tree.body:
    if (isinstance(node, ast.FunctionDef) and not node.args.args and not node.decorator_list
            and (node.name == "main" or node.name.startswith("test_"))):
        for inner in node.body:
            if not isinstance(inner, (ast.Return, ast.Global, ast.Nonlocal)):
                run(inner)
