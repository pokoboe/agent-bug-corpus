"""Compat mode: run a fix's tests on code that predates the fix.

A name the old `app.*` module lacks becomes a stub that raises when it is used, and a keyword
argument an old function does not know is dropped. Each use is reported on stderr as COMPAT-*.
"""
import functools
import importlib.abc
import importlib.machinery
import inspect
import sys

for _m in ("torch", "transformers"):
    sys.modules[_m] = None


class NotInOldCode(Exception):
    pass


def _note(kind, name):
    print(f"COMPAT-{kind} {name}", file=sys.stderr, flush=True)


def _stub(mod, name):
    _note("MISSING", f"{mod}.{name}")

    class Stub:
        def __call__(self, *_a, **_k):
            raise NotInOldCode(f"{mod}.{name}")

        def __getattr__(self, attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            raise NotInOldCode(f"{mod}.{name}.{attr}")

    return Stub()


def _lenient(fn):
    params = inspect.signature(fn).parameters
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return fn

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for extra in [k for k in kwargs if k not in params]:
            kwargs.pop(extra)
            _note("DROPPED", f"{fn.__module__}.{fn.__name__}({extra}=)")
        return fn(*args, **kwargs)

    return wrapper


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for name, value in list(vars(module).items()):
            if inspect.isfunction(value) and value.__module__ == module.__name__:
                setattr(module, name, _lenient(value))
        if "__getattr__" not in vars(module) and not hasattr(module, "__path__"):

            def missing(name, _mod=module.__name__):
                if name.startswith("__"):
                    raise AttributeError(name)
                return _stub(_mod, name)

            module.__getattr__ = missing


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if not name.startswith("app."):
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec and spec.loader:
            spec.loader = _Loader(spec.loader)
        return spec


sys.meta_path.insert(0, _Finder())
