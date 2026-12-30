"""The replayed suites never use torch; ctranslate2 imports it if present, which costs seconds."""
import sys

for _m in ("torch", "transformers"):
    sys.modules[_m] = None
