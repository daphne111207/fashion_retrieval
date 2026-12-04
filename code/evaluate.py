"""兼容别名：把 06_evaluate.py 暴露成 evaluate 模块。"""
from importlib import import_module

_m = import_module("06_evaluate")

format_result = _m.format_result
