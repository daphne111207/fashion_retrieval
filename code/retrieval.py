"""兼容别名：把 05_retrieval.py 暴露成 retrieval 模块。"""
from importlib import import_module

_m = import_module("05_retrieval")

top_k = _m.top_k
