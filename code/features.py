"""兼容别名：把 04_features.py 暴露成 features 模块。"""
from importlib import import_module

_m = import_module("04_features")

color_histogram = _m.color_histogram
hog_feature = _m.hog_feature
ResNet50Extractor = _m.ResNet50Extractor
