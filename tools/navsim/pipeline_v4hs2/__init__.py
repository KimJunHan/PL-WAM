# 신규(2026-12-15): NAVSIM v4HS2 학생 파이프라인 도구 모음.
import importlib
import sys


def plugin_base(sub):
    """이미 올라온 플러그인 이름(mmdet3d_plugin / projects.mmdet3d_plugin)을 따라 import(두 이름 중복 등록 방지, tools/*_register.py 와 같은 규칙)."""
    b = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) else "projects.mmdet3d_plugin"
    return importlib.import_module(f"{b}.{sub}")
