"""Test harness: load this repo as a package with small fakes for the Hermes internals it imports.

The fakes cover only the surface the plugin touches (memory_provider, secret_scope, tools.registry,
utils, hermes_constants, auxiliary_client). mem0, qdrant-client and fastembed are the real packages.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PKG = "mem0plugin"

_state: dict = {"home": None, "llm_calls": [], "llm_reply": ""}


def _module(name: str, **attrs) -> types.ModuleType:
    mod = sys.modules.get(name) or types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    if "." in name:
        parent, _, child = name.rpartition(".")
        setattr(_module(parent), child, mod)
    return mod


class _MemoryProvider:
    pass


def _call_llm(task=None, *, messages, **kwargs):
    _state["llm_calls"].append({"task": task, "messages": messages, **kwargs})
    reply = _state["llm_reply"]
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=reply))])


def _extract(response, **_):
    return response.choices[0].message.content


def _read_json_or_empty(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _install_fakes() -> None:
    _module("agent")
    _module("agent.memory_provider", MemoryProvider=_MemoryProvider, spawn_context_thread=lambda target, *a, **k: target())
    _module("agent.secret_scope", get_secret=lambda key, default="": default, load_env_file=lambda path: {})
    _module("agent.auxiliary_client", call_llm=_call_llm, extract_content_or_reasoning=_extract)
    _module("tools")
    _module("tools.registry", tool_error=lambda msg, **k: json.dumps({"error": msg}))
    _module("utils", atomic_json_write=lambda path, data, **k: Path(path).write_text(json.dumps(data), encoding="utf-8"), read_json_or_empty=_read_json_or_empty)
    _module("hermes_constants", get_hermes_home=lambda: Path(_state["home"]))


def _load_package() -> types.ModuleType:
    if PKG in sys.modules:
        return sys.modules[PKG]
    spec = importlib.util.spec_from_file_location(PKG, REPO / "__init__.py", submodule_search_locations=[str(REPO)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = mod
    spec.loader.exec_module(mod)
    return mod


_install_fakes()


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)  # set per profile home by OSSBackend
    _state["home"] = str(tmp_path)
    _state["llm_calls"].clear()
    _state["llm_reply"] = ""
    return tmp_path


@pytest.fixture
def fake_llm():
    return _state


@pytest.fixture
def plugin():
    return _load_package()
