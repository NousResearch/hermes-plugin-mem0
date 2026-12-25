"""Local-first OSS mode: Hermes model for extraction, FastEmbed embeddings, on-disk Qdrant, no telemetry."""

from __future__ import annotations

import json

import pytest

FACT = "User drinks dark roast coffee every morning"


def test_package_import_turns_mem0_telemetry_off(plugin):
    import mem0.memory.telemetry as telemetry

    assert telemetry.MEM0_TELEMETRY is False


LOCAL_FLAGS = ["--mode", "oss", "--oss-llm", "hermes", "--oss-embedder", "fastembed"]


def test_local_flags_build_keyless_config(plugin, hermes_home):
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, env_writes = build_oss_config(parse_flags(LOCAL_FLAGS))
    assert oss_config["llm"] == {"provider": "hermes", "config": {"model": "auto"}}
    assert oss_config["embedder"] == {"provider": "fastembed", "config": {"model": "BAAI/bge-small-en-v1.5", "embedding_dims": 384}}
    assert oss_config["vector_store"] == {"provider": "qdrant", "config": {"path": str(hermes_home / "mem0_qdrant")}}
    assert env_writes == {}


def test_hermes_llm_routes_through_aux_task_and_asks_for_json(plugin, hermes_home, fake_llm):
    from mem0plugin._hermes_llm import TASK_KEY, HermesAuxLLM

    fake_llm["llm_reply"] = '{"memory": []}'
    llm = HermesAuxLLM({"model": "auto"})
    out = llm.generate_response([{"role": "system", "content": "extract"}, {"role": "user", "content": "hi"}], response_format={"type": "json_object"})
    assert out == '{"memory": []}'
    call = fake_llm["llm_calls"][-1]
    assert call["task"] == TASK_KEY
    assert call["model"] is None  # "auto" leaves the choice to Hermes' task routing
    assert "JSON" in call["messages"][0]["content"]
    with pytest.raises(NotImplementedError):
        llm.generate_response([{"role": "user", "content": "x"}], tools=[{"type": "function"}])


def test_oss_backend_end_to_end_add_infer_then_search(plugin, hermes_home, fake_llm):
    """Real mem0 + real FastEmbed + real local Qdrant; only Hermes' call_llm is faked."""
    from mem0plugin._backend import OSSBackend
    from mem0plugin._hermes_llm import TASK_KEY
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    fake_llm["llm_reply"] = json.dumps({"memory": [{"text": FACT}]})
    backend = OSSBackend(oss_config)
    try:
        backend.add([{"role": "user", "content": "I always start my day with a dark roast."}], user_id="u1", agent_id="hermes", infer=True)
        assert any(c["task"] == TASK_KEY for c in fake_llm["llm_calls"])
        hits = backend.search("what coffee does the user like?", filters={"user_id": "u1"}, top_k=3)
        assert hits and hits[0]["memory"] == FACT
        assert backend.search("coffee", filters={"user_id": "someone-else"}, top_k=3) == []
    finally:
        backend.close()
    # Everything stays inside the profile home.
    assert (hermes_home / "mem0_qdrant").is_dir()
    assert any((hermes_home / "mem0_fastembed").iterdir())

def test_sessions_in_one_process_share_the_local_store(plugin, hermes_home, fake_llm):
    """Local Qdrant allows one client per folder, and the gateway runs every session in one process."""
    from mem0plugin._backend import shared_oss_backend
    from mem0plugin._setup import build_oss_config, parse_flags

    oss_config, _ = build_oss_config(parse_flags(LOCAL_FLAGS))
    first, second = shared_oss_backend(oss_config), shared_oss_backend(oss_config)
    try:
        first.add([{"role": "user", "content": FACT}], user_id="u2", agent_id="hermes", infer=False)
        first.close()  # one session ends; the other keeps working
        assert second.search("coffee", filters={"user_id": "u2"}, top_k=1)[0]["memory"] == FACT
    finally:
        second.close()
    third = shared_oss_backend(oss_config)  # reopens cleanly after the last close
    try:
        assert third.search("coffee", filters={"user_id": "u2"}, top_k=1)[0]["memory"] == FACT
    finally:
        third.close()
