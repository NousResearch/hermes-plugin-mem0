"""Mem0 OSS LLM adapter that runs fact extraction on Hermes' own model.

The provider id is ``hermes``. Calls go through ``agent.auxiliary_client.call_llm`` under the
``mem0_extraction`` auxiliary task, so routing, credentials, retries and fallback are the ones
Hermes already uses. With no ``auxiliary.mem0_extraction`` block in config.yaml, Hermes resolves
the task to "auto" (the main model). Set that block to send extraction to a cheaper model.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

from mem0.configs.llms.base import BaseLlmConfig
from mem0.llms.base import LLMBase

TASK_KEY = "mem0_extraction"
# Placeholder model name kept in mem0.json: the real model comes from Hermes' task routing.
AUTO_MODEL = "auto"
_JSON_ONLY = "Respond with one valid JSON object only. Do not add prose or code fences."


class HermesAuxLLM(LLMBase):
    """mem0 ``LLMBase`` that delegates every completion to Hermes' auxiliary client."""

    def __init__(self, config: Optional[Union[BaseLlmConfig, Dict]] = None):
        super().__init__(config)
        if not self.config.model:
            self.config.model = AUTO_MODEL

    def generate_response(self, messages: List[Dict[str, str]], response_format=None, tools: Optional[List[Dict]] = None, tool_choice: str = "auto", **kwargs):
        if tools:
            # Graph memory is the only mem0 path that sends tools; this adapter is text-only.
            raise NotImplementedError("The Hermes mem0 LLM provider does not support tool calls (graph memory)")
        from agent.auxiliary_client import call_llm, extract_content_or_reasoning

        msgs = [dict(m) for m in messages]
        if isinstance(response_format, dict) and response_format.get("type") in ("json_object", "json_schema"):
            # Not every Hermes route accepts OpenAI's response_format, so ask for JSON in the prompt.
            # mem0 strips code fences and extracts the JSON object from the reply itself.
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = f"{msgs[0].get('content', '')}\n\n{_JSON_ONLY}"
            else:
                msgs.insert(0, {"role": "system", "content": _JSON_ONLY})
        model = self.config.model if self.config.model and self.config.model != AUTO_MODEL else None
        response = call_llm(task=TASK_KEY, model=model, messages=msgs, max_tokens=self.config.max_tokens or None)
        return extract_content_or_reasoning(response)
