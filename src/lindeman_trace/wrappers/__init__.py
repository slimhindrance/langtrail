# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Provider wrappers. None of them import the provider SDK; you pass in the client."""

from lindeman_trace.wrappers._anthropic import wrap_anthropic
from lindeman_trace.wrappers._bedrock import ReplayableBody, unwrap_bedrock, wrap_bedrock
from lindeman_trace.wrappers._litellm import wrap_litellm
from lindeman_trace.wrappers._ollama import wrap_ollama
from lindeman_trace.wrappers._openai_compat import wrap_openai_compatible
from lindeman_trace.wrappers._vllm import wrap_vllm

__all__ = [
    "ReplayableBody",
    "unwrap_bedrock",
    "wrap_anthropic",
    "wrap_bedrock",
    "wrap_litellm",
    "wrap_ollama",
    "wrap_openai_compatible",
    "wrap_vllm",
]
