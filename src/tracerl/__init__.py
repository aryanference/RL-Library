"""
Ludic: hackable RL scaffolding for LLM agents.

This repo is research scaffolding; APIs may change frequently.
Prefer importing from submodules (`tracerl.agent`, `tracerl.training`, etc.)
instead of relying on the package root.
"""

from .registry import (
    Registry,
    register_env, make_env,
    register_agent, make_agent,
    register_protocol, make_protocol,
)

__all__: list[str] = [
    "Registry",
    "register_env", "make_env",
    "register_agent", "make_agent",
    "register_protocol", "make_protocol",
]
