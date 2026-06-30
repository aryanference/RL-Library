from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, List

from tracerl.envs.env import TraceRLEnv
from tracerl.types import Rollout
from tracerl.inference.request import InferenceSpec

class InteractionProtocol(ABC):
    """
    Abstract base class for all interaction protocols.
    
    A protocol consumes a TraceRLEnv (the "Kernel") and one or more
    Agents, defining the rules for how they interact.
    """
    
    @abstractmethod
    async def run(
        self,
        *,
        env: TraceRLEnv,
        max_steps: int,
        env_seed: Optional[int] = None,
        sampling_seed: Optional[int] = None,
        inference: Optional[InferenceSpec] = None,
        timeout_s: Optional[float] = None,
    ) -> List[Rollout]:
        """
        Executes one full episode according to the protocol's rules
        and returns the complete Rollout.

        Args:
            env: The environment instance to run against.
            max_steps: Maximum number of steps for the episode.
            env_seed: Optional seed for env.reset().
            sampling_seed: Optional seed for backend sampling.
            inference: Optional inference config for this run.
            timeout_s: Optional timeout for each agent.act() call.
        """
        ...
