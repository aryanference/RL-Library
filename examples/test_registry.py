import sys
from pathlib import Path

# Add src directory to sys.path so we can import tracerl from the repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import tracerl
from tracerl.envs.env import TraceRLEnv
from tracerl.interaction.base import InteractionProtocol
from tracerl.agents.base_agent import Agent

# Define a mock env
@tracerl.register_env("MockEnv-v0")
class MockEnv(TraceRLEnv):
    @property
    def agent_ids(self): return ["agent_1"]
    
    @property
    def active_agents(self): return ["agent_1"]
    
    def reset(self, *, seed=None): return {}
    def step(self, actions): return {}

# Define a mock protocol
@tracerl.register_protocol("MockProtocol-v0")
class MockProtocol(InteractionProtocol):
    async def run(self, **kwargs): return []

# Test registries
def main():
    print("Testing Ludic Registry...")
    
    env = tracerl.make_env("MockEnv-v0")
    print(f"Created env: {env.__class__.__name__}")
    assert isinstance(env, MockEnv)
    
    protocol = tracerl.make_protocol("MockProtocol-v0")
    print(f"Created protocol: {protocol.__class__.__name__}")
    assert isinstance(protocol, MockProtocol)
    
    try:
        tracerl.make_agent("NonExistentAgent-v0")
    except KeyError as e:
        print(f"Caught expected KeyError: {e}")
        
    print("Registry tests passed successfully!")

if __name__ == "__main__":
    main()
