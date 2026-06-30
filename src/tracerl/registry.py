from __future__ import annotations
from typing import Any, Callable, Dict, Generic, Type, TypeVar

T = TypeVar("T")

class Registry(Generic[T]):
    """
    A generic registry for mapping string IDs to classes.
    """
    def __init__(self, name: str):
        self.name = name
        self._registry: Dict[str, Type[T]] = {}

    def register(self, id: str) -> Callable[[Type[T]], Type[T]]:
        """
        Decorator to register a class with the given ID.
        """
        def decorator(cls: Type[T]) -> Type[T]:
            if id in self._registry:
                raise ValueError(f"ID '{id}' is already registered in {self.name}.")
            self._registry[id] = cls
            return cls
        return decorator

    def make(self, id: str, **kwargs: Any) -> T:
        """
        Instantiate a class registered with the given ID.
        """
        if id not in self._registry:
            raise KeyError(f"ID '{id}' not found in {self.name}. Registered IDs: {list(self._registry.keys())}")
        cls = self._registry[id]
        return cls(**kwargs)
        
    def get(self, id: str) -> Type[T]:
        """
        Get the class registered with the given ID.
        """
        if id not in self._registry:
            raise KeyError(f"ID '{id}' not found in {self.name}. Registered IDs: {list(self._registry.keys())}")
        return self._registry[id]

# Note: We use Any for the generic type here to avoid circular imports 
# or strictly coupling the registry to the exact base classes.
# The user can still benefit from type hinting when calling make_xyz.

env_registry: Registry[Any] = Registry("Environments")
agent_registry: Registry[Any] = Registry("Agents")
protocol_registry: Registry[Any] = Registry("Protocols")

register_env = env_registry.register
make_env = env_registry.make

register_agent = agent_registry.register
make_agent = agent_registry.make

register_protocol = protocol_registry.register
make_protocol = protocol_registry.make
