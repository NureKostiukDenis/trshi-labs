from typing import Protocol, runtime_checkable


@runtime_checkable
class PersistentDBProtocol(Protocol):
    """Protocol for persistent relational database access (items/recipes)."""
