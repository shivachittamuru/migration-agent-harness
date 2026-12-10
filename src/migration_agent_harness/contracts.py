from dataclasses import dataclass
from typing import Protocol, Callable, Awaitable, Any

ARMS = ('MAF_BASE', 'COPILOT_BASE', 'MAF_REPAIR', 'COPILOT_REPAIR')
PAIRS = ((ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]), (ARMS[0], ARMS[2]), (ARMS[1], ARMS[3]))

@dataclass(frozen=True)
class FunctionCase:
    """Private evaluator-side contract; only public_input crosses into an agent."""
    problem_id: str
    public_input: dict[str, str]
    development: str
    hidden: str
    original: str
    reference: str
    score: int
    tags: tuple[str, ...]

class FunctionWorkload(Protocol):
    def case(self, problem_id: str) -> FunctionCase: ...

Evaluator = Callable[[str, str], dict[str, Any]]
Adapter = Callable[..., Awaitable[None]]
CaseExecutor = Callable[[str, str, str], Awaitable[dict[str, Any]]]
