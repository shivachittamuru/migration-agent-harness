"""22B routes the same coding and Docker checks through MAF executors."""

from agent_framework import WorkflowBuilder, WorkflowContext, executor

from .maf_native_agent import MAX_REPAIRS, migrate_maf
from .runner import AdapterOutcome

ARCHITECTURE = "maf-workflow-v2"


async def workflow_loop(code, verify):
    # Messages contain only a turn number. Source and credentials remain in the adapter.
    @executor(id="implement")
    async def implement(turn: int, ctx: WorkflowContext[int, AdapterOutcome]) -> None:
        stop = await code(turn)
        if stop is None:
            await ctx.send_message(turn)
        else:
            await ctx.yield_output(stop)

    @executor(id="verify")
    async def validate(turn: int, ctx: WorkflowContext[int, AdapterOutcome]) -> None:
        stop = verify(turn)
        if stop is None:
            await ctx.send_message(turn + 1)
        else:
            await ctx.yield_output(stop)

    graph = (
        WorkflowBuilder(
            start_executor=implement, name="SankaMAFWorkflow", max_iterations=2 * (MAX_REPAIRS + 1) + 1
        )
        .add_edge(implement, validate)
        .add_edge(validate, implement)
        .build()
    )
    result = await graph.run(0)
    outcomes = result.get_outputs()
    if len(outcomes) != 1 or not isinstance(outcomes[0], AdapterOutcome):
        raise RuntimeError("Workflow did not produce one terminal decision")
    return outcomes[0]


async def migrate_workflow(ctx, *, image, endpoint, credential, obs=None):
    return await migrate_maf(
        ctx, image=image, endpoint=endpoint, credential=credential, obs=obs, orchestrate=workflow_loop
    )
