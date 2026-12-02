"""W2 = Flow_21 reconstruction, EDIT (c): Proposer prompt swapped for an answer-only prompt.

The original graph.py of the shipped MATH portfolio workflow W2 (= Flow_21) is not shipped
(results/BLOCKERS.md, B1). This file re-implements it from the shipped GPT-4o description
(data/example/math/workflow_descriptions.json["W2"]):
  1 Proposer (Custom) -> 2 Critic (Custom, sees proposal) -> 3 Judge (Custom, sees both)
  -> 4 ScEnsemble over the three candidates -> 5 Programmer verifies the chosen analysis with
  executed Python code -> regex pass extracts the boxed answer.
It uses DiverseFlow's operators unmodified (DiverseFlow/scripts/operators.py) and the AFlow
return contract (solution, cumulative cost).
"""
import importlib.util
import os
import re

import scripts.operators as operator
from scripts.async_llm import create_llm_instance

_spec = importlib.util.spec_from_file_location(__name__ + "_prompt", os.path.join(os.path.dirname(__file__), "prompt.py"))
prompt_custom = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prompt_custom)

BOXED = r"\\boxed{((?:[^{}]|{[^{}]*})*)}"


class Workflow:
    def __init__(self, name: str, llm_config, dataset) -> None:
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.custom = operator.Custom(self.llm)
        self.sc_ensemble = operator.ScEnsemble(self.llm)
        self.programmer = operator.Programmer(self.llm)

    async def __call__(self, problem: str):
        proposal = await self.custom(input=problem, instruction=prompt_custom.PROPOSER_PROMPT)
        critique = await self.custom(input=prompt_custom.CRITIC_INPUT.format(problem=problem, proposal=proposal),
                                     instruction=prompt_custom.CRITIC_PROMPT)
        judged = await self.custom(input=prompt_custom.JUDGE_INPUT.format(problem=problem, proposal=proposal, critique=critique),
                                   instruction=prompt_custom.JUDGE_PROMPT)
        chosen = await self.sc_ensemble(solutions=[proposal, critique, judged], problem=problem)
        verification = await self.programmer(problem=problem, analysis=chosen)
        final = f"{chosen}\n\nCode verification:\n{verification}"
        boxed = re.findall(BOXED, chosen, re.DOTALL)
        if boxed:
            final += f"\n\nFinal answer: \\boxed{{{boxed[-1].strip()}}}"
        return final, self.llm.usage_tracker.get_summary()["total_cost"]
