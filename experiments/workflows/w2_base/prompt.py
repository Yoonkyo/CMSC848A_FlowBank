# Prompts for the W2 (Flow_21) reconstruction. Written from the shipped description
# ("Proposer / Critic / Judge" roles, boxed answers); the original prompt.py is not shipped.

PROPOSER_PROMPT = """You are the Proposer. Solve the following math problem step by step, showing your reasoning clearly and checking each calculation. Put the final answer in \\boxed{}.

Problem:
"""

CRITIC_PROMPT = """You are the Critic. Below are a math problem and a proposed solution. Examine every step of the proposed solution and write a targeted critique that identifies any errors, inconsistencies, unjustified steps, or missed cases. Then write a complete revised solution that fixes the problems you found (or confirms the solution if it is correct), and put the final answer in \\boxed{}.

"""

JUDGE_PROMPT = """You are the Judge. Below are a math problem, the Proposer's solution, and the Critic's critique with a revised solution. Weigh both arguments carefully, decide which reasoning is correct, and write the best-reasoned final solution step by step. Put the final answer in \\boxed{}.

"""

CRITIC_INPUT = """Problem:
{problem}

Proposed solution:
{proposal}
"""

JUDGE_INPUT = """Problem:
{problem}

Proposer's solution:
{proposal}

Critic's critique and revised solution:
{critique}
"""
