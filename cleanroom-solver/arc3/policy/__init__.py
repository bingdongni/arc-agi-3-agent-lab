"""Policies that take actions without spending any LLM calls.

The competition gives roughly 24.5 LLM requests per game while a game needs
hundreds of actions, so essentially all actions must come from here. The LLM is
reserved for a few high-level inferences per game (mechanism and goal induction,
world-model revision).
"""
