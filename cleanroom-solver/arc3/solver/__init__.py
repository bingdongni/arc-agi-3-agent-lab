"""Plan search over a forward model.

The score is squared in the action count, so a plan that is found but long is worth
very little; every solver here is written to return the *shortest* plan it can, and
to report the node cost of finding it.
"""
