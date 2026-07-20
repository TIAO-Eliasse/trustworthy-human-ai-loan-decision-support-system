"""Module 5: Human-AI Collaboration.

Combines calibrated probabilities (Module 3) and uncertainty measures
(Module 4) with an explicit expected-cost framework and configurable
business rules to route every prediction to one of four decision states:
Automatic Approval, Automatic Rejection, Human Review, or Senior Expert
Review. See ``router.py`` for the entry point that ties everything
together, and ``report.py`` for the full pipeline orchestration.
"""
