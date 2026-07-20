"""Module 7: AI Decision Assistant.

An LLM-agnostic, fully deterministic Copilot for loan officers, built on
top of Modules 3-6 (calibration, uncertainty, human-AI collaboration, XAI).
No external LLM is used or required -- every response is generated from
templates over real, computed structured data. ``interfaces.LLMInterface``
defines the abstract seam a future LLM provider (Gemini, OpenAI, Claude,
Ollama, ...) will implement without any other file in this package
changing.
"""
