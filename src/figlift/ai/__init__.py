"""Optional AI labels (Phase 3): a local vision model names a figure's parts.

Numbers never come from a model. The model only proposes words: the chart type, the axis titles and units and
the legend's series names; the user checks and applies them. Everything runs on the user's own computers:
this one, or another of them reached over Tailscale through a FigLift worker (``ai.worker``). FigLift works
fully without any of this; with AI labels off, the user types those names.

Modules (standard library only, no Qt):

- ``labels``: the request and proposal types and the Ollama client that asks a model.
- ``busy``: whether this computer is busy with other work (e.g. QuantaBench) and should not take a request.
- ``worker``: ``figlift-cli worker``, a small HTTP service that labels figures for the other computers.
- ``router``: picks the first free computer (the workers in settings, then this computer) for a request.
"""
