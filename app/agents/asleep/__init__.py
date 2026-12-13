"""Tools put to sleep by the owner's order: the code is kept, unreachable.

``tool_registry.tool_modules`` discovers ``app.agents.base`` and the hats
only, so nothing here registers, reaches a tool list or loads a catalogue
hint. A module here is deleted once the live check of its replacement
passes; nothing may import it from product code.
"""
