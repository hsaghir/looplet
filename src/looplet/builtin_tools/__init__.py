"""Built-in tools any Looplet cartridge can opt into.

A cartridge enables built-ins by listing them in ``config.yaml``::

    builtin_tools:
      - subagent
      - scaffold_cartridge

The loader looks each name up here at cartridge-load time and
registers it in the tool registry alongside the cartridge's
own ``tools/<name>/`` directories.

Built-ins live here (rather than in every cartridge's ``tools/``)
so they evolve with looplet: a new release ships an improved tool
and every cartridge using ``builtin_tools:`` picks it up
immediately, no per-cartridge edit needed.

Currently shipped built-ins:

* ``subagent`` - invoke another cartridge as a synchronous sub-loop.
* ``scaffold_cartridge`` - create a stubbed cartridge skeleton in one
  call (agent-callable wrapper around
  :func:`looplet.cartridge.scaffold.scaffold_cartridge`).
* ``search_skills`` - list installed agentskills.io SKILL.md bundles by
  task description without loading them.
* ``activate_skill`` - load one SKILL.md body into subsequent prompts.
* ``list_tool_results`` - discover retained result references.
* ``read_tool_result`` - read a bounded page or JSON field from retained evidence.
* ``search_tool_result`` - find literal text with bounded excerpts and offsets.
* ``read_artifact_slice`` - read a bounded slice or line range from a spilled artifact.
* ``search_artifact`` - search literal text inside a spilled artifact.

Adding a new built-in: write a small module exposing a ``SPEC``
:class:`looplet.tools.ToolSpec`, then list its ``name`` in
:data:`AVAILABLE` below.
"""

from __future__ import annotations

from looplet.builtin_tools.scaffold_cartridge import SPEC as _SCAFFOLD_SPEC
from looplet.builtin_tools.skills import (
    ACTIVATE_SPEC as _ACTIVATE_SKILL_SPEC,
)
from looplet.builtin_tools.skills import (
    SEARCH_SPEC as _SEARCH_SKILLS_SPEC,
)
from looplet.builtin_tools.subagent import SPEC as _SUBAGENT_SPEC
from looplet.builtin_tools.tool_results import ARTIFACT_SPECS as _ARTIFACT_SPECS
from looplet.builtin_tools.tool_results import RECALL_SPEC as _RECALL_SPEC
from looplet.builtin_tools.tool_results import SPECS as _RESULT_SPECS
from looplet.builtin_tools.tool_search import SPEC as _TOOL_SEARCH_SPEC
from looplet.tools import ToolSpec

_RAW_SPECS: tuple[ToolSpec, ...] = (
    _SUBAGENT_SPEC,
    _SCAFFOLD_SPEC,
    _SEARCH_SKILLS_SPEC,
    _ACTIVATE_SKILL_SPEC,
    _RECALL_SPEC,
    _TOOL_SEARCH_SPEC,
    *_RESULT_SPECS,
    *_ARTIFACT_SPECS,
)

AVAILABLE: dict[str, ToolSpec] = {spec.name: spec for spec in _RAW_SPECS}


def get_builtin_tool(name: str) -> ToolSpec | None:
    """Return the :class:`ToolSpec` for a built-in tool by name, or None."""
    return AVAILABLE.get(name)


__all__ = ["AVAILABLE", "get_builtin_tool"]
