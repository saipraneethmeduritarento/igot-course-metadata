"""The prompt modules, by the version stored with every generated row (`prompt_version`).

Each prompt module defines PROMPT_VERSION. RESOURCE_PROMPT_VERSION and COURSE_PROMPT_VERSION in
src/config.py pick the module each pipeline uses. To add a version, create the module (with its own
PROMPT_VERSION) and add it to PROMPT_MODULES.

From v4 on, a module has one resource system prompt per kind of content (VIDEO, PDF), named
RESOURCE_METADATA_SYSTEM_PROMPT_VIDEO and _PDF; older modules have a single
RESOURCE_METADATA_SYSTEM_PROMPT used for every kind. system_prompt() reads either. Every module has
a single COURSE_METADATA_SYSTEM_PROMPT.
"""

from types import ModuleType

from src.prompts import prompts_v4_1
from src.prompts.previous_iterations import prompts_v1, prompts_v2, prompts_v3, prompts_v3_1, prompts_v4

PROMPT_MODULES: dict[str, ModuleType] = {
    module.PROMPT_VERSION: module
    for module in (prompts_v1, prompts_v2, prompts_v3, prompts_v3_1, prompts_v4, prompts_v4_1)
}

# The kinds of resource that have their own system prompt. A resource is VIDEO when it has a video
# or audio transcript, PDF when it only has PDF text.
VIDEO = "video"
PDF = "pdf"
KINDS = (VIDEO, PDF)

RESOURCE_SYSTEM_PROMPT = "RESOURCE_METADATA_SYSTEM_PROMPT"


def prompts_for(version: str) -> ModuleType:
    """The prompt module of `version`. Raises ValueError for an unknown version."""
    try:
        return PROMPT_MODULES[version]
    except KeyError:
        raise ValueError(
            f"Unknown prompt version {version!r}; known versions: {', '.join(PROMPT_MODULES)}"
        ) from None


def system_prompt(module: ModuleType, name: str, kind: str) -> str:
    """`module.<name>_<KIND>` (e.g. RESOURCE_METADATA_SYSTEM_PROMPT_PDF), or `module.<name>` for a
    module with a single prompt for every kind (v1 to v3.1)."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind {kind!r}; known kinds: {', '.join(KINDS)}")
    prompt = getattr(module, f"{name}_{kind.upper()}", None)
    return prompt if prompt is not None else getattr(module, name)
