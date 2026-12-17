"""Build system instructions for an EvoTSAD session."""

from pathlib import Path

from .skills import SkillsManager

PROMPTS_NAME = ("IDENTITY.md", "KNOWLEDGE.md", "TOOLS.md", "EXPERIMENT.md")
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[3] / ".agent" / "memory" / "knowledge_base"
COMPONENT_DIRS = {kind: KNOWLEDGE_BASE_DIR / kind for kind in ("detectors", "preprocessors")}


def build_instructions(workspace: Path) -> str:
    """Combine the prompts, project knowledge base, and workspace skills."""

    prompts = {
        filename: (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()
        for filename in PROMPTS_NAME
    }
    catalog = {}
    for kind, directory in COMPONENT_DIRS.items():
        entries = []
        for path in sorted(directory.glob("*.md")):
            _, frontmatter, _ = path.read_text(encoding="utf-8").split("---\n", 2)
            entries.append(frontmatter.strip())
        catalog[kind] = "\n\n".join(entries)
    prompts["KNOWLEDGE.md"] = prompts["KNOWLEDGE.md"].format(**catalog)

    sections = list(prompts.values())
    skills = SkillsManager(workspace)
    skills.discover()
    if skill_catalog := skills.format_prompt_block():
        sections.append(skill_catalog)
    return "\n\n".join(sections)
