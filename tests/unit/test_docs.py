"""Links and file names in the guides must exist.

If this fails after you moved or renamed something, update the guide it names.
"""

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).parents[2]
GUIDES = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted((ROOT / "docs").glob("*.md"))]
# Files that the reader makes, not files of the project.
MADE_BY_THE_READER = {"worlds/my-world.sdf", "src/robotlab/estimation/my_filter.py"}


def anchors(guide: Path) -> set[str]:
    """GitHub's link names of the headings: "My first run" is my-first-run."""
    headings = re.findall(r"^#+ (.*)$", guide.read_text(), re.M)
    plain = (re.sub(r"[`*]", "", heading).strip().lower() for heading in headings)
    return {re.sub(r"[^\w\- ]", "", text).replace(" ", "-") for text in plain}


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.name)
def test_links_lead_somewhere(guide):
    for link in re.findall(r"\]\(([^)\s]+)\)", guide.read_text()):
        if link.startswith("http"):
            continue
        name, _, anchor = link.partition("#")
        target = (guide.parent / name).resolve() if name else guide
        assert target.exists(), f"{guide.name}: {link}"
        if anchor and target.suffix == ".md":
            assert anchor in anchors(target), f"{guide.name}: no heading for {link}"


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.name)
def test_named_project_files_exist(guide):
    pattern = r"(?<![\w/.-])(?:configs|worlds|src|tests)/[\w/.-]+\.\w+"
    named = set(re.findall(pattern, guide.read_text())) - MADE_BY_THE_READER
    missing = sorted(name for name in named if not (ROOT / name).exists())
    assert not missing, f"{guide.name} names missing files"
