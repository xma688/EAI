"""Freeze the project's installed dependency closure, excluding unrelated base packages."""
import importlib.metadata as metadata
from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def main():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pending = project["dependencies"] + project["optional-dependencies"]["dev"]
    versions = {}
    while pending:
        requirement = Requirement(pending.pop())
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(requirement.name)
        distribution = metadata.distribution(name)
        if distribution.version not in requirement.specifier:
            raise RuntimeError(f"Unsatisfied installed requirement: {requirement}")
        if name in versions:
            continue
        versions[name] = distribution.version
        pending.extend(distribution.requires or [])
    text = "# Verified Windows / Python 3.13 environment; regenerate only before freezing runs.\n"
    text += "# PyTorch wheel/CUDA build is recorded separately in each runtime.json.\n"
    text += "\n".join(f"{name}=={versions[name]}" for name in sorted(versions)) + "\n"
    (root / "requirements-lock.txt").write_text(text, encoding="utf-8")
    print(f"Pinned {len(versions)} project and test dependencies")


if __name__ == "__main__":
    main()
