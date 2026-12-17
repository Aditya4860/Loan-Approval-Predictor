import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_TARGETS = {"install", "train", "evaluate", "api", "app", "test", "lint"}


def makefile_targets() -> set[str]:
    text = (ROOT / "Makefile").read_text()
    return set(re.findall(r"^([a-z]+):", text, flags=re.MULTILINE))


def test_makefile_has_every_required_target() -> None:
    assert makefile_targets() >= REQUIRED_TARGETS


def test_ci_lints_tests_and_reproduces_training_with_make() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    commands = [
        step["run"] for job in workflow["jobs"].values() for step in job["steps"] if "run" in step
    ]
    for target in ["install", "lint", "test", "train", "evaluate"]:
        assert f"make {target}" in commands


def test_ci_starts_the_containers_and_smoke_tests_them() -> None:
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    steps = workflow["jobs"]["containers"]["steps"]
    assert "make smoke" in [step.get("run") for step in steps]
    assert "smoke" in makefile_targets()
    assert "scripts.smoke_test_containers" in (ROOT / "Makefile").read_text()


def test_streamlit_cloud_files_install_the_package_and_lightgbm_runtime() -> None:
    requirements = (ROOT / "requirements.txt").read_text().split()
    packages = (ROOT / "packages.txt").read_text().split()
    assert "-e" in requirements
    assert ".[app]" in requirements
    assert "libgomp1" in packages
    assert (ROOT / "models" / "loan_model.joblib").exists()
