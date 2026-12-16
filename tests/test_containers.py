from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile"
COMPOSE_FILE = ROOT / "docker-compose.yml"
DOCKERIGNORE = ROOT / ".dockerignore"


def dockerfile_instructions() -> list[tuple[str, str]]:
    """Instructions as (keyword, arguments), with line continuations joined."""
    joined = DOCKERFILE.read_text().replace("\\\n", " ")
    instructions = []
    for line in joined.splitlines():
        if line.strip():
            keyword, _, arguments = line.strip().partition(" ")
            instructions.append((keyword.upper(), arguments.strip()))
    return instructions


def final_stage() -> list[tuple[str, str]]:
    instructions = dockerfile_instructions()
    last_from = max(i for i, (keyword, _) in enumerate(instructions) if keyword == "FROM")
    return instructions[last_from:]


def copied_sources() -> list[str]:
    sources = []
    for keyword, arguments in dockerfile_instructions():
        parts = [part for part in arguments.split() if not part.startswith("--")]
        if keyword == "COPY" and "--from" not in arguments:
            sources += parts[:-1]
    return sources


def test_runtime_image_is_slim_and_runs_as_a_non_root_user() -> None:
    stage = final_stage()
    assert stage[0][1].startswith("python:3.12-slim")
    users = [arguments for keyword, arguments in stage if keyword == "USER"]
    assert users
    assert users[-1] not in ("root", "0")


def test_every_copied_file_exists_and_is_not_docker_ignored() -> None:
    ignored = {line.strip() for line in DOCKERIGNORE.read_text().splitlines() if line.strip()}
    for source in copied_sources():
        assert (ROOT / source).exists(), source
        assert not any(source == rule or source.startswith(f"{rule}/") for rule in ignored)


@pytest.fixture(scope="module")
def services() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text())["services"]


def test_compose_runs_the_api_and_the_app_on_their_ports(services: dict) -> None:
    assert services["api"]["ports"] == ["8000:8000"]
    assert services["app"]["ports"] == ["8501:8501"]


def test_compose_commands_point_at_files_in_the_repository(services: dict) -> None:
    api_module = services["api"]["command"][1].split(":")[0]
    assert (ROOT / (api_module.replace(".", "/") + ".py")).exists()
    app_script = services["app"]["command"][2]
    assert (ROOT / app_script).exists()
