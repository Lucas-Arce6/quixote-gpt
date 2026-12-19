"""Tests de la imagen de Docker. No necesitan Docker: revisan los archivos que la arman."""

import ast
import re
from pathlib import Path

from minigpt.books import BOOKS, QUIXOTES

ROOT = Path(__file__).resolve().parents[1]
APP_PACKAGES = {"torch", "numpy", "fastapi", "uvicorn"}


def pins(path: Path) -> dict[str, str]:
    """Las versiones fijas de un requirements: {"torch": "2.15.0+cpu", ...}."""
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, version = (part.strip() for part in line.split("=="))
            found[name.lower()] = version
    return found


def base(version: str) -> str:
    """2.15.0+cpu → 2.15.0: la misma versión, armada para CPU o para CUDA."""
    return version.split("+")[0]


def module_file(module: str) -> Path | None:
    """El archivo de un módulo del proyecto ("minigpt.lens" → minigpt/lens.py), o None."""
    path = ROOT.joinpath(*module.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def loaded_at_start(path: Path, seen: set[str] | None = None) -> set[str]:
    """Las librerías que se cargan al importar un archivo, siguiendo los módulos del proyecto."""
    seen = set() if seen is None else seen
    found = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            # "from minigpt import report" también carga minigpt/report.py
            modules = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for module in modules:
            top = module.split(".")[0]
            found.add(top)
            if top == "minigpt" and module not in seen and (file := module_file(module)):
                seen.add(module)
                found |= loaded_at_start(file, seen)
    return found


def test_docker_uses_the_same_versions():
    docker = pins(ROOT / "requirements-docker.txt")
    local = pins(ROOT / "requirements.txt")
    assert docker.keys() == APP_PACKAGES  # solo lo que usa la app
    for name, version in docker.items():
        assert base(version) == base(local[name]), f"{name}: {version} contra {local[name]}"


def test_docker_torch_is_cpu_only():
    text = (ROOT / "requirements-docker.txt").read_text(encoding="utf-8")
    assert pins(ROOT / "requirements-docker.txt")["torch"].endswith("+cpu")
    assert "download.pytorch.org/whl/cpu" in text


def test_the_app_does_not_need_training_libraries():
    # La imagen no trae matplotlib: si la lupa lo importara, adentro de la caja no arrancaría.
    loaded = loaded_at_start(ROOT / "lens.py")
    assert APP_PACKAGES - {"numpy"} <= loaded  # el seguidor de imports llega hasta el fondo
    assert "matplotlib" not in loaded
    assert "matplotlib" in loaded_at_start(ROOT / "write.py")  # y lo detectaría


def test_the_image_carries_everything_the_app_reads():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    copied = " ".join(re.findall(r"^COPY (.+) \S+$", dockerfile, re.MULTILINE)).split()
    for needed in ("requirements-docker.txt", "lens.py", "minigpt", "models"):
        assert needed in copied, needed
    for key in QUIXOTES:
        assert f"books/{BOOKS[key].filename}" in copied  # el control de copia los lee
    for path in copied:
        assert (ROOT / path).exists(), path


def test_the_image_runs_as_a_normal_user():
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER lens\n" in dockerfile
    assert '"--host", "0.0.0.0", "--no-browser"' in dockerfile
