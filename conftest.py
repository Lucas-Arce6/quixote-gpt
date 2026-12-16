"""Configuración de pytest para el Proyecto 4.

Que este archivo exista hace que pytest agregue esta carpeta al path: así los tests pueden hacer
`import minigpt` (el paquete) e importar los programas (`get_book`, `bigram_demo`).
"""

import pytest


@pytest.fixture(autouse=True)
def run_in_a_scratch_folder(tmp_path, monkeypatch):
    """Cada test corre parado en su propia carpeta temporal.

    Los programas guardan en rutas relativas a donde se los corre (`runs/p04/`): así un test nunca
    pisa resultados de verdad.
    """
    monkeypatch.chdir(tmp_path)
