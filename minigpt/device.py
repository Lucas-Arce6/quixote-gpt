"""Dónde se hacen las cuentas: la CPU (el procesador) o la GPU (la placa de video).

Analogía: la CPU es un equipo de 6 contadores muy rápidos y versátiles; la GPU es un estadio con
miles de ayudantes más lentos que solo saben sumar y multiplicar, pero todos a la vez. Un GPT es
casi todo multiplicar planillas de números, así que el estadio gana por mucho.
"""

import torch


def pick_device(name: str) -> torch.device:
    """Convierte la perilla `device` en un dispositivo de PyTorch.

    "auto" usa la GPU si PyTorch la ve y si no la CPU; "cuda" exige la GPU (con un mensaje claro
    si no está); "cpu" siempre anda.
    """
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        raise RuntimeError(
            "Pediste la GPU (device=cuda), pero PyTorch no ve ninguna con CUDA. "
            "Probá con --set device=cpu, o revisá el driver de NVIDIA y que PyTorch se haya "
            "instalado con CUDA (la versión tiene que terminar en +cu132)."
        )
    return torch.device("cpu")
