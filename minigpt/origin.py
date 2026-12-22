"""La dirección de un sitio ("origin"), como la compara el navegador (etapa 6).

Vive aparte de `lens.py` para que la usen los dos programas de la demo online: el que levanta
la API y `build_page.py`, que arma la página.
"""

from urllib.parse import urlsplit


def check_origin(origin: str) -> str:
    """Una dirección de sitio como la manda el navegador: esquema y sitio, sin barra final.

    El navegador la manda siempre igual (en minúsculas, sin usuario y sin el puerto de siempre) y
    la API la compara letra por letra. Con barra final ("https://usuario.github.io/"), con una ruta
    ("/quixote-gpt") o con ":443" nunca coincidiría, y la API rechazaría a su propia página sin
    decir por qué. Las mayúsculas se arreglan solas; lo demás frena con un mensaje.
    """
    parts = urlsplit(origin.strip())
    default_port = {"http": 80, "https": 443}.get(parts.scheme.lower())
    try:
        port = parts.port
    except ValueError:  # un puerto que no es un número
        port = -1
    if (
        default_port is None
        or not parts.hostname
        or parts.path
        or parts.query
        or parts.fragment
        or "@" in parts.netloc
        or port in (default_port, -1)
    ):
        raise ValueError(
            f'"{origin}" no es la dirección de un sitio: va el esquema y el sitio, sin ruta, sin '
            f"barra final y sin el puerto de siempre, por ejemplo https://usuario.github.io"
        )
    return f"{parts.scheme}://{parts.netloc}".lower()
