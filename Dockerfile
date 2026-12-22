# La lupa en una caja: la app con sus dos modelos y PyTorch solo CPU.
#
#   docker build -t quixote-gpt .
#   docker run --rm -p 127.0.0.1:8000:8000 quixote-gpt
#
# y abrí http://127.0.0.1:8000. La lupa no guarda nada: no hace falta ningún volumen.

FROM python:3.13-slim

# Sin archivos .pyc, la salida de print al toque (si no, aparece tarde en `docker logs`) y pip
# sin caché (la imagen queda más chica).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# Cada pedido corre en un hilo, y Linux le arma a cada hilo su propio depósito de memoria, que casi
# no devuelve: con ocho visitas la caja llegaba a 468 MB, y el servidor gratis la corta en 512. Con
# dos depósitos para todos, 370.
ENV MALLOC_ARENA_MAX=2

WORKDIR /app

# Primero solo las librerías: Docker arma la imagen por capas y reusa las que no cambiaron. Si
# cambia el código pero no las librerías, no vuelve a bajar PyTorch.
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Un usuario sin permisos de administrador: si alguien encontrara un agujero en la app, no manda
# en la caja.
RUN useradd --create-home --uid 1000 lens

# Los libros viajan con la app: el control de "¿copia el libro?" compara contra ellos.
COPY books/quixote_en.txt books/quijote_es.txt books/
COPY models models
COPY minigpt minigpt
COPY lens.py ./

USER lens
EXPOSE 8000

# Adentro de la caja hay que escuchar en 0.0.0.0 (en 127.0.0.1, Docker no le puede pasar los
# pedidos). Quién la ve desde afuera lo decide `docker run -p 127.0.0.1:8000:8000`: solo esta compu.
CMD ["python", "lens.py", "--host", "0.0.0.0", "--no-browser"]
