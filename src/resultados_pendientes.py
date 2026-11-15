"""Cola local de ventanas, con un archivo JSONL inmutable por envío."""

import hashlib
import json
import os
import tempfile
import threading
import time
from bisect import bisect_right
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from loguru import logger

from src.notifier import Notifier


INTERVALO_SEG = 5
TAMANO_LOTE = 50


def _directorio(api_base_url: str, log_cfg: dict) -> Path:
    destino = hashlib.sha256(api_base_url.encode("utf-8")).hexdigest()
    return Path(log_cfg.get("log_dir", "data/logs")) / "resultados_pendientes" / destino


def guardar(notifier: Notifier, log_cfg: dict, id_procesamiento: int, datos: dict) -> Path:
    directorio = _directorio(notifier.api_base_url, log_cfg)
    directorio.mkdir(parents=True, exist_ok=True)
    ruta = directorio / f"{time.time_ns()}_{uuid4().hex}.jsonl"
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directorio, suffix=".tmp", delete=False
        ) as archivo:
            temporal = Path(archivo.name)
            json.dump({"id_procesamiento": id_procesamiento, "payload": datos}, archivo, ensure_ascii=False)
            archivo.write("\n")
            archivo.flush()
            os.fsync(archivo.fileno())
        temporal.replace(ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)
    return ruta


def retirar_confirmado(ruta: Path) -> None:
    try:
        ruta.unlink(missing_ok=True)
    except OSError:
        logger.exception(f"No se pudo retirar el resultado confirmado: {ruta}")


def _conservar_rechazado(ruta: Path) -> None:
    rechazados = ruta.parent / "rechazados"
    rechazados.mkdir(exist_ok=True)
    try:
        ruta.replace(rechazados / ruta.name)
    except FileNotFoundError:
        return
    logger.error(f"Resultado pendiente requiere revisión: {rechazados / ruta.name}")


def _leer(ruta: Path) -> tuple[int, dict]:
    registro = json.loads(ruta.read_text(encoding="utf-8"))
    if isinstance(registro, dict):
        id_procesamiento = registro.get("id_procesamiento")
        datos = registro.get("payload")
        if (
            type(id_procesamiento) is int
            and id_procesamiento > 0
            and isinstance(datos, dict)
            and isinstance(datos.get("clave_ventana"), str)
            and datos["clave_ventana"]
        ):
            return id_procesamiento, datos
    raise ValueError("Falta el procesamiento original o la clave de ventana")


def _reenviar_lote(
    notifier: Notifier, directorio: Path, detener: threading.Event, ultimo_fallo: Path | None
) -> Path | None:
    rutas = sorted(directorio.glob("*.jsonl"))
    if ultimo_fallo is not None:
        siguiente = bisect_right(rutas, ultimo_fallo)
        rutas = rutas[siguiente:] + rutas[:siguiente]

    for ruta in rutas[:TAMANO_LOTE]:
        if detener.is_set():
            break
        try:
            id_procesamiento, datos = _leer(ruta)
        except FileNotFoundError:
            continue
        except ValueError:
            _conservar_rechazado(ruta)
            continue
        except OSError:
            logger.exception(f"No se pudo leer el resultado pendiente: {ruta}")
            continue

        estado = notifier.reenviar_resultado(id_procesamiento, datos)
        if estado == "confirmado":
            retirar_confirmado(ruta)
        elif estado == "rechazado":
            _conservar_rechazado(ruta)
        else:
            # Reduce peticiones en un corte y da paso a otras ventanas en el ciclo siguiente.
            return ruta
    return None


@contextmanager
def reenvio_automatico(notifier: Notifier, log_cfg: dict):
    directorio = _directorio(notifier.api_base_url, log_cfg)
    detener = threading.Event()

    def ejecutar():
        ultimo_fallo = None
        while not detener.is_set():
            try:
                ultimo_fallo = _reenviar_lote(notifier, directorio, detener, ultimo_fallo)
            except OSError:
                logger.exception("No se pudo acceder a la cola de resultados pendientes")
            detener.wait(INTERVALO_SEG)

    hilo = threading.Thread(target=ejecutar, name="reenvio-resultados", daemon=True)
    hilo.start()
    try:
        yield
    finally:
        detener.set()
        hilo.join(timeout=notifier.timeout_seconds + 1)
