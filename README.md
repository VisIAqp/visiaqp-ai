# visiaqp-ai

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![YOLO](https://img.shields.io/badge/Ultralytics-YOLO26-informational)
![Estado](https://img.shields.io/badge/estado-en%20desarrollo-yellow)

Servicio de visión artificial del sistema **VisIAqp**. Detecta y sigue peatones en video (cámara IP, webcam o archivo) con YOLO, agrega los conteos por ventana de tiempo y los envía al backend.

Se ejecuta de forma **independiente** al backend FastAPI, para aislar el consumo de CPU/GPU que implica procesar video. Este servicio *envía* datos a la API; la API no lo invoca.

## Características

- Detección de personas con YOLO y tracking con ByteTrack, para evitar el doble conteo.
- Muestreo por `target_fps`: analiza siempre la misma cantidad de imágenes por segundo de contenido, sin importar el FPS original de cada cámara.
- Filtrado por zonas de interés definidas como polígonos.
- Fechas de **evento**: los resultados llevan el momento en que ocurrió lo grabado, no el de procesamiento, y no dependen de la velocidad de la CPU.
- Lista de cámaras obtenida del backend, con respaldo local para pruebas sin backend disponible.
- Ciclo de vida de cada procesamiento (creación, resultados por ventana, cierre), reportado al backend.
- Envío HTTP con reintentos y respaldo local si la API no responde.
- Configuración por entorno (`dev` / `prod`).
- Compatible con archivos de video, webcam y streams RTSP/HTTP.

## Arquitectura

```mermaid
flowchart LR
    A[VideoSource] --> B[PedestrianTracker]
    B --> C[ZoneManager]
    C --> D[ZoneAnalyzer]
    D --> E[Notifier]
    E -->|HTTP| F[(api-backend)]
    E -.->|si falla| G[data/logs/*.jsonl]
```

| Etapa | Responsabilidad |
|---|---|
| `VideoSource` | Lee frames, calcula cuántos omitir para alcanzar `target_fps` y entrega el tiempo transcurrido de cada frame |
| `PedestrianTracker` | Detecta personas y les asigna un `track_id` estable |
| `ZoneManager` | Descarta las detecciones fuera del polígono de la cámara |
| `ZoneAnalyzer` | Agrega por ventana de tiempo y produce un resultado crudo |
| `Notifier` | Obtiene cámaras, gestiona el ciclo de vida del procesamiento y envía resultados, con reintentos |

El motor **no clasifica** la concentración (`bajo`/`medio`/`alto`): solo envía conteos crudos por ventana. Esa clasificación la calcula el backend con los umbrales definidos por zona.

## Estructura del proyecto

```
visiaqp-ai/
├── config/
│   ├── config.base.yaml     # Configuración común a todos los entornos
│   ├── config.dev.yaml      # Overrides de desarrollo (incluye cameras_fallback)
│   └── config.prod.yaml     # Overrides de producción
├── src/
│   ├── __init__.py
│   ├── video_source.py      # Lectura de video (archivo, webcam, RTSP/HTTP)
│   ├── tracker.py           # Detección con YOLO + tracking con ByteTrack
│   ├── zones.py             # Zonas de interés (polígonos)
│   ├── analyzer.py          # Ventanas de tiempo y resultados por zona
│   ├── notifier.py          # Cámaras, ciclo de vida del procesamiento y envío HTTP
│   └── visualizer.py        # Ventana de depuración (solo desarrollo)
├── models/                  # Pesos YOLO (no versionados)
├── data/
│   ├── videos/               # Videos de prueba (no versionados)
│   └── logs/                 # Respaldo local de envíos fallidos (no versionado)
├── tests/                   # Pruebas unitarias
├── main.py                  # Punto de entrada: orquesta el pipeline
├── requirements.txt         # Dependencias
├── .env.template            # Plantilla de variables de entorno
└── README.md
```

## Requisitos

- Python 3.13 de 64 bits para las versiones fijadas en requirements.txt
- Conexión a internet en la primera ejecución (se descargan los pesos del modelo)
- GPU NVIDIA con CUDA (opcional; mejora el rendimiento, pero el sistema funciona en CPU)

## Instalación

```bash
# 1. Clonar el repositorio
git clone <url-del-repositorio>
cd visiaqp-ai

# 2. Crear y activar el entorno virtual
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate

# 3. Instalar dependencias
python -m pip install -r requirements.txt

# 4. Crear el archivo de entorno
copy .env.template .env             # Linux/macOS: cp .env.template .env
```

## Configuración

### Variables de entorno (`.env`)

| Variable | Descripción | Valor por defecto |
|---|---|---|
| `API_BASE_URL` | URL base del backend | `http://localhost:8000` |
| `API_TOKEN` | Token de autenticación (si el backend lo exige) | *(vacío)* |
| `VISIAQP_ENV` | Entorno a cargar: `dev` o `prod` | `dev` |

### Configuración por entorno

`config/config.base.yaml` define lo común a todos los entornos (modelo, tracker, análisis, endpoints del notifier, logging). `config.dev.yaml` y `config.prod.yaml` sobrescriben solo lo que cambia:

| Clave | Desarrollo | Producción |
|---|---|---|
| `model.device` | `cpu` | `cuda:0` |
| `logging.level` | `DEBUG` | `WARNING` |
| `visualizer.enabled` | `true` | `false` |
| `fallback_to_local_cameras` | `true` | `false` |
| `cameras_fallback` | video de prueba local | *(no definido)* |

El entorno activo se selecciona con `VISIAQP_ENV` en `.env`.

Los ajustes de ByteTrack se editan en `config/bytetrack.visiaqp.yaml`. El valor de `tracker.config_file` se resuelve desde la carpeta de configuración y puede sobrescribirse por entorno. Reinicia el motor para cargar los cambios. `model.confidence_threshold` controla el filtro de YOLO antes del seguimiento.

### Fuentes de video soportadas

```yaml
source: "data/videos/demo.mp4"                            # archivo local
source: 0                                                 # webcam
source: "http://192.168.0.105:8080/video"                 # cámara IP (app IP Webcam)
source: "rtsp://usuario:clave@192.168.0.20:554/stream"    # cámara RTSP
```

Webcams y URLs (`http://`, `https://`, `rtsp://`, `rtmp://`) se tratan como fuentes en vivo; todo lo demás se trata como archivo.

### Fecha del evento

Los resultados llevan la fecha y hora en que **ocurrió** lo grabado, no la de procesamiento:

- **Fuente en vivo:** se usa la hora actual como inicio, y cada frame suma los segundos transcurridos.
- **Archivo de video:** se usa `event_start` (definido en la configuración de la cámara) como inicio, y se suma la posición real dentro del video. El resultado es el mismo sin importar qué tan rápido procese la CPU.
- **Archivo sin `event_start`:** se asume la hora actual y se registra una advertencia.

`event_start` solo aplica a `cameras_fallback`, para pruebas locales con archivos. Cuando los videos se suban desde una interfaz, la fecha deberá provenir de ese flujo.

## Uso

```bash
python main.py
```

Las cámaras se procesan de forma secuencial. Si una no puede abrirse, se registra el error y se continúa con las demás.

## Origen de las cámaras

Al iniciar, el motor solicita la lista de cámaras activas al backend (`GET /api/camaras`). Si el backend no responde y `fallback_to_local_cameras` está activo, se usa `cameras_fallback` de la configuración del entorno. En `config.prod.yaml` este respaldo está desactivado: en producción las cámaras siempre provienen del backend.

## Ciclo de vida de un procesamiento

Por cada cámara, el motor reporta tres momentos al backend:

1. **Creación** (`POST /api/procesamientos`): al abrir la fuente de video, con `id_zona`, `id_camara`, `tipo_fuente` (`video` o `stream`) y `fecha_captura_inicio`. El backend devuelve un `id_procesamiento`.
2. **Resultados por ventana** (`POST /api/procesamientos/{id}/resultados`): uno por cada ventana cerrada, asociado al `id_procesamiento`.
3. **Cierre** (`PATCH /api/procesamientos/{id}`): al terminar el video o fallar la fuente, con el estado final (`completado` o `error`) y la fecha de cierre.

Si la creación falla, el motor sigue procesando: cada resultado se guarda en el respaldo local en vez de enviarse, y no se intenta cerrar un procesamiento que nunca se creó.

### Ejemplo de resultado enviado

```json
{
  "id_zona": 1,
  "id_camara": 1,
  "periodo_inicio": "2026-09-20T14:30:00.200000",
  "periodo_fin": "2026-09-20T14:30:10.200000",
  "cantidad_peatones": 39,
  "confianza_promedio": 0.62
}
```

`cantidad_peatones` cuenta personas únicas dentro de la ventana. Si el video termina antes de completar una ventana, esta se envía igualmente como ventana parcial.

### Respaldo local

Con `logging.fallback_to_local_log` activo, el motor guarda cada ventana de medición en un archivo JSONL bajo `data/logs/resultados_pendientes/` antes de enviarla. Los archivos quedan separados por `API_BASE_URL` y se retiran al recibir el identificador del resultado guardado.

Los modos `camaras` y `videos` reintentan la entrega en segundo plano cada cinco segundos, incluidas las ventanas pendientes de una ejecución anterior. La API conserva la clave original de cada ventana y acepta recuperarla aunque su procesamiento esté cerrado. Los rechazos definitivos se conservan en `rechazados/` para revisión.

Los fallos de cierre y los resultados sin un procesamiento asociado quedan como diagnóstico en `fallback_*.jsonl`. El reenvío automático lee la nueva cola de ventanas.

## Solución de problemas

| Síntoma | Causa probable |
|---|---|
| `No se pudo abrir la fuente de video` | Ruta incorrecta, webcam ocupada, o IP/puerto distinto al actual del stream |
| Error al cargar el modelo en la primera ejecución | Los pesos `.pt` se descargan automáticamente y requieren internet |
| `KeyError` al iniciar | Falta una clave en la configuración del entorno activo |
| Pausas largas durante el procesamiento | El backend no está corriendo: se agotan los reintentos en cada llamada y los datos quedan en `data/logs/` |
| El stream de la cámara IP no conecta | PC y cámara en redes distintas, o URL con `https://` en vez de `http://` |
| No se procesa ninguna cámara | El backend no respondió y `fallback_to_local_cameras` está en `false` (comportamiento esperado en `prod`) |

## Limitaciones conocidas

- Con el backend caído, cada llamada bloquea el procesamiento mientras se agotan los reintentos. En cámaras en vivo esto implica perder frames durante ese lapso.
- Las fechas no incluyen zona horaria.
- No existe un mecanismo de alerta temprana independiente de la ventana de análisis: una aglomeración de riesgo se reporta recién al cerrar la ventana en curso (hasta `window_seconds`).

## Proyectos relacionados

- `visiaqp-api`: API REST (FastAPI) y base de datos (MySQL)
- `visiaqp-client`: dashboard web (Angular)
