# Plan de PoC — Evaluación de opciones de Visión Artificial para detección de EPP (Proyecto MEPER)

## Contexto para el agente

Estás evaluando alternativas técnicas para un sistema que, a partir de video (CCTV, bodycams o wearables), debe:
1. Detectar si los empleados usan correctamente su EPP (casco, chaleco, guantes, botas, lentes, arnés).
2. Identificar condiciones o actos inseguros en el área (zonas restringidas, posturas de riesgo, proximidad a maquinaria).
3. Emitir eventos estructurados (JSON) que luego se integrarán como fuente de datos a **Neops** (no es una app aislada — el resultado de este PoC es un motor de eventos, no un producto final con UI).

No hay que inventar el modelo de detección desde cero: existen modelos preentrenados y datasets públicos de EPP. El objetivo del PoC es **evaluar cuál combinación de modelo + infraestructura da mejor precisión/latencia/costo para las condiciones reales del cliente**, no investigar object detection de cero.

## Objetivo del PoC

Producir un informe comparativo que responda:
- ¿Qué modelo detecta EPP con mejor precisión en condiciones similares a las del cliente (CCTV industrial, posible baja resolución/luz)?
- ¿Conviene procesamiento edge (Jetson/local) o cloud?
- ¿Cuál es el costo real de cómputo por cámara/hora?
- ¿Cuánto esfuerzo de fine-tuning hace falta con datasets públicos vs. data real de MEPER (aún no disponible)?

## Opciones a probar

### 1. YOLO26 (Ultralytics) — fine-tuning supervisado
- Modelo base más reciente y liviano, orientado a deployment en edge.
- Usar dataset público **Construction-PPE** (Ultralytics, 1.416 imágenes, 11 clases: cascos, guantes, chalecos, botas, lentes, y sus ausencias) como punto de partida.
- Buscar 2-3 datasets adicionales en Roboflow Universe con términos "ppe detection", "hard hat detection", "safety vest" para ampliar variedad de ángulos/condiciones.
- Métrica objetivo: mAP50-95 sobre val set + FPS en la infraestructura target.

### 2. YOLO-World / GroundingDINO — detección zero-shot / open-vocabulary
- No requieren entrenamiento previo con clases fijas: se les puede pedir "detectar casco de seguridad" por texto.
- Útil para prototipar rápido antes de tener dataset propio del cliente, y para clases que no estén en el dataset público (ej. "arnés de seguridad", EPP específicos del rubro de MEPER).
- Comparar precisión zero-shot vs. YOLO26 fine-tuneado sobre el mismo set de test.

### 3. Repos de referencia ya funcionales (no reinventar)
- Repos de GitHub con pipeline completo YOLOv8 + PPE (buscar "ppe-detection" topic en GitHub) — usar como base de código, no como producto final.
- `SharpAI/DeepCamera` (ya lo encontró Alan) — evaluar si su pipeline de eventos/alertas sirve como referencia de arquitectura, aunque no se use el proyecto completo.
- Jetson AI Lab / live-vlm-webui — evaluar si un VLM (modelo de visión-lenguaje) corriendo en edge permite detección más flexible de "actos inseguros" (más difícil de捕 con bounding boxes clásicos, ej. "persona corriendo cerca de montacargas").

### 4. Modelo de lenguaje visual (VLM) para actos inseguros complejos
- A diferencia de EPP (objeto fijo, bounding box), los "actos inseguros" (postura, proximidad, comportamiento) son más difíciles de definir con reglas simples.
- Probar un VLM liviano (ej. los sugeridos en Jetson AI Lab) que reciba frames + prompt tipo "¿hay alguna condición insegura en esta imagen?" y comparar contra un enfoque de reglas geométricas (zonas + detección de personas + distancia a maquinaria).

## Setup técnico sugerido para el agente

1. Entorno: Python 3.11, `ultralytics` (YOLO26/YOLOv8), `opencv-python`, `roboflow` (para descargar datasets).
2. Descargar Construction-PPE dataset vía Ultralytics HUB o Roboflow.
3. Entrenar/fine-tunear YOLO26 nano o small (para simular edge) y medium (para simular cloud) — comparar precisión vs. tamaño.
4. Correr inferencia sobre un set de video de prueba (buscar clips públicos de CCTV industrial o simular con webcam) midiendo FPS en CPU y GPU.
5. Repetir el mismo test set con YOLO-World zero-shot.
6. Documentar: mAP, FPS, tamaño del modelo, tiempo de fine-tuning, facilidad de agregar clases nuevas.

## Entregable esperado del agente

Un informe con:
- Tabla comparativa (modelo | mAP | FPS edge | FPS cloud | esfuerzo de fine-tuning | soporta clases custom sin reentrenar)
- Recomendación de arquitectura: qué modelo para EPP (probablemente YOLO fine-tuneado) vs. qué modelo para actos inseguros (probablemente VLM o reglas geométricas)
- Estimación de costo de cómputo por cámara (edge device vs. instancia cloud con GPU)
- Lista de gaps que requieren data real de MEPER para cerrar (clases faltantes, condiciones de luz/cámara no cubiertas por datasets públicos)

## Fuera de alcance de este PoC
- Integración real con Neops (eso es el siguiente paso, una vez validado el motor de detección).
- UI/dashboard — Neops se encarga de eso.
- Definición de presupuesto/tiempos comerciales con el cliente (pendiente del equipo).

## Integración con Roboflow Workflows (Actualizado)

Se ha implementado una integración probada con el workflow **Industrial PPE Safety Alerts** de Roboflow utilizando el SDK oficial (`inference-sdk`). 
- **Script de Integración**: `poc/03_roboflow_workflow.py`
- **Funcionalidad**: Envía imágenes locales al endpoint de inferencia serverless de Roboflow y procesa la respuesta. El script extrae el evento estructurado de seguridad (`neops_event`) y decodifica defensivamente las respuestas para guardar las imágenes (entregadas como blobs en `base64`) a disco para no sobrecargar la memoria de la aplicación.
- **Robustez**: Incluye aserciones defensivas de las claves de respuesta esperadas para validar la inferencia (smoke testing) y gestiona secretos mediante un archivo `.env` local (`ROBOFLOW_API_KEY`).
