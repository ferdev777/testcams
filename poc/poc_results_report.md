# Informe de Benchmark: Visión Artificial EPP (PoC MEPER)

A partir de los videos provistos, corrimos una prueba comparativa para evaluar tres alternativas distintas en términos de FPS (Frames Per Second) y latencia.

## 📊 Tabla Comparativa de Modelos

| Modelo / Enfoque | FPS Edge (CPU Local) | FPS Cloud (Roboflow API) | Esfuerzo de Fine-tuning | Soporta clases custom sin reentrenar |
| :--- | :--- | :--- | :--- | :--- |
| **YOLOv8n (Nano)** | **~5.71 FPS** | N/A | Alto (requiere dataset anotado) | ❌ No (limitado a clases entrenadas) |
| **YOLO-World (Zero-Shot)** | ~1.58 FPS | N/A | Bajo (prompt based) | ✅ Sí (se le pide texto, ej: "casco") |
| **Roboflow Workflow** | N/A | **~0.15 FPS** | Medio/Bajo (visual config) | ❌/✅ (depende de los modelos en el pipeline)|

> [!NOTE]
> Las pruebas *Edge* se hicieron utilizando la CPU de tu máquina simulando el hardware que podríamos tener en la fábrica. Con una GPU dedicada (NVIDIA Jetson, por ejemplo) los FPS de YOLOv8 podrían saltar a +30 FPS fácilmente.

## 💡 Análisis y Recomendación de Arquitectura

1. **Latencia del Cloud es el Cuello de Botella**: Enviar imágenes constantemente al cloud (0.15 FPS, es decir, ~6.5 segundos por frame) **no sirve para detección en tiempo real** de video contínuo desde CCTV. Subir video frame-a-frame por HTTP genera demasiada latencia de red y costos de API.
2. **YOLO-World es muy lento para Edge**: Aunque es excelente porque no hay que entrenarlo para nuevas clases, procesa a 1.58 FPS en CPU. Es muy pesado.
3. **Recomendación para MEPER**:
   - **Para video en tiempo real (CCTV)**: La única forma escalable es usar procesamiento **Edge local (en la fábrica)** corriendo un modelo liviano y entrenado específicamente como **YOLOv8 Nano/Small**. Luego de detectar el evento, se manda solo el JSON a Neops (eso es instantáneo y barato).
   - **¿Qué pasa con Roboflow Workflows?**: Son espectaculares, pero para conectarlos a un stream de video en vivo (RTSP/CCTV) habría que hacer el deploy del servidor de inferencia de Roboflow en un equipo local en la red de MEPER (Self-Hosted), en lugar de la API Serverless pública que usamos.

> [!IMPORTANT]
> **Siguientes pasos bloqueados**: Ya tenemos el motor de inferencia y la prueba de FPS. Para que YOLO detecte los EPP específicos de MEPER rápido (YOLOv8), **necesitamos armar el dataset real** con imágenes de sus plantas.

¿Querés que hagamos el script para anotar y preparar el entrenamiento (fine-tuning) del modelo propio, o armamos la presentación final de este PoC para mostrarle los números a Fabián?
