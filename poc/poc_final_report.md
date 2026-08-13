# 📄 Reporte Final del PoC: Visión Artificial EPP (Proyecto MEPER)

**Fecha**: Agosto 2026  
**Preparado para**: Fabián y Alan  
**Objetivo**: Validación técnica del motor de visión artificial para la detección de Equipos de Protección Personal (EPP) e integración con la plataforma **Neops**.

---

## 1. Resumen Ejecutivo
Se ejecutó exitosamente una Prueba de Concepto (PoC) para validar la viabilidad técnica de detectar el uso de EPP a través de cámaras utilizando Inteligencia Artificial. Durante el PoC:
- ✅ Se integró el entorno técnico en Python.
- ✅ Se validaron 3 arquitecturas diferentes (Modelos Locales YOLOv8, Modelos Zero-Shot YOLO-World y Roboflow Workflows en la Nube).
- ✅ Se estructuró el envío de alertas (Eventos Neops) en formato JSON.
- ✅ Se extrajo un set de frames de videos de prueba para inicializar el dataset propio de MEPER.

## 2. Benchmark de Performance (Edge vs Cloud)

Para procesar video CCTV en tiempo real, el sistema necesita procesar idealmente a +15 FPS. Comparamos las opciones utilizando los videos de prueba aportados:

| Arquitectura / Modelo | FPS Edge (CPU Local) | FPS Cloud (Roboflow) | Viabilidad para CCTV en vivo |
| :--- | :--- | :--- | :--- |
| **1. YOLOv8n (Nano)** | **~5.71 FPS** | N/A | ✅ **Alta** (Con GPU/Jetson superará 30 FPS) |
| **2. YOLO-World (Zero-Shot)** | ~1.58 FPS | N/A | ❌ **Baja** (Demasiado pesado para tiempo real) |
| **3. Roboflow Workflow API** | N/A | ~0.15 FPS | ❌ **Nula** (Latencia de red: ~6.5 seg/frame) |

> [!TIP]
> **Conclusión del Benchmark:** 
> Procesar video de CCTV subiendo los cuadros a una API Cloud pública **no es viable** por la latencia de red y los costos. La arquitectura ganadora es procesar el video en **Edge (localmente en la fábrica del cliente)** utilizando un modelo ligero como **YOLOv8** y enviando a la Nube (Neops) **únicamente el evento de texto JSON** cuando se detecta una violación.

## 3. Integración con Neops (Estructura de Datos)

Validamos que los modelos de visión artificial pueden mapear las detecciones visuales a eventos estructurados (Neops Events).

**Ejemplo de Payload generado en tiempo real:**
```json
{
  "neops_event": {
    "source": "roboflow_workflows",
    "event_type": "ppe_safety_alert",
    "has_violation": true,
    "violation_count": 1,
    "violation_summary": "1 persons missing hardhat",
    "camera_id": "fabrica_01",
    "timestamp_unix": 1785961971.92
  }
}
```
Esto permite que Neops funcione como el motor de analítica y BI, aislando la complejidad de la visión artificial en un módulo local.

## 4. Construcción del Dataset Propio (El siguiente gran paso)

Se extrajeron exitosamente cuadros (frames) a razón de 1 por segundo de los videos de trabajadores aportados. 

> [!IMPORTANT]
> Los modelos preentrenados genéricos (YOLO COCO) no detectan bien EPP industriales específicos bajo condiciones de iluminación reales de fábrica.
> **Para que la precisión sea comercialmente aceptable, es mandatorio hacer fine-tuning.**

### Siguientes pasos (Roadmap propuesto):
1. **Etiquetado (Labeling)**: Subir los frames extraídos a Roboflow o CVAT para dibujar las cajas (Bounding Boxes) sobre los elementos de protección (cascos, chalecos, antiparras).
2. **Entrenamiento (Fine-tuning)**: Reentrenar YOLOv8 con el dataset etiquetado de MEPER.
3. **Despliegue Edge**: Adquirir una unidad Edge económica (ej. NVIDIA Jetson Orin Nano) para correr el modelo validado directo en RTSP (streaming de las cámaras IP).
4. **Prueba en campo (MVP)**: Probar el sistema en una planta real reportando directo al webhook de Neops.
