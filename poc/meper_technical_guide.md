<div style="page-break-before: always;"></div>

# 📄 Guía Experta y Reporte Final: Proyecto MEPER (Visión Artificial)

**Fecha**: Agosto 2026  
**Preparado para**: Fabián y Alan  
**Objetivo**: Consolidar toda la investigación, decisiones técnicas, análisis de herramientas, precios, licencias y arquitectura del proyecto MEPER (Detección de EPP con IA) para dotar al equipo del conocimiento nivel "Experto" de cara al cliente.

---

## 1. El Concepto Core (Lo que hay que explicarle al cliente)

El sistema **MEPER no es una aplicación de escritorio ni un dashboard visual complejo**, es un **Motor de Eventos**. 
La Visión Artificial procesa el video de las cámaras (CCTV/Bodycams), detecta violaciones (ej. falta de casco), y emite un mensaje estructurado (JSON). Ese mensaje viaja hacia **Neops**, que es la verdadera interfaz donde el cliente verá las alertas y estadísticas. 

**¿Por qué esto es brillante?** Porque desacopla el trabajo pesado y costoso (procesar video con IA) de la plataforma de negocio (Neops).

---

## 2. Análisis de las Herramientas Investigadas

Durante la Prueba de Concepto (PoC) investigamos múltiples herramientas. A continuación, el detalle de cada una, qué hace, sus precios, licencias y por qué las elegimos (o descartamos).

### A. YOLOv8 / YOLO11 (Ultralytics)
**¿Qué es?** Es el estándar de la industria (State-of-the-Art) para "Object Detection" en tiempo real. Pertenece a la familia YOLO (You Only Look Once).
- **Por qué nos gustó:** Es extremadamente rápido. Su versión más pequeña (YOLOv8 Nano) es capaz de correr en procesadores de bajo costo (Edge) superando los 30 cuadros por segundo (FPS) si hay aceleración por hardware. Además, tiene una comunidad gigante.
- **Por qué le ganó a otras opciones:** Balance perfecto entre precisión y velocidad. Otras redes como Faster R-CNN son más precisas pero demasiado lentas para video en vivo.
- **Licencia ⚠️ (Crítico para el cliente):** 
  - Ofrecen **AGPL-3.0**: Es 100% gratis siempre y cuando MEPER sea de código abierto (Open Source). Si usamos AGPL, el código fuente de MEPER tendría que ser público.
  - **Enterprise License:** Para código cerrado (uso comercial privado como Neops), Ultralytics cobra una licencia comercial. 
- **Precios Comerciales:** No tienen precio público fijo, se negocia directo con ellos. Normalmente, arranca en los miles de dólares anuales según el volumen de despliegue. *Nota: Existen alternativas open-source puras (Apache 2.0) como YOLOv7 o YOLOX si el cliente no quiere pagar licencias de YOLOv8/11.*

### B. YOLO-World (Zero-Shot Detection)
**¿Qué es?** Un modelo revolucionario que no necesita ser entrenado previamente con imágenes. Se le pasa texto (ej. "persona sin casco") y lo busca en la imagen usando comprensión de lenguaje natural.
- **Por qué lo probamos:** Prometía saltarnos la fase costosa de juntar miles de imágenes y entrenar el modelo.
- **Por qué lo descartamos:** **Es demasiado pesado.** En nuestras pruebas (CPU local), corrió a 1.58 FPS vs los 5.71 FPS de YOLOv8n. Para cámaras de seguridad en vivo, causaría cuellos de botella gigantes a menos que el cliente pague hardware carísimo.
- **Licencia:** GPL-3.0.

### C. Roboflow
**¿Qué es?** Una plataforma "end-to-end" de MLOps (Machine Learning Operations). Sirve para subir imágenes, que humanos dibujen las cajas (Labeling), entrenar modelos en la nube y hostear APIs de inferencia.
- **Por qué nos gustó:** Facilitó la creación del "Workflow", permitiendo probar el envío de eventos estructurados rápidamente (probamos el SDK de Roboflow en Python). Es vital para la etapa donde MEPER tenga que juntar miles de imágenes propias para "enseñarle" al modelo.
- **Por qué descartamos usar su API Cloud en producción:** Mandar cuadros de video (imágenes) constantemente a la nube pública de Roboflow arrojó una latencia de ~6.5 segundos por frame (0.15 FPS). Es inviable para alertas en tiempo real y consumiría todo el ancho de banda de la fábrica del cliente.
- **Precios y Licencia:**
  - **Public (Gratis):** Todo lo que subas es público (No apto para datos de fábricas privadas).
  - **Starter:** ~$249/mes. (Recomendado para la fase de etiquetado privado).
  - **Enterprise:** Miles de dólares al mes.

---

## 3. La Arquitectura Ganadora: Edge Computing vs Cloud Computing

El debate más importante del proyecto fue dónde correr la Inteligencia Artificial.

### ¿Por qué elegimos Edge Computing (Procesamiento Local)?
Edge significa poner una "mini-computadora" con tarjeta gráfica al lado de las cámaras (dentro de la fábrica).
1. **Velocidad:** El video no viaja por internet. Se analiza localmente. La IA corre a +30 FPS.
2. **Ancho de banda:** Si tenemos 10 cámaras Full HD, enviar todo ese video a la nube colapsaría el internet de la planta. Con Edge, **solo viajan kilobytes** a Neops (el mensaje de texto JSON cuando hay una alerta).
3. **Privacidad:** Los videos de los empleados nunca salen de la red local del cliente, aliviando problemas legales/sindicales.

### El Hardware Elegido para el Futuro: NVIDIA Jetson
Para Edge, las computadoras normales no sirven bien. Se usan placas diseñadas para IA:
- **NVIDIA Jetson Orin Nano / NX:** Cuestan entre $500 y $900 USD por nodo. Un nodo puede procesar entre 4 y 8 cámaras simultáneas dependiendo de la resolución. Este será el costo principal de hardware (CapEx) a trasladarle al cliente por sucursal.

---

## 4. Guía para volverte Experto (Diccionario para el Cliente)

Cuando hables con el cliente, domina estos conceptos:

- **Fine-Tuning (Re-entrenamiento):** Los modelos genéricos saben detectar "personas", pero no el casco o arnés específico de esta fábrica. Fine-Tuning es agarrar YOLOv8 y entrenarlo con 2.000 imágenes reales de los obreros del cliente. **Este es el próximo paso del proyecto.**
- **Bounding Boxes (Cajas delimitadoras):** Es el recuadro que la IA dibuja sobre el objeto detectado. Las coordenadas de esa caja (x, y, ancho, alto) son lo que valida si el casco está "sobre" la cabeza de la persona (reglas geométricas).
- **mAP (Mean Average Precision):** Es la nota del examen de la IA (de 0 a 100). En la industria de EPP, buscamos un mAP mayor a 75% o 80%. No existe el 100%, la IA fallará a veces (Falsos Positivos o Falsos Negativos).
- **Inferencia:** Es el acto de "predecir". Cuando el modelo entrenado mira una foto y dice "Ahí hay un casco", está haciendo inferencia.
- **RTSP:** Es el protocolo de las cámaras de seguridad IP. El hardware Edge se conecta a este stream localmente para "robar" los frames y pasárselos a YOLO.

---

## 5. Próximos Pasos (Roadmap de Desarrollo)

Para que MEPER sea un éxito rotundo:

1. **Recolección de Datos Reales:** Instalar cámaras en el cliente y grabar 1-2 semanas de operaciones normales.
2. **Labeling Manual:** Usar Roboflow (plan Starter) o CVAT (gratuito) para que un humano etiquete a mano los EPP en miles de fotos extraídas de esos videos.
3. **Entrenamiento del Modelo (Fine-Tuning):** Entrenar nuestro propio peso (`.pt`) de YOLOv8.
4. **Despliegue en NVIDIA Jetson:** Comprar una unidad Edge, cargarle el modelo, conectarla al RTSP de las cámaras.
5. **Integración Final:** El Jetson dispara los JSON exactos al Webhook de Neops.

---

> [!IMPORTANT]
> **El Secreto del Éxito Comercial:**
> El valor de MEPER no está en inventar una IA desde cero (YOLO ya lo hizo), sino en **la calidad del dataset (fotos reales de la fábrica)** y en la **orquestación (Edge Computing + Neops)**. Quien domina los datos reales, tiene el mejor producto.
