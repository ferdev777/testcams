"""
Paso 2 del PoC MEPER: YOLO-World zero-shot para EPP.
Sin entrenamiento, sin dataset. Solo texto + imagen.
Esto demuestra la capacidad del enfoque open-vocabulary.
"""
import json
import cv2
import datetime
from pathlib import Path
from ultralytics import YOLOWorld

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Clases EPP que queremos detectar (en inglés para el modelo)
EPP_CLASSES = [
    "person",
    "hard hat",
    "safety helmet",
    "safety vest",
    "reflective vest",
    "gloves",
    "safety boots",
    "safety goggles",
]

def build_event(detections: list, camera_id: str = "cam_01") -> dict:
    missing = [d for d in detections if d["class"] in ("person",)]
    ppe_found = [d for d in detections if d["class"] != "person"]
    persons = [d for d in detections if d["class"] == "person"]
    return {
        "event_type": "ppe_inspection",
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "source": {"camera_id": camera_id, "model": "yolo-world-zero-shot"},
        "detections": detections,
        "summary": {
            "persons_detected": len(persons),
            "ppe_items_detected": ppe_found,
            "alert": len(persons) > 0 and len(ppe_found) == 0,
        },
    }

# Cargar modelo YOLO-World (s = small, más rápido para CPU)
print("Cargando YOLO-World-S (zero-shot)...")
model = YOLOWorld("yolov8s-world.pt")

# Setear clases de EPP por texto
model.set_classes(EPP_CLASSES)
print(f"Clases configuradas: {EPP_CLASSES}")

# Inferencia sobre imagen de prueba
test_img = "videos/test_image.jpg"
print(f"\nCorriendo inferencia sobre: {test_img}")
results = model(test_img, conf=0.2, verbose=False)  # conf bajo para zero-shot

detections = []
for r in results:
    for box in r.boxes:
        cls_name = model.names[int(box.cls)]
        detections.append({
            "class": cls_name,
            "confidence": round(float(box.conf), 3),
            "bbox": [round(float(x), 1) for x in box.xyxy[0].tolist()],
        })
    # Guardar imagen anotada
    out_img = r.plot()
    cv2.imwrite("outputs/zeroshot_result.jpg", out_img)

event = build_event(detections)
print("\n📦 Evento JSON generado:")
print(json.dumps(event, indent=2, ensure_ascii=False))

with open("outputs/event_zeroshot.json", "w") as f:
    json.dump(event, f, indent=2, ensure_ascii=False)

print(f"\n✅ Imagen anotada guardada en: outputs/zeroshot_result.jpg")
print(f"✅ Evento JSON guardado en: outputs/event_zeroshot.json")
