"""
Paso 2 del PoC MEPER: Inferencia sobre EPP con modelo preentrenado en dataset público.
Usa YOLOv8 + el modelo ppe-hardhat-vest-detection de Roboflow Universe (si está disponible)
o fallback a un modelo custom descargado manualmente.

Salida: JSON de evento estructurado por frame, listo para enviar a Neops.
"""
import json
import time
import cv2
import datetime
from pathlib import Path
from ultralytics import YOLO

# --- Configuración ---
MODEL_PATH = "models/ppe_model.pt"   # se llena en Paso 3 (fine-tuning)
FALLBACK_MODEL = "yolov8n.pt"        # COCO genérico como fallback
VIDEO_PATH = "videos/test_video.mp4"  # reemplazar con video real
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Clases de EPP que nos interesan (depende del modelo usado)
EPP_CLASSES = {
    "hardhat": "casco",
    "safety vest": "chaleco",
    "gloves": "guantes",
    "safety boots": "botas",
    "goggles": "lentes",
    "no hardhat": "SIN_CASCO",
    "no safety vest": "SIN_CHALECO",
}

def build_event(frame_idx: int, detections: list, camera_id: str = "cam_01") -> dict:
    """Construye el evento JSON estructurado para Neops."""
    ppe_present = [d for d in detections if not d["class"].startswith("SIN_")]
    ppe_missing = [d for d in detections if d["class"].startswith("SIN_")]
    persons = [d for d in detections if d["class"] == "person"]

    return {
        "event_type": "ppe_inspection",
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "source": {
            "camera_id": camera_id,
            "frame_index": frame_idx,
        },
        "detections": detections,
        "summary": {
            "persons_detected": len(persons),
            "ppe_compliant": len(ppe_missing) == 0,
            "ppe_present": [d["class"] for d in ppe_present],
            "ppe_missing": [d["class"] for d in ppe_missing],
        },
        "alert": len(ppe_missing) > 0,
    }


def run_inference_on_image(image_path: str, model: YOLO, camera_id: str = "cam_01"):
    """Corre inferencia sobre una imagen y emite el evento JSON."""
    results = model(image_path, verbose=False)
    detections = []
    for r in results:
        for box in r.boxes:
            cls_name = model.names[int(box.cls)]
            # Mapear nombre del modelo al nombre EPP si existe
            display_name = EPP_CLASSES.get(cls_name.lower(), cls_name)
            detections.append({
                "class": display_name,
                "raw_class": cls_name,
                "confidence": round(float(box.conf), 3),
                "bbox": [round(float(x), 1) for x in box.xyxy[0].tolist()],
            })
        # Guardar imagen anotada
        out_img = r.plot()
        out_path = str(OUTPUT_DIR / "ppe_result.jpg")
        cv2.imwrite(out_path, out_img)

    event = build_event(frame_idx=0, detections=detections, camera_id=camera_id)
    return event


if __name__ == "__main__":
    model_path = MODEL_PATH if Path(MODEL_PATH).exists() else FALLBACK_MODEL
    print(f"Cargando modelo: {model_path}")
    model = YOLO(model_path)

    # Test sobre imagen estática
    test_img = "videos/test_image.jpg"
    if Path(test_img).exists():
        print(f"Corriendo inferencia sobre: {test_img}")
        event = run_inference_on_image(test_img, model)
        print("\n📦 Evento JSON generado:")
        print(json.dumps(event, indent=2, ensure_ascii=False))

        # Guardar evento
        event_path = OUTPUT_DIR / "event_sample.json"
        with open(event_path, "w") as f:
            json.dump(event, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Evento guardado en: {event_path}")
    else:
        print(f"⚠️  No se encontró {test_img}. Corré primero 01_quick_test.py")
