"""
Paso 1 del PoC MEPER: Verificar que el toolchain funciona.
Descarga YOLOv8n (nano) preentrenado y corre inferencia sobre una imagen de prueba.
No requiere dataset propio ni entrenamiento.
"""
from ultralytics import YOLO
from pathlib import Path
import urllib.request
import cv2

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Descarga imagen de prueba (CCTV industrial pública)
TEST_IMG_URL = "https://ultralytics.com/images/bus.jpg"
TEST_IMG_PATH = Path("videos/test_image.jpg")

if not TEST_IMG_PATH.exists():
    print("Descargando imagen de prueba...")
    urllib.request.urlretrieve(TEST_IMG_URL, TEST_IMG_PATH)

# Modelo preentrenado COCO (80 clases, incluye 'person')
print("Cargando YOLOv8n...")
model = YOLO("yolov8n.pt")

# Inferencia
print("Corriendo inferencia...")
results = model(str(TEST_IMG_PATH))

# Guardar resultado con bounding boxes
for r in results:
    annotated = r.plot()
    out_path = str(OUTPUT_DIR / "quicktest_result.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"\n✅ Resultado guardado en: {out_path}")
    print(f"   Objetos detectados: {len(r.boxes)}")
    for box in r.boxes:
        cls_name = model.names[int(box.cls)]
        conf = float(box.conf)
        print(f"   - {cls_name}: {conf:.1%}")

print("\n✅ Toolchain funcionando correctamente.")
