"""
Paso 3 del PoC MEPER: Integración con Roboflow Workflows.
Usa el SDK oficial para enviar imágenes al workflow 'Industrial PPE Safety Alerts'.
"""
import os
import json
import logging
from typing import List, Dict, Any
from pathlib import Path
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# --- Configuración Base ---
load_dotenv()
API_KEY = os.getenv("ROBOFLOW_API_KEY")

if not API_KEY:
    raise ValueError("⚠️ Faltan credenciales. Asegúrate de configurar ROBOFLOW_API_KEY en poc/.env")

WORKSPACE = "fernando-hirschfeld"
WORKFLOW_ID = "industrial-ppe-safety-alerts-1785950882705"
API_URL = "https://serverless.roboflow.com"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Configurar logs
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Configuración por defecto
client = InferenceHTTPClient(
    api_url=API_URL,
    api_key=API_KEY
)


def process_image(image_path: str, camera_id: str = "test_cam_01", site_id: str = "site_alpha") -> Dict[str, Any]:
    """
    Envía una imagen al workflow de Roboflow y devuelve la respuesta.
    """
    if not Path(image_path).exists():
        raise FileNotFoundError(f"No se encontró la imagen: {image_path}")

    logger.info(f"Enviando {image_path} al workflow {WORKFLOW_ID}...")
    
    # Parámetros declarados por el workflow
    parameters = {
        "camera_id": camera_id,
        "site_id": site_id,
        "disable_neops_webhook": True, # Lo apagamos para el test local
        "neops_webhook_url": "https://api.example.com/neops/events"
    }

    try:
        response = client.run_workflow(
            workspace_name=WORKSPACE,
            workflow_id=WORKFLOW_ID,
            images={
                "image": image_path
            },
            parameters=parameters
        )
        return response
    except Exception as e:
        logger.error(f"Error procesando la imagen {image_path}: {e}")
        raise


def run_smoke_test():
    """Prueba el workflow con las imágenes descargadas."""
    test_images = ["videos/workers_0.jpg", "videos/workers_1.jpg"]
    
    for img_path in test_images:
        if not Path(img_path).exists():
            logger.warning(f"Omitiendo {img_path} (no existe).")
            continue
            
        try:
            result = process_image(img_path)
            
            # El resultado suele ser una lista con la salida de cada imagen enviada
            if isinstance(result, list) and len(result) > 0:
                output_data = result[0]
            else:
                output_data = result
                
            out_json = OUTPUT_DIR / f"{Path(img_path).stem}_workflow_result.json"
            
            # Decodificar imágenes base64 si existen y guardar en disco
            import base64
            cleaned_data = {}
            for key, value in output_data.items():
                if isinstance(value, str) and value.startswith("/9j/"):
                    # Parece ser una imagen en base64
                    img_out_path = OUTPUT_DIR / f"{Path(img_path).stem}_{key}.jpg"
                    try:
                        with open(img_out_path, "wb") as f_img:
                            f_img.write(base64.b64decode(value))
                        logger.info(f"📸 Imagen base64 decodificada y guardada en {img_out_path}")
                    except Exception as e:
                        logger.error(f"Error decodificando imagen base64 para {key}: {e}")
                    cleaned_data[key] = f"Imagen guardada en {img_out_path}"
                else:
                    cleaned_data[key] = value

            # Guardamos la respuesta sin los blobs gigantes en memoria
            with open(out_json, "w") as f:
                json.dump(cleaned_data, f, indent=2, ensure_ascii=False)
                
            logger.info(f"✅ Respuesta guardada en {out_json}")
            
            # Validar estructura y claves esperadas
            expected_keys = ["neops_event", "vision_events_event_id"]
            for expected_key in expected_keys:
                assert expected_key in output_data, f"Falta clave esperada en la respuesta: {expected_key}"

            print(f"\n--- Resumen para {img_path} ---")
            neops_event = cleaned_data.get("neops_event", {})
            print(f"Status neops_event: {neops_event.get('violation_summary', 'N/A')} (has_violation: {neops_event.get('has_violation')})")
            print("-" * 30 + "\n")
            
        except AssertionError as e:
            logger.error(f"Test de integración falló: {e}")
            raise
        except Exception as e:
            logger.error(f"Falló el test para {img_path}: {e}")
            raise


if __name__ == "__main__":
    run_smoke_test()
