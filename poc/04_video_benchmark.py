"""
Paso 4 del PoC MEPER: Benchmark de video
Compara la latencia/FPS de procesar un video con:
1. YOLOv8 local (simulando Edge)
2. YOLO-World local (Zero-shot Edge)
3. Roboflow Workflow (Cloud API)
"""
import time
import cv2
from pathlib import Path
from ultralytics import YOLO
import os
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient

load_dotenv()
API_KEY = os.getenv("ROBOFLOW_API_KEY")

WORKSPACE = "fernando-hirschfeld"
WORKFLOW_ID = "industrial-ppe-safety-alerts-1785950882705"
API_URL = "https://serverless.roboflow.com"

def benchmark_local_model(model_path, video_path, num_frames=50):
    print(f"\n--- Benchmarking Local Model: {model_path} ---")
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    start_time = time.time()
    frames_processed = 0
    
    while cap.isOpened() and frames_processed < num_frames:
        success, frame = cap.read()
        if not success:
            break
            
        # Correr inferencia
        results = model(frame, verbose=False)
        frames_processed += 1
        
    end_time = time.time()
    cap.release()
    
    elapsed = end_time - start_time
    fps = frames_processed / elapsed if elapsed > 0 else 0
    print(f"Processed {frames_processed} frames in {elapsed:.2f} seconds.")
    print(f"FPS (Local Edge CPU): {fps:.2f}")
    return fps

def benchmark_cloud_workflow(video_path, num_frames=10):
    print(f"\n--- Benchmarking Cloud Workflow: {WORKFLOW_ID} ---")
    if not API_KEY:
        print("API_KEY no encontrada. Omitiendo prueba Cloud.")
        return 0
        
    client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)
    cap = cv2.VideoCapture(video_path)
    
    start_time = time.time()
    frames_processed = 0
    
    while cap.isOpened() and frames_processed < num_frames:
        success, frame = cap.read()
        if not success:
            break
            
        # Guardar frame temporal para enviar
        temp_path = f"temp_frame_{frames_processed}.jpg"
        cv2.imwrite(temp_path, frame)
        
        try:
            client.run_workflow(
                workspace_name=WORKSPACE,
                workflow_id=WORKFLOW_ID,
                images={"image": temp_path},
                parameters={"disable_neops_webhook": True, "neops_webhook_url": "dummy", "camera_id": "bench", "site_id": "bench"}
            )
            frames_processed += 1
        except Exception as e:
            print(f"Error en frame {frames_processed}: {e}")
            
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    end_time = time.time()
    cap.release()
    
    elapsed = end_time - start_time
    fps = frames_processed / elapsed if elapsed > 0 else 0
    print(f"Processed {frames_processed} frames in {elapsed:.2f} seconds.")
    print(f"FPS (Cloud + Red): {fps:.2f}")
    return fps

if __name__ == "__main__":
    import glob
    videos = glob.glob("videos/*.mp4")
    if not videos:
        print("No se encontraron videos en la carpeta 'videos'.")
    else:
        # Usamos el primer video de la carpeta para el benchmark
        video_file = videos[0]
        print(f"Usando video de prueba: {video_file}")
        
        benchmark_local_model("yolov8n.pt", video_file, num_frames=50)
        
        if Path("yolov8s-world.pt").exists():
            benchmark_local_model("yolov8s-world.pt", video_file, num_frames=50)
            
        benchmark_cloud_workflow(video_file, num_frames=10)
