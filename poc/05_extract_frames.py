"""
Paso 5 del PoC MEPER: Extracción de frames
Este script toma todos los videos en la carpeta 'videos/' y extrae frames 
(ej. 1 frame por segundo) para armar el dataset propio de MEPER.
"""
import cv2
import os
import glob
from pathlib import Path

def extract_frames(video_dir="videos", output_dir="datasets/raw_frames", frames_per_second_to_extract=1):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    video_files = glob.glob(f"{video_dir}/*.mp4")
    
    if not video_files:
        print(f"No se encontraron videos en {video_dir}")
        return

    total_extracted = 0
    
    for video_path in video_files:
        video_name = Path(video_path).stem
        print(f"Procesando: {video_name}.mp4")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Error abriendo el video {video_path}")
            continue
            
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Calcular cada cuántos frames extraer (para sacar X frames por segundo)
        frame_interval = int(fps / frames_per_second_to_extract) if fps > 0 else 30
        
        frame_count = 0
        extracted_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_count % frame_interval == 0:
                out_path = os.path.join(output_dir, f"{video_name}_frame_{frame_count}.jpg")
                cv2.imwrite(out_path, frame)
                extracted_count += 1
                total_extracted += 1
                
            frame_count += 1
            
        cap.release()
        print(f"  -> Extraídos {extracted_count} frames de {video_name}")

    print(f"\nExtracción finalizada. {total_extracted} frames guardados en '{output_dir}'.")
    print("Listos para ser etiquetados en Roboflow o CVAT.")

if __name__ == "__main__":
    extract_frames()
