import cv2
import os

def processar_lote_videos_rotacionado(video_dir, output_dir, interval_seconds=2):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    videos = [f for f in os.listdir(video_dir) if f.endswith(".mp4")]
    videos.sort()
    
    global_saved_count = 0
    prefix = "empilhadeira"

    for video_name in videos:
        video_path = os.path.join(video_dir, video_name)
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Pulo: {video_name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        hop_frames = int(fps * interval_seconds)
        frame_count = 0

        print(f"--- Processando e Rotacionando: {video_name} ---")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % hop_frames == 0:
                
                frame_rotacionado =  frame  #cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

                file_name = f"{prefix}_{global_saved_count:04d}.jpg"
                save_path = os.path.join(output_dir, file_name)
                
                cv2.imwrite(save_path, frame_rotacionado)
                global_saved_count += 1

            frame_count += 1

        cap.release()

    print(f"\n✅ Concluído! Imagens corrigidas em: {output_dir}")

# --- EXECUÇÃO ---
PASTA_VIDEOS = os.path.join("src", "videos")
PASTA_DESTINO = os.path.join("src", "images", "test")

processar_lote_videos_rotacionado(PASTA_VIDEOS, PASTA_DESTINO, interval_seconds=3)