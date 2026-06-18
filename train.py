from ultralytics import YOLO
import torch

def main():
    dispositivo = 0 if torch.cuda.is_available() else "cpu"
    
    model = YOLO("yolo11n-seg.pt")
    
    model.train(
        data="dataset.yaml",
        epochs=100,
        patience=15,
        imgsz=640,
        batch=8,
        device=dispositivo,
        workers=2,
        cache=False,
        name="api_empilhadeira_seg",
        exist_ok=True,
        plots=True
    )
    
    print("Treinamento concluído. Exportando modelo otimizado para câmeras...")
    modelo_treinado = YOLO("runs/segment/api_empilhadeira_seg/weights/best.pt")
    modelo_treinado.export(format="onnx", imgsz=640, half=True)

if __name__ == "__main__":
    main()