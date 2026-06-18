from ultralytics import YOLO

def main():
    print("Carregando o progresso salvo...")
    model = YOLO("runs/segment/api_empilhadeira_seg/weights/last.pt")
    model.train(resume=True)
    
    print("Treinamento concluído! Exportando modelo otimizado para a câmera...")
    modelo_treinado = YOLO("runs/segment/api_empilhadeira_seg/weights/best.pt")
    modelo_treinado.export(format="onnx", imgsz=640, half=True)
    print("Exportação concluída! O arquivo best.onnx está pronto para uso.")

if __name__ == "__main__":
    main()