import os
from ultralytics import YOLO

def main():
    # 1. Caminho para o melhor modelo salvo pelo treinamento
    caminho_modelo_pt = os.path.join("runs", "segment", "api_empilhadeira_seg", "weights", "best.pt")
    
    if not os.path.exists(caminho_modelo_pt):
        print(f"Erro: O arquivo {caminho_modelo_pt} não foi encontrado.")
        print("Verifique se o caminho da pasta do seu projeto está correto.")
        return

    print(f"Carregando o modelo especialista: {caminho_modelo_pt}")
    model = YOLO(caminho_modelo_pt)

    print("\nIniciando a exportação para o formato ONNX...")
    print("Aplicando otimizações matematicas (FP16)...")
    
    # 2. Executa a exportação com parâmetros de otimização
    # format="onnx": Define o formato de saída
    # imgsz=640: Garante o tamanho de entrada fixo para a arquitetura do Raspberry/Jetson
    # half=True: Ativa a precisão de ponto flutuante de 16 bits (FP16), reduzindo o tamanho do arquivo pela metade e acelerando a inferência na NPU/GPU
    caminho_exportado = model.export(
        format="onnx", 
        imgsz=640, 
        half=True
    )
    
    print("\n--- PROCESSO CONCLUÍDO COM SUCESSO ---")
    print(f"Modelo ONNX gerado em: {caminho_exportado}")
    print("Agora o seu modelo de produção está pronto para ser embarcado ou testado no 'test_camera.py'.")

if __name__ == "__main__":
    main()