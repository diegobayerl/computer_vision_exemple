import cv2
import os
import time
from ultralytics import YOLO

def main():
    print("Iniciando Bayerl Vision - Tempo Real + Gravação...")

    # ==========================================
    # 1. CARREGAMENTO DO MODELO ONNX
    # ==========================================
    caminho_modelo = os.path.join("runs", "segment", "api_empilhadeira_seg", "weights", "best.onnx")
    model = YOLO(caminho_modelo, task="segment")

    # ==========================================
    # 2. CONFIGURAÇÃO DE VÍDEO (ENTRADA E SAÍDA)
    # ==========================================
    pasta_videos = os.path.join("src", "videos")
    nome_do_arquivo = "video14.mp4" 
    caminho_video = os.path.join(pasta_videos, nome_do_arquivo)
    
    # Define o nome do arquivo que será salvo
    nome_arquivo_saida = f"resultado_realtime_{nome_do_arquivo}"
    caminho_saida = os.path.join(pasta_videos, nome_arquivo_saida)

    cap = cv2.VideoCapture(caminho_video)

    # Coleta os dados para criar o gravador
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    tempo_ideal_por_frame = 1.0 / fps_original

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    gravador = cv2.VideoWriter(caminho_saida, fourcc, int(fps_original), (largura, altura))

    print(f"Reproduzindo e Gravando... O resultado irá para: {caminho_saida}")
    print("Pressione 'Q' para sair e salvar.")

    # ==========================================
    # 3. LOOP DE PROCESSAMENTO SINCRONIZADO
    # ==========================================
    while True:
        # Marca o relógio ANTES de começar a ler e processar
        inicio_processamento = time.time()

        sucesso, frame = cap.read()
        if not sucesso:
            print("Fim do vídeo alcançado.")
            break

        # A IA processa a imagem
        resultados = model(frame, conf=0.5, verbose=False)
        frame_processado = resultados[0].plot()

        # Mostra na tela
        cv2.imshow("Bayerl Vision - Simulação Real", frame_processado)

        # =========================================================
        # A MÁGICA DA SINCRONIZAÇÃO (PULO E CLONAGEM DE FRAMES)
        # =========================================================
        # Descobre quanto tempo o seu PC demorou nesta exata imagem
        tempo_gasto = time.time() - inicio_processamento
        
        # Calcula a quantos frames originais esse tempo equivale (no mínimo 1)
        frames_gastos = max(1, int(tempo_gasto / tempo_ideal_por_frame))

        # 1. Salva no gravador:
        # Para o vídeo salvo não ficar acelerado, repetimos a mesma imagem processada
        # na linha do tempo do vídeo final para cobrir o tempo que a IA ficou pensando.
        for _ in range(frames_gastos):
            gravador.write(frame_processado)

        # 2. Pula na câmera original:
        # Descarta os frames do vídeo original que passaram enquanto a IA pensava
        for _ in range(frames_gastos - 1):
            cap.read() 

        # Encerramento manual
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Limpeza e finalização
    cap.release()
    gravador.release()
    cv2.destroyAllWindows()
    print("Gravação finalizada e salva com sucesso!")

if __name__ == "__main__":
    main()