import cv2
import os
import time
import math
from ultralytics import YOLO

def main():
    print("Iniciando Bayerl Vision - Sistema Anti-Colisão...")

    # ==========================================
    # 1. CARREGAMENTO DO MODELO ONNX
    # ==========================================
    caminho_modelo = os.path.join("runs", "segment", "api_empilhadeira_seg", "weights", "best.onnx")
    model = YOLO(caminho_modelo, task="segment")

    # ==========================================
    # 2. CONFIGURAÇÃO DE VÍDEO
    # ==========================================
    pasta_videos = os.path.join("src", "videos")
    nome_do_arquivo = "video14.mp4" 
    caminho_video = os.path.join(pasta_videos, nome_do_arquivo)
    
    nome_arquivo_saida = f"alerta_realtime_{nome_do_arquivo}"
    caminho_saida = os.path.join(pasta_videos, nome_arquivo_saida)

    cap = cv2.VideoCapture(caminho_video)

    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_original = cap.get(cv2.CAP_PROP_FPS)
    tempo_ideal_por_frame = 1.0 / fps_original

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    gravador = cv2.VideoWriter(caminho_saida, fourcc, int(fps_original), (largura, altura))

    # ==========================================
    # PARÂMETRO DE SEGURANÇA (AJUSTE AQUI)
    # ==========================================
    # Distância em pixels que define a "Zona de Perigo"
    # Aumente esse valor se quiser que o alerta dispare mais de longe
    DISTANCIA_PERIGO = 250 

    print(f"Reproduzindo... O resultado irá para: {caminho_saida}")
    print("Pressione 'Q' para sair.")

    # ==========================================
    # 3. LOOP DE PROCESSAMENTO E ALERTA
    # ==========================================
    while True:
        inicio_processamento = time.time()

        sucesso, frame = cap.read()
        if not sucesso:
            break

        # A IA processa a imagem (desenha as máscaras normais do YOLO)
        resultados = model(frame, conf=0.5, verbose=False)
        frame_processado = resultados[0].plot()

        # --- NOVA LÓGICA DE PROXIMIDADE ---
        caixas = resultados[0].boxes
        if caixas is not None:
            pessoas = []
            empilhadeiras = []

            # 1. Mapeia quem é quem no vídeo atual
            for caixa in caixas:
                classe_id = int(caixa.cls[0])
                nome_classe = model.names[classe_id].lower()

                # Pega as coordenadas matemáticas da caixa: (x_inicial, y_inicial, x_final, y_final)
                x1, y1, x2, y2 = caixa.xyxy[0].cpu().numpy()
                
                # Calcula o centro geométrico do objeto
                centro_x = (x1 + x2) / 2
                centro_y = (y1 + y2) / 2

                if "pessoa" in nome_classe:
                    pessoas.append({'centro': (centro_x, centro_y), 'box': (int(x1), int(y1), int(x2), int(y2))})
                elif "empilhadeira" in nome_classe:
                    empilhadeiras.append({'centro': (centro_x, centro_y)})

            # 2. Verifica a distância de cada pessoa para as empilhadeiras
            for pessoa in pessoas:
                px, py = pessoa['centro']
                x1, y1, x2, y2 = pessoa['box']
                
                for emp in empilhadeiras:
                    ex, ey = emp['centro']
                    
                    # Teorema de Pitágoras para calcular a distância entre os dois centros
                    distancia = math.hypot(px - ex, py - ey)
                    
                    if distancia < DISTANCIA_PERIGO:
                        # Se estiver na zona de perigo, desenha um alerta vermelho "Clean" e direto na tela
                        cv2.rectangle(frame_processado, (x1, y1), (x2, y2), (0, 0, 255), 4)
                        
                        # Fundo preto para o texto ficar bem visível no estilo de interface industrial
                        cv2.rectangle(frame_processado, (x1, y1 - 35), (x1 + 320, y1), (0, 0, 0), -1)
                        cv2.putText(frame_processado, "ALERTA DE COLISAO!", (x1 + 5, y1 - 10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                        
                        # Se já disparou o alarme para essa pessoa, não precisa checar as outras empilhadeiras
                        break 
        # ----------------------------------

        # Mostra na tela
        cv2.imshow("Bayerl Vision - Seguranca Ativa", frame_processado)

        # Controle de tempo real
        tempo_gasto = time.time() - inicio_processamento
        frames_gastos = max(1, int(tempo_gasto / tempo_ideal_por_frame))

        for _ in range(frames_gastos):
            gravador.write(frame_processado)

        for _ in range(frames_gastos - 1):
            cap.read() 

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    gravador.release()
    cv2.destroyAllWindows()
    print("Gravação finalizada e salva!")

if __name__ == "__main__":
    main()