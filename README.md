# Bayerl Vision - Sistema de Segurança e Monitoramento Ativo (YOLO11)

Este projeto consiste em um sistema de visão computacional especializado na detecção de empilhadeiras e pedestres para prevenção de colisões em ambientes industriais. Utilizando a arquitetura YOLO11 para segmentação de instâncias, o sistema é capaz de identificar objetos, calcular distâncias em tempo real e disparar alertas visuais de segurança.

## 🚀 Estrutura do Projeto

O desenvolvimento foi dividido em quatro etapas principais:

### 1. Preparação de Dados (Data Prep)
Scripts responsáveis pela estruturação e padronização do dataset:

*   **`rename.py` / `rename_sequential.py`**: Padronização da nomenclatura das imagens para evitar conflitos e facilitar o carregamento pelo DataLoader.
*   **`shuffle_images.py`**: Embaralhamento do banco de imagens para garantir uma divisão aleatória e estatisticamente rica entre os conjuntos de treino e validação.
*   **`createImage.py`**: Extração de frames de vídeos de base para geração de novas amostras do dataset.
*   **`createBox.py`**: Ferramenta auxiliar para manipulação de imagens, formatação de bounding boxes e polígonos de segmentação.

### 2. Treinamento da Inteligência Artificial (Core)
Etapa de treinamento do modelo utilizando a biblioteca Ultralytics:

*   **`train.py`**: Script principal de treinamento. Carrega as configurações do `dataset.yaml`, define a arquitetura YOLO e inicia o processo com limite de 100 épocas e *Early Stopping* (paciência de 15 épocas).
*   **`resume.py`**: Script de resgate, utilizado para retomar treinamentos interrompidos a partir do arquivo `last.pt`, preservando o progresso alcançado.

### 3. Otimização para Hardware (Deploy Prep)
Conversão do modelo para execução em dispositivos de borda (Edge AI):

*   **`gerar_onnx.py`**: Converte o melhor modelo gerado (`best.pt`) para o formato **ONNX**. Aplica compressão matemática de 32-bits para 16-bits (`half=True`), tornando a IA leve e otimizada para NPUs e minicomputadores (como Raspberry Pi ou Jetson Nano).

### 4. Simulação e Sistema de Segurança (Visão Computacional)
Scripts de validação e aplicação prática do modelo:

*   **`testModel.py`**: Script base de validação. Carrega o modelo ONNX, processa vídeos de forma segura (read-only) e gera resultados com máscaras de segmentação.
*   **`testCameraAlerta.py`**: O produto final do sistema. 
    *   **Lógica de Relógio (Frame Skipping)**: Mede o tempo de processamento e sincroniza o vídeo original com a capacidade do computador, simulando o comportamento de uma câmera em tempo real.
    *   **Motor Matemático**: Extrai os centros geométricos das empilhadeiras e pedestres, calculando a distância em pixels via Teorema de Pitágoras (`math.hypot`).
    *   **Sistema de Alerta**: Se a distância for menor que o limite configurado (`DISTANCIA_PERIGO`), o sistema desenha marcações vermelhas e exibe a tag **"ALERTA DE COLISAO!"** na tela e no vídeo de saída.

## 🛠️ Tecnologias Utilizadas

*   **Python 3.12+**
*   **Ultralytics YOLO11** (Segmentação)
*   **OpenCV** (Processamento de vídeo e UI)
*   **ONNX Runtime** (Inferência otimizada)
*   **NumPy** (Cálculos matemáticos)

## 📁 Organização de Pastas

*   `src/images`: Imagens separadas por `train`, `val` e `test`.
*   `src/labels`: Anotações das classes (0: empilhadeira, 1: pessoa).
*   `src/videos`: Vídeos originais e resultados processados.
*   `runs/segment/api_empilhadeira_seg/weights`: Modelos treinados (`best.pt`, `best.onnx`).

---
*Desenvolvido como parte do projeto Bayerl Vision para segurança operacional.*
