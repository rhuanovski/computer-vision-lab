import cv2
import urllib.request
import os
import mediapipe as mp
import math

# Download do modelo (passa reto se já existir)
model_path = 'hand_landmarker.task'
if not os.path.exists(model_path):
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

# Configuração do MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1 # Reduzi para 1 mão para focar no desenho
)

# --- VARIÁVEIS DE MEMÓRIA DO DESENHO ---
lista_desenho = [] # Lista principal que guarda todos os traços
traco_atual = []   # Lista temporária para o traço que está sendo feito no momento

cap = cv2.VideoCapture(0)
print("Câmera Iniciada!")
print("-> Junte o polegar e indicador para desenhar no ar.")
print("-> Pressione 'c' na janela para limpar a tela.")
print("-> Pressione 'q' para sair.")

with HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        resultado = landmarker.detect(mp_image)
        altura, largura, _ = frame.shape

        if resultado.hand_landmarks:
            mao = resultado.hand_landmarks[0] # Pegando a primeira mão detectada

            x_polegar = int(mao[4].x * largura)
            y_polegar = int(mao[4].y * altura)
            x_indicador = int(mao[8].x * largura)
            y_indicador = int(mao[8].y * altura)

            distancia = math.hypot(x_indicador - x_polegar, y_indicador - y_polegar)
            centro_x = (x_polegar + x_indicador) // 2
            centro_y = (y_polegar + y_indicador) // 2

            # LÓGICA DE ESTADO DO PINCEL
            if distancia < 70:
                # MODO DESENHANDO: Pincel encostado na tela
                cv2.circle(frame, (centro_x, centro_y), 10, (0, 255, 0), cv2.FILLED)
                traco_atual.append((centro_x, centro_y))
            else:
                # MODO MOVIMENTO: Pincel levantado
                cv2.circle(frame, (centro_x, centro_y), 10, (255, 0, 255), 2) # Apenas a borda
                if len(traco_atual) > 0:
                    lista_desenho.append(traco_atual) # Salva o traço finalizado
                    traco_atual = [] # Zera a variável para o próximo traço

        # RENDERIZAÇÃO DO DESENHO
        # 1. Desenha os traços antigos
        for traco in lista_desenho:
            for i in range(1, len(traco)):
                cv2.line(frame, traco[i-1], traco[i], (0, 200, 255), 8) # Linha amarela

        # 2. Desenha o traço atual (em tempo real)
        for i in range(1, len(traco_atual)):
            cv2.line(frame, traco_atual[i-1], traco_atual[i], (0, 200, 255), 8)

        cv2.imshow('Laboratorio Mac - Quadro Branco', frame)

        # Captura de teclado
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif tecla == ord('c'):
            # Limpa as listas de memória se apertar a tecla 'C'
            lista_desenho = []
            traco_atual = []

cap.release()
cv2.destroyAllWindows()
