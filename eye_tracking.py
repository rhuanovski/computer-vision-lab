import cv2
import urllib.request
import os
import mediapipe as mp
import time
import numpy as np
import math

print("Iniciando HUD de Eye Tracking Profissional...")
print("Pressione 'C' para iniciar a Auto-Calibração de 4 Pontos.")

model_path = 'face_landmarker.task'
if not os.path.exists(model_path):
    print("Baixando o modelo neural de Face Tracking (~3MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download concluído!")

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)

nome_janela = 'Laboratorio Mac - Eye Tracking'
cv2.namedWindow(nome_janela, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(nome_janela, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

ultimo_timestamp = 0
fonte_hud = cv2.FONT_HERSHEY_SIMPLEX

def calcular_distancia(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

# Função robusta de mapeamento (Resolve o problema da INVERSÃO)
def mapear_valor(valor, in_min, in_max, out_min, out_max):
    if in_max - in_min == 0: return out_min
    if in_min < in_max:
        v = max(min(valor, in_max), in_min)
    else:
        v = max(min(valor, in_min), in_max)
    return out_min + (out_max - out_min) * ((v - in_min) / (in_max - in_min))

# ==========================================
# VARIÁVEIS DO CURSOR VIRTUAL E ANTI-TREMOR
# ==========================================
cursor_x, cursor_y = 0.0, 0.0
suavidade_cursor = 0.12  # Velocidade do deslize
zona_morta = 15          # O raio de "imunidade" contra tremores do olho (em pixels)

# Limites Iniciais
X_ESQ, X_DIR = 0.45, 0.55
Y_CIMA, Y_BAIXO = 0.45, 0.55

botao_1_estado = 0
botao_2_estado = 0

# ==========================================
# VARIÁVEIS DA NOVA CALIBRAÇÃO (SMART FOCUS)
# ==========================================
calibrando = False
fase_calib = 0
buffer_ratios = []
progresso_foco = 0

with FaceLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)

        # --- CORREÇÃO DA BARRA CINZA (AJUSTE PARA MACBOOK 16:10) ---
        h_orig, w_orig, _ = frame.shape
        w_ideal = int(h_orig * (16 / 10)) # Calcula a largura exata para caber na tela do Mac

        if w_orig > w_ideal:
            corte_lateral = (w_orig - w_ideal) // 2
            # Fatiando a matriz (Crop) para remover as pontas e encaixar na tela
            frame = frame[:, corte_lateral:(w_orig - corte_lateral)]
        # ----------------------------------------------------------

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        altura, largura, canais = frame.shape

        if cursor_x == 0.0:
            cursor_x, cursor_y = largura / 2, altura / 2

        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= ultimo_timestamp:
            timestamp_ms = ultimo_timestamp + 1
        ultimo_timestamp = timestamp_ms

        resultado = landmarker.detect_for_video(mp_image, timestamp_ms)

        # Interface Base (Botões) - Só aparece se NÃO estiver calibrando
        if not calibrando:
            bx1, by1, bw, bh = 150, altura // 2 - 100, 200, 200
            bx2, by2 = largura - 350, altura // 2 - 100
            cv2.rectangle(frame, (bx1, by1), (bx1+bw, by1+bh), (0, 50, 50), 2)
            cv2.putText(frame, "SISTEMA A", (bx1 + 40, by1 + 100), fonte_hud, 0.7, (0, 255, 255), 2)
            cv2.rectangle(frame, (bx2, by2), (bx2+bw, by2+bh), (50, 0, 50), 2)
            cv2.putText(frame, "SISTEMA B", (bx2 + 40, by2 + 100), fonte_hud, 0.7, (255, 0, 255), 2)

        if resultado.face_landmarks:
            for face_landmarks in resultado.face_landmarks:
                pts = [(int(lm.x * largura), int(lm.y * altura)) for lm in face_landmarks]

                pupila_esq = pts[473]; canto_int_esq = pts[362]; canto_ext_esq = pts[263]; topo_esq = pts[386]; base_esq = pts[374]
                pupila_dir = pts[468]; canto_int_dir = pts[133]; canto_ext_dir = pts[33]; topo_dir = pts[159]; base_dir = pts[145]

                # Eixo X
                w_total_esq = calcular_distancia(canto_int_esq, canto_ext_esq)
                ratio_x_esq = calcular_distancia(pupila_esq, canto_int_esq) / w_total_esq if w_total_esq > 0 else 0.5
                w_total_dir = calcular_distancia(canto_int_dir, canto_ext_dir)
                ratio_x_dir = calcular_distancia(pupila_dir, canto_int_dir) / w_total_dir if w_total_dir > 0 else 0.5
                ratio_x_medio = (ratio_x_esq + ratio_x_dir) / 2.0

                # Eixo Y
                h_total_esq = calcular_distancia(topo_esq, base_esq)
                ratio_y_esq = calcular_distancia(pupila_esq, topo_esq) / h_total_esq if h_total_esq > 0 else 0.5
                h_total_dir = calcular_distancia(topo_dir, base_dir)
                ratio_y_dir = calcular_distancia(pupila_dir, topo_dir) / h_total_dir if h_total_dir > 0 else 0.5
                ratio_y_medio = (ratio_y_esq + ratio_y_dir) / 2.0

                # ==========================================
                # LÓGICA DE AUTO-CALIBRAÇÃO (SMART FOCUS)
                # ==========================================
                if calibrando:
                    alvo_pos = (0,0)
                    msg_calib = ""
                    valor_atual = 0.0

                    # Define a posição do Alvo com base na Fase
                    if fase_calib == 0:
                        alvo_pos = (50, altura // 2)
                        msg_calib = "FASE 1/4: OLHE PARA A ESQUERDA"
                        valor_atual = ratio_x_medio
                    elif fase_calib == 1:
                        alvo_pos = (largura - 50, altura // 2)
                        msg_calib = "FASE 2/4: OLHE PARA A DIREITA"
                        valor_atual = ratio_x_medio
                    elif fase_calib == 2:
                        alvo_pos = (largura // 2, 50)
                        msg_calib = "FASE 3/4: OLHE PARA CIMA"
                        valor_atual = ratio_y_medio
                    elif fase_calib == 3:
                        alvo_pos = (largura // 2, altura - 50)
                        msg_calib = "FASE 4/4: OLHE PARA BAIXO"
                        valor_atual = ratio_y_medio

                    # Desenha o Alvo
                    cv2.circle(frame, alvo_pos, 20, (255, 255, 0), cv2.FILLED)
                    cv2.circle(frame, alvo_pos, 35, (0, 255, 255), 2)
                    cv2.putText(frame, msg_calib, (largura//2 - 250, altura//2), fonte_hud, 1.2, (0, 255, 255), 3)

                    # Motor de Estabilidade Dinâmico Avançado
                    buffer_ratios.append(valor_atual)
                    if len(buffer_ratios) > 20: buffer_ratios.pop(0)

                    if len(buffer_ratios) == 20:
                        variancia = max(buffer_ratios) - min(buffer_ratios)

                        # Tratamento cirúrgico para cada anatomia do olho
                        if fase_calib < 2:
                            # Eixo X (Olhar para os lados é fácil e estável)
                            tolerancia = 0.015
                            penalidade = 5
                        elif fase_calib == 2:
                            # Eixo Y - Cima (Pálpebra sobe, gera ruído moderado)
                            tolerancia = 0.045
                            penalidade = 3
                        else:
                            # Eixo Y - Baixo (Pálpebra cobre a pupila, ruído extremo)
                            tolerancia = 0.080 # Tolerância enorme
                            penalidade = 0     # NÃO subtrai progresso se a câmera perder a pupila!

                        if variancia < tolerancia:
                            progresso_foco += 3 # Enche um pouco mais rápido
                        else:
                            progresso_foco = max(0, progresso_foco - penalidade)

                        # Barra de Progresso visual em cima do alvo
                        cv2.rectangle(frame, (alvo_pos[0]-40, alvo_pos[1]+50), (alvo_pos[0]-40 + int((progresso_foco/100)*80), alvo_pos[1]+60), (0, 255, 0), -1)

                        # Se o carregamento chegou a 100% (Olhou fixo por um tempo)
                        if progresso_foco >= 100:
                            valor_final = sum(buffer_ratios) / len(buffer_ratios)
                            if fase_calib == 0: X_ESQ = valor_final
                            elif fase_calib == 1: X_DIR = valor_final
                            elif fase_calib == 2: Y_CIMA = valor_final
                            elif fase_calib == 3: Y_BAIXO = valor_final

                            # Efeito de Sucesso e Avanço
                            cv2.rectangle(frame, (0,0), (largura, altura), (0, 255, 0), 10)
                            fase_calib += 1
                            buffer_ratios.clear()
                            progresso_foco = 0

                            if fase_calib > 3:
                                calibrando = False
                                print("Calibração Concluída com Sucesso!")

                # ==========================================
                # O CURSOR VIRTUAL COM ANTI-TREMOR
                # ==========================================
                if not calibrando:
                    # Mapeamento Inteligente (Aplica os valores exatos dos limites da tela)
                    alvo_x = mapear_valor(ratio_x_medio, X_ESQ, X_DIR, 50, largura - 50)
                    alvo_y = mapear_valor(ratio_y_medio, Y_CIMA, Y_BAIXO, 50, altura - 50)

                    # A Zona Morta: O cursor só se move se o olho pular mais do que a zona de tremor
                    dist_x = abs(alvo_x - cursor_x)
                    dist_y = abs(alvo_y - cursor_y)

                    if dist_x > zona_morta:
                        cursor_x += (alvo_x - cursor_x) * suavidade_cursor
                    if dist_y > zona_morta:
                        cursor_y += (alvo_y - cursor_y) * suavidade_cursor

                # Renderização Diagnóstica
                cv2.circle(frame, pupila_dir, 3, (0, 0, 255), -1)
                cv2.circle(frame, pupila_dir, 10, (0, 255, 0), 1)
                cv2.circle(frame, pupila_esq, 3, (0, 0, 255), -1)
                cv2.circle(frame, pupila_esq, 10, (0, 255, 0), 1)

                cv2.putText(frame, "TELEMETRIA OCULAR", (20, 40), fonte_hud, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"X (Esq: {X_ESQ:.3f} | Dir: {X_DIR:.3f})", (20, 70), fonte_hud, 0.5, (0, 255, 0), 1)
                cv2.putText(frame, f"Y (Top: {Y_CIMA:.3f} | Bot: {Y_BAIXO:.3f})", (20, 100), fonte_hud, 0.5, (0, 255, 0), 1)

        # Processamento Visual Final e Interações
        if not calibrando:
            c_x, c_y = int(cursor_x), int(cursor_y)
            cv2.line(frame, (c_x - 20, c_y), (c_x + 20, c_y), (0, 0, 255), 2)
            cv2.line(frame, (c_x, c_y - 20), (c_x, c_y + 20), (0, 0, 255), 2)
            cv2.circle(frame, (c_x, c_y), zona_morta, (0, 100, 100), 1) # Desenha o raio da zona morta

            # Interação com os Botões
            if bx1 < c_x < bx1 + bw and by1 < c_y < by1 + bh:
                botao_1_estado = min(100, botao_1_estado + 5)
            else:
                botao_1_estado = max(0, botao_1_estado - 10)

            if bx2 < c_x < bx2 + bw and by2 < c_y < by2 + bh:
                botao_2_estado = min(100, botao_2_estado + 5)
            else:
                botao_2_estado = max(0, botao_2_estado - 10)

            if botao_1_estado > 0:
                h_fill = int((botao_1_estado / 100.0) * bh)
                cv2.rectangle(frame, (bx1, by1 + bh - h_fill), (bx1+bw, by1+bh), (0, 255, 255), -1)
                cv2.putText(frame, "SISTEMA A", (bx1 + 40, by1 + 100), fonte_hud, 0.7, (0, 0, 0), 2)
                if botao_1_estado == 100: cv2.putText(frame, "ATIVADO!", (bx1 + 45, by1 + 140), fonte_hud, 0.8, (0, 0, 255), 3)

            if botao_2_estado > 0:
                h_fill = int((botao_2_estado / 100.0) * bh)
                cv2.rectangle(frame, (bx2, by2 + bh - h_fill), (bx2+bw, by2+bh), (255, 0, 255), -1)
                cv2.putText(frame, "SISTEMA B", (bx2 + 40, by2 + 100), fonte_hud, 0.7, (0, 0, 0), 2)
                if botao_2_estado == 100: cv2.putText(frame, "ATIVADO!", (bx2 + 45, by2 + 140), fonte_hud, 0.8, (0, 255, 0), 3)

        cv2.imshow(nome_janela, frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'): break
        elif tecla == ord('c') and not calibrando:
            calibrando = True
            fase_calib = 0
            buffer_ratios.clear()
            progresso_foco = 0

cap.release()
cv2.destroyAllWindows()
