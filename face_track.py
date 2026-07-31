import cv2
import urllib.request
import os
import mediapipe as mp
import time
import numpy as np
import math

print("Iniciando Experimento HUD de Face Tracking v5.1 (Biometria + Telemetria Corrigida)...")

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

nome_janela = 'Laboratorio Mac - Face Tracking HUD'
cv2.namedWindow(nome_janela, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(nome_janela, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

ultimo_timestamp = 0

fonte_hud = cv2.FONT_HERSHEY_SIMPLEX
escala_rotulo = 0.6
espessura_rotulo = 2

# ==========================================
# CORREÇÃO DA MATRIZ DO CRÂNIO 3D
# Eixo Y positivo = desce na tela
# Eixo Z positivo = afasta da câmera
# ==========================================
face_3d_model = np.array([
    [0.0, 0.0, 0.0],            # Ponta do nariz (Centro absoluto)
    [0.0, 330.0, 65.0],         # Queixo
    [-225.0, -170.0, 135.0],    # Canto do olho esquerdo
    [225.0, -170.0, 135.0],     # Canto do olho direito
    [-150.0, 150.0, 125.0],     # Canto da boca esquerdo
    [150.0, 150.0, 125.0]       # Canto da boca direito
], dtype=np.float64)

def calcular_distancia(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

tempo_inicio_lock = None
alvo_travado = False
duracao_animacao = 0.8

contador_piscadas = 0
olhos_fechados = False
tempo_sessao_inicio = time.time()

with FaceLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        altura, largura, canais = frame.shape

        focal_length = 1 * largura
        cam_matrix = np.array([ [focal_length, 0, largura / 2],
                                [0, focal_length, altura / 2],
                                [0, 0, 1]])
        dist_matrix = np.zeros((4, 1), dtype=np.float64)

        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= ultimo_timestamp:
            timestamp_ms = ultimo_timestamp + 1
        ultimo_timestamp = timestamp_ms

        resultado = landmarker.detect_for_video(mp_image, timestamp_ms)

        if resultado.face_landmarks:
            if tempo_inicio_lock is None:
                tempo_inicio_lock = time.time()
                alvo_travado = False

            for face_landmarks in resultado.face_landmarks:

                pts = [(int(lm.x * largura), int(lm.y * altura)) for lm in face_landmarks]

                x_min = min(p[0] for p in pts)
                y_min = min(p[1] for p in pts)
                x_max = max(p[0] for p in pts)
                y_max = max(p[1] for p in pts)

                margem = 20
                x_min = max(0, x_min - margem)
                y_min = max(0, y_min - margem)
                x_max = min(largura, x_max + margem)
                y_max = min(altura, y_max + margem)

                cx, cy = pts[1]
                largura_rosto = x_max - x_min
                z_estimado = (10000 / largura_rosto) if largura_rosto > 0 else 0

                # ==========================================
                # CÁLCULO BLINDADO DA TELEMETRIA 3D
                # ==========================================
                face_2d = np.array([
                    pts[1], pts[152], pts[33], pts[263], pts[61], pts[291]
                ], dtype=np.float64)

                sucesso, rot_vec, trans_vec = cv2.solvePnP(face_3d_model, face_2d, cam_matrix, dist_matrix)
                rmat, _ = cv2.Rodrigues(rot_vec)

                # Conversão matemática rigorosa de Matriz de Rotação para Ângulos de Euler
                sy = math.sqrt(rmat[0,0] * rmat[0,0] +  rmat[1,0] * rmat[1,0])
                if sy >= 1e-6:
                    pitch = math.degrees(math.atan2(rmat[2,1] , rmat[2,2]))
                    yaw = math.degrees(math.atan2(-rmat[2,0], sy))
                    roll = math.degrees(math.atan2(rmat[1,0], rmat[0,0]))
                else:
                    pitch = math.degrees(math.atan2(-rmat[1,2], rmat[1,1]))
                    yaw = math.degrees(math.atan2(-rmat[2,0], sy))
                    roll = 0

                # INVERTE O YAW PARA FICAR NATURAL NO ESPELHO (Direita = Positivo)
                yaw = -yaw

                # ==========================================
                # ANÁLISE BIOMÉTRICA (EAR E MAR)
                # ==========================================
                h_olho_esq = calcular_distancia(pts[159], pts[145])
                w_olho_esq = calcular_distancia(pts[33], pts[133])
                ear_esq = h_olho_esq / w_olho_esq if w_olho_esq != 0 else 0

                h_olho_dir = calcular_distancia(pts[386], pts[374])
                w_olho_dir = calcular_distancia(pts[362], pts[263])
                ear_dir = h_olho_dir / w_olho_dir if w_olho_dir != 0 else 0

                ear_medio = (ear_esq + ear_dir) / 2.0

                limite_piscada = 0.22
                if ear_medio < limite_piscada:
                    if not olhos_fechados:
                        contador_piscadas += 1
                        olhos_fechados = True
                else:
                    olhos_fechados = False

                minutos_passados = (time.time() - tempo_sessao_inicio) / 60.0
                bpm = contador_piscadas / minutos_passados if minutos_passados > 0 else 0

                h_boca = calcular_distancia(pts[13], pts[14])
                w_boca = calcular_distancia(pts[78], pts[308])
                mar = h_boca / w_boca if w_boca != 0 else 0

                limite_boca = 0.15
                estado_boca = "ABERTA" if mar > limite_boca else "FECHADA"

                # ==========================================
                # MÁQUINA DE ESTADOS DO LOCK-ON E DISTRAÇÃO
                # ==========================================
                tempo_passado = time.time() - tempo_inicio_lock
                progresso = min(1.0, tempo_passado / duracao_animacao)

                if progresso < 1.0:
                    alvo_travado = False
                    easing = 1 - pow(1 - progresso, 3)
                    w_final, h_final = x_max - x_min, y_max - y_min
                    w_inicial, h_inicial = largura * 1.5, altura * 1.5
                    w_atual = w_inicial + (w_final - w_inicial) * easing
                    h_atual = h_inicial + (h_final - h_inicial) * easing

                    rx1, rx2 = int(cx - w_atual / 2), int(cx + w_atual / 2)
                    ry1, ry2 = int(cy - h_atual / 2), int(cy + h_atual / 2)
                    cor_hud = (255, 255, 0)
                    texto_rotulo = f"AQUIRINDO ALVO... {int(progresso*100)}%"
                else:
                    alvo_travado = True
                    rx1, ry1, rx2, ry2 = x_min, y_min, x_max, y_max

                    # AGORA SIM! Se girar a cabeça mais de 15 graus:
                    distraido = abs(yaw) > 45 or abs(pitch) > 30
                    if distraido:
                        cor_hud = (0, 255, 255) # Amarelo/Ciano Alerta
                        texto_rotulo = "ALVO DISTRAIDO"
                    else:
                        cor_hud = (0, 0, 255) # Vermelho Travado
                        texto_rotulo = "ALVO BLOQUEADO"

                # RENDERIZAÇÃO
                cv2.line(frame, (0, cy), (largura, cy), (0, 255, 0), 2)
                cv2.line(frame, (cx, 0), (cx, altura), (0, 255, 0), 2)
                cv2.circle(frame, (cx, cy), 4, cor_hud, cv2.FILLED)
                cv2.circle(frame, (cx, cy), 15, (0, 255, 0), 2)

                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), cor_hud, 2)

                comprimento_canto = 30
                cv2.line(frame, (rx1, ry1), (rx1 + comprimento_canto, ry1), cor_hud, 4)
                cv2.line(frame, (rx1, ry1), (rx1, ry1 + comprimento_canto), cor_hud, 4)
                cv2.line(frame, (rx2, ry2), (rx2 - comprimento_canto, ry2), cor_hud, 4)
                cv2.line(frame, (rx2, ry2), (rx2, ry2 - comprimento_canto), cor_hud, 4)

                (w_rot, h_rot), _ = cv2.getTextSize(texto_rotulo, fonte_hud, escala_rotulo, espessura_rotulo)
                ry_rotulo = max(h_rot + 15, ry1)
                cv2.rectangle(frame, (rx1, ry_rotulo - h_rot - 15), (rx1 + w_rot + 10, ry_rotulo - 2), (0, 0, 0), -1)
                cv2.putText(frame, texto_rotulo, (rx1 + 5, ry_rotulo - 10), fonte_hud, escala_rotulo, cor_hud, espessura_rotulo)

                if alvo_travado:
                    # Painel Esquerdo: Telemetria e Posição
                    cv2.putText(frame, "SISTEMA DE NAVEGACAO", (20, 40), fonte_hud, 0.7, (0, 255, 0), 2)
                    telemetria = [f"PITCH: {pitch:.1f}", f"YAW:   {yaw:.1f}", f"ROLL:  {roll:.1f}"]
                    for i, linha in enumerate(telemetria):
                        cv2.putText(frame, linha, (20, 80 + (i * 30)), fonte_hud, 0.6, cor_hud, 2)

                    texto_xyz = f"POS - X: {cx} | Y: {cy} | Z: {z_estimado:.1f}"
                    (w_xyz, h_xyz), _ = cv2.getTextSize(texto_xyz, fonte_hud, 0.6, 2)
                    cv2.rectangle(frame, (cx + 15, cy - 30), (cx + 15 + w_xyz, cy - 30 + h_xyz + 10), (0, 0, 0), -1)
                    cv2.putText(frame, texto_xyz, (cx + 15, cy - 10), fonte_hud, 0.6, (0, 255, 255), 2)

                    # Painel Direito: Análise Biométrica
                    bx = largura - 350
                    cv2.putText(frame, "ANALISE BIOMETRICA", (bx, 40), fonte_hud, 0.7, (0, 255, 0), 2)

                    status_olhos = "FECHADOS" if olhos_fechados else "ABERTOS"
                    biometria_dados = [
                        f"OLHOS: {status_olhos}",
                        f"PISCADAS: {contador_piscadas}",
                        f"TAXA: {int(bpm)} BPM",
                        f"BOCA: {estado_boca}",
                        f"EAR: {ear_medio:.2f} | MAR: {mar:.2f}"
                    ]

                    for i, linha in enumerate(biometria_dados):
                        cor_linha = cor_hud
                        if "FECHADOS" in linha or "ABERTA" in linha:
                            cor_linha = (0, 150, 255)
                        cv2.putText(frame, linha, (bx, 80 + (i * 30)), fonte_hud, 0.6, cor_linha, 2)

        else:
            tempo_inicio_lock = None
            alvo_travado = False
            cv2.putText(frame, "BUSCANDO ALVO...", (largura // 2 - 150, altura // 2), fonte_hud, 1.2, (0, 255, 0), 2)

        cv2.imshow(nome_janela, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
