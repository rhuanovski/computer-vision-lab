import cv2
import urllib.request
import os
import mediapipe as mp
import math
import json
import time

arquivo_settings = 'hand_properties.json'

model_path = 'gesture_recognizer.task'
if not os.path.exists(model_path):
    print("Baixando o modelo neural de reconhecimento de gestos (~3MB)...")
    url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
    urllib.request.urlretrieve(url, model_path)
    print("Download concluído!")

# Inicializando a classe correta (IA de Gestos)
BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

conexoes = [
    (0,1), (1,2), (2,3), (3,4),
    (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12),
    (9,13), (13,14), (14,15), (15,16),
    (13,17), (0,17), (17,18), (18,19), (19,20)
]

def toque_no_botao(x_dedo, y_dedo, x_btn, y_btn, largura_btn, altura_btn):
    return (x_btn < x_dedo < x_btn + largura_btn) and (y_btn < y_dedo < y_btn + altura_btn)

def calcular_distancia(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def salvar_biometria(dados):
    with open(arquivo_settings, 'w') as f:
        json.dump(dados, f)
    print(f"✅ Dados biométricos salvos em {arquivo_settings}!")

def carregar_biometria():
    if os.path.exists(arquivo_settings):
        with open(arquivo_settings, 'r') as f:
            return json.load(f)
    return None

def rodar_calibracao(cap, landmarker):
    print("\n" + "="*40)
    print("INICIANDO CALIBRAÇÃO BIOMÉTRICA (HandID)")
    print("="*40)

    config = {}
    fases = ["Abre a Palma", "Faz Beliscão (Clique)", "Junta Indicador+Médio (Scroll)"]
    coletas = []
    fase_atual = 0
    tempo_coleta = 2.0 # Tempo menor porque agora o usuário é obrigado a fazer a pose perfeita
    start_time = None
    ultimo_timestamp_setup = 0

    nome_janela_setup = 'Laboratorio de Visao Computacional - SETUP'
    cv2.namedWindow(nome_janela_setup, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(nome_janela_setup, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    while fase_atual < len(fases):
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        altura, largura, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= ultimo_timestamp_setup:
            timestamp_ms = ultimo_timestamp_setup + 1
        ultimo_timestamp_setup = timestamp_ms

        resultado = landmarker.recognize_for_video(mp_image, timestamp_ms)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (largura, altura), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        cv2.putText(frame, "SETUP BIOMETRICO", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.putText(frame, f"Fase {fase_atual+1}/3: {fases[fase_atual]}", (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

        mao_detectada = False
        if resultado.hand_landmarks and resultado.handedness:
            for idx, (mao, info_mao) in enumerate(zip(resultado.hand_landmarks, resultado.handedness)):
                if info_mao[0].category_name == 'Left':
                    mao_detectada = True

                    nome_do_gesto = "Nenhum"
                    if resultado.gestures and len(resultado.gestures) > idx:
                        if len(resultado.gestures[idx]) > 0:
                            nome_do_gesto = resultado.gestures[idx][0].category_name

                    pontos = [(int(pt.x * largura), int(pt.y * altura)) for pt in mao]
                    for ponto in pontos: cv2.circle(frame, ponto, 5, (255, 150, 0), cv2.FILLED)

                    # Extração de pontos vitais para o Filtro Híbrido
                    p_0 = pontos[0]   # Pulso
                    p_12 = pontos[12] # Dedo Médio
                    p_16 = pontos[16] # Dedo Anelar

                    p_palma = calcular_distancia(pontos[0], pontos[9])
                    d_clique = calcular_distancia(pontos[4], pontos[8])
                    d_scroll = calcular_distancia(pontos[8], pontos[12])

                    # Distâncias de extensão dos dedos (para garantir que a mão não está fechada)
                    extensao_medio = calcular_distancia(p_0, p_12)
                    extensao_anelar = calcular_distancia(p_0, p_16)

                    gesto_correto = False

                    # ==========================================
                    # IA + GEOMETRIA: ESCANEAMENTO RIGOROSO
                    # ==========================================
                    if fase_atual == 0:
                        # Fase 0 usa 100% da IA, pois ela conhece a "Open_Palm" perfeitamente
                        if nome_do_gesto == 'Open_Palm':
                            gesto_correto = True
                        else:
                            cv2.putText(frame, "Abra bem a mao e pare!", (largura // 2 - 200, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                    elif fase_atual == 1:
                        # Fase 1: Geometria do clique + Garantia Anatômica
                        # O dedo médio DEVE estar esticado (maior que 80% da palma) para provar que não é um punho
                        if d_clique < (p_palma * 0.6) and extensao_medio > (p_palma * 0.8):
                            gesto_correto = True
                        else:
                            if d_clique >= (p_palma * 0.6):
                                cv2.putText(frame, "Junte mais o polegar e o indicador!", (largura // 2 - 300, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            else:
                                cv2.putText(frame, "Estique os outros dedos!", (largura // 2 - 200, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 150, 255), 2)

                    elif fase_atual == 2:
                        # Fase 2: Geometria do scroll + Garantia Anatômica
                        # Indicador e médio juntos, polegar afastado, e anelar esticado
                        if d_scroll < (p_palma * 0.5) and d_clique > (p_palma * 0.7) and extensao_anelar > (p_palma * 0.7):
                            gesto_correto = True
                        else:
                            if d_scroll >= (p_palma * 0.5):
                                cv2.putText(frame, "Cole o indicador no medio!", (largura // 2 - 250, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            elif d_clique <= (p_palma * 0.7):
                                cv2.putText(frame, "Afaste o polegar!", (largura // 2 - 150, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 150, 255), 2)
                            else:
                                cv2.putText(frame, "Estique os outros dedos!", (largura // 2 - 200, altura - 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 150, 255), 2)

                    # --- CRONÔMETRO DE PRONTIDÃO ---
                    if gesto_correto:
                        if start_time is None:
                            start_time = time.time()
                            coletas = []

                        tempo_passado = time.time() - start_time
                        progresso = int((tempo_passado / tempo_coleta) * 100)

                        # Retângulo verde na tela inteira para indicar que está lendo perfeitamente
                        cv2.rectangle(frame, (0, 0), (largura, altura), (0, 255, 0), 10)
                        cv2.putText(frame, f"Lendo anatomia... {progresso}%", (largura // 2 - 200, altura - 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                        coletas.append((p_palma, d_clique, d_scroll))

                        if tempo_passado >= tempo_coleta:
                            config['palma_ref'] = sum(c[0] for c in coletas) / len(coletas)
                            media_clique = sum(c[1] for c in coletas) / len(coletas)
                            media_scroll = sum(c[2] for c in coletas) / len(coletas)

                            if fase_atual == 1:
                                config['multiplicador_clique'] = (media_clique / config['palma_ref']) * 1.6
                            elif fase_atual == 2:
                                config['multiplicador_scroll'] = (media_scroll / config['palma_ref']) * 1.2

                            fase_atual += 1
                            start_time = None

                            # Transição visual suave
                            overlay_sucesso = frame.copy()
                            cv2.rectangle(overlay_sucesso, (0, 0), (largura, altura), (0, 255, 0), -1)
                            frame_sucesso = cv2.addWeighted(overlay_sucesso, 0.5, frame, 0.5, 0)
                            cv2.imshow(nome_janela_setup, frame_sucesso)
                            cv2.waitKey(600)
                    else:
                        start_time = None

        if not mao_detectada and start_time is not None:
             start_time = None

        cv2.imshow(nome_janela_setup, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cv2.destroyWindow(nome_janela_setup)
    return config

def rodar_app():
    tela_atual = "MENU"
    offset_scroll_atual = 0.0
    offset_scroll_alvo = 0.0
    suavidade = 0.15
    itens_lista = [f"Requisito de Sistema {i}" for i in range(1, 40)]
    espacamento_lista = 50

    rect_x, rect_y, rect_w, rect_h = 400, 200, 250, 150
    is_dragging = False
    offset_drag_x, offset_drag_y = 0, 0

    tempo_inicio_punho = None
    ancora_scroll_x = None
    ancora_scroll_y = None
    ultimo_timestamp_app = 0

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 60)

    with GestureRecognizer.create_from_options(options) as landmarker:
        biometria = carregar_biometria()
        if not biometria:
            biometria = rodar_calibracao(cap, landmarker)
            if 'palma_ref' in biometria: salvar_biometria(biometria)
            else: biometria = {'multiplicador_clique': 0.45, 'multiplicador_scroll': 0.35}

        meu_fator_clique = biometria.get('multiplicador_clique', 0.45)
        meu_fator_scroll = biometria.get('multiplicador_scroll', 0.35)

        nome_janela_app = 'Laboratorio Mac - Interface Gestual'
        cv2.namedWindow(nome_janela_app, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(nome_janela_app, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.time() * 1000)
            if timestamp_ms <= ultimo_timestamp_app:
                timestamp_ms = ultimo_timestamp_app + 1
            ultimo_timestamp_app = timestamp_ms

            resultado = landmarker.recognize_for_video(mp_image, timestamp_ms)
            altura, largura, _ = frame.shape

            clique_ativo = False
            centro_x, centro_y = 0, 0
            scroll_ativo = False

            if resultado.hand_landmarks and resultado.handedness:
                for idx, (mao, info_mao) in enumerate(zip(resultado.hand_landmarks, resultado.handedness)):

                    if info_mao[0].category_name == 'Right':
                        for (i, j) in conexoes:
                            pontos_ign = [(int(pt.x * largura), int(pt.y * altura)) for pt in mao]
                            cv2.line(frame, pontos_ign[i], pontos_ign[j], (100, 100, 100), 2)
                        continue

                    nome_do_gesto = "Nenhum"
                    if resultado.gestures and len(resultado.gestures) > idx:
                        if len(resultado.gestures[idx]) > 0:
                            nome_do_gesto = resultado.gestures[idx][0].category_name

                    pontos = [(int(pt.x * largura), int(pt.y * altura)) for pt in mao]

                    for (i, j) in conexoes:
                        cv2.line(frame, pontos[i], pontos[j], (255, 150, 0), 2)
                    for ponto in pontos:
                        cv2.circle(frame, ponto, 4, (0, 0, 255), -1)

                    tamanho_palma_atual = calcular_distancia(pontos[0], pontos[9])
                    limite_clique = tamanho_palma_atual * meu_fator_clique
                    limite_scroll = tamanho_palma_atual * meu_fator_scroll

                    p_0 = pontos[0]
                    p_4 = pontos[4]
                    p_8 = pontos[8]
                    p_12 = pontos[12]

                    distancia_clique = calcular_distancia(p_4, p_8)
                    distancia_scroll = calcular_distancia(p_8, p_12)

                    if nome_do_gesto == 'Closed_Fist':
                        if tempo_inicio_punho is None:
                            tempo_inicio_punho = time.time()
                        else:
                            tempo_segurando = time.time() - tempo_inicio_punho
                            if tempo_segurando >= 0.8:
                                if tela_atual != "MENU":
                                    tela_atual = "MENU"
                                    is_dragging = False
                                    ancora_scroll_y = None
                                    tempo_inicio_punho = None
                                    cv2.waitKey(400)
                                    continue
                    else:
                        tempo_inicio_punho = None

                    is_mao_aberta = (nome_do_gesto != 'Closed_Fist')

                    if ancora_scroll_y is not None:
                        tolerancia_scroll = limite_scroll * 1.4
                        tolerancia_clique = limite_clique * 0.3
                    else:
                        tolerancia_scroll = limite_scroll * 0.9
                        tolerancia_clique = limite_clique

                    if is_mao_aberta and distancia_scroll < tolerancia_scroll and distancia_clique > tolerancia_clique:
                        scroll_ativo = True

                        if ancora_scroll_y is None:
                            ancora_scroll_x = p_8[0]
                            ancora_scroll_y = p_8[1]
                        else:
                            delta_y = p_8[1] - ancora_scroll_y
                            zona_morta = int(tamanho_palma_atual * 0.4)

                            cv2.circle(frame, (ancora_scroll_x, ancora_scroll_y), zona_morta, (100, 100, 100), 2)
                            cv2.line(frame, (ancora_scroll_x, ancora_scroll_y), p_8, (0, 255, 255), 3)
                            cv2.circle(frame, p_8, 10, (0, 255, 255), cv2.FILLED)

                            if abs(delta_y) > zona_morta:
                                velocidade = (abs(delta_y) - zona_morta) * 0.15

                                if delta_y > 0:
                                    offset_scroll_alvo -= velocidade
                                else:
                                    offset_scroll_alvo += velocidade

                                cv2.putText(frame, f"Vel: {velocidade:.1f}", (p_8[0] + 30, p_8[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            else:
                                cv2.putText(frame, "Puxe para rolar", (p_8[0] + 30, p_8[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
                    else:
                        ancora_scroll_x = None
                        ancora_scroll_y = None

                    if is_mao_aberta and distancia_clique < limite_clique and not scroll_ativo:
                        clique_ativo = True
                        centro_x = (p_4[0] + p_8[0]) // 2
                        centro_y = (p_4[1] + p_8[1]) // 2
                        cv2.circle(frame, (centro_x, centro_y), 15, (0, 255, 0), cv2.FILLED)


            bw_voltar, bh_voltar = 200, 60
            bx_voltar = largura - bw_voltar - 50
            by_voltar = 30

            if tela_atual == "MENU":
                cv2.putText(frame, "MENU PRINCIPAL", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)

                bx1, by1, bw1, bh1 = 50, 180, 350, 80
                cv2.rectangle(frame, (bx1, by1), (bx1+bw1, by1+bh1), (255, 100, 0), -1)
                cv2.putText(frame, "1. Painel de Scroll", (bx1 + 20, by1 + 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                bx_drag, by_drag, bw_drag, bh_drag = 50, 280, 350, 80
                cv2.rectangle(frame, (bx_drag, by_drag), (bx_drag+bw_drag, by_drag+bh_drag), (150, 0, 150), -1)
                cv2.putText(frame, "2. Arrastar Objeto", (bx_drag + 20, by_drag + 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                if clique_ativo:
                    if toque_no_botao(centro_x, centro_y, bx1, by1, bw1, bh1):
                        tela_atual = "PAINEL"
                        cv2.waitKey(300)
                    elif toque_no_botao(centro_x, centro_y, bx_drag, by_drag, bw_drag, bh_drag):
                        tela_atual = "ARRASTAR"
                        cv2.waitKey(300)

            elif tela_atual == "PAINEL":
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (largura, altura), (0, 40, 0), -1)
                frame = cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

                limite_inferior = -((len(itens_lista) * espacamento_lista) - (altura - 200))
                if offset_scroll_alvo > 0: offset_scroll_alvo = 0
                if offset_scroll_alvo < limite_inferior: offset_scroll_alvo = limite_inferior
                offset_scroll_atual += (offset_scroll_alvo - offset_scroll_atual) * suavidade

                area_y_inicio = 200
                for i, item in enumerate(itens_lista):
                    pos_y = area_y_inicio + (i * espacamento_lista) + int(offset_scroll_atual)
                    if 160 < pos_y < altura + 20:
                        cv2.putText(frame, item, (50, pos_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)

                cv2.rectangle(frame, (0, 0), (largura, 150), (0, 0, 0), -1)
                cv2.putText(frame, "SCROLL ELASTICO ATIVO", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                cv2.rectangle(frame, (bx_voltar, by_voltar), (bx_voltar+bw_voltar, by_voltar+bh_voltar), (0, 0, 255), -1)
                cv2.putText(frame, "Voltar", (bx_voltar + 50, by_voltar + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                if clique_ativo and toque_no_botao(centro_x, centro_y, bx_voltar, by_voltar, bw_voltar, bh_voltar):
                    tela_atual = "MENU"
                    offset_scroll_alvo = 0; offset_scroll_atual = 0
                    cv2.waitKey(300)

            elif tela_atual == "ARRASTAR":
                cv2.putText(frame, "EXPERIMENTO: ARRASTAR", (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                cv2.rectangle(frame, (bx_voltar, by_voltar), (bx_voltar+bw_voltar, by_voltar+bh_voltar), (0, 0, 255), -1)
                cv2.putText(frame, "Voltar", (bx_voltar + 50, by_voltar + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                if clique_ativo:
                    if not is_dragging:
                        if toque_no_botao(centro_x, centro_y, rect_x, rect_y, rect_w, rect_h):
                            is_dragging = True
                            offset_drag_x = centro_x - rect_x
                            offset_drag_y = centro_y - rect_y
                    else:
                        rect_x = centro_x - offset_drag_x
                        rect_y = centro_y - offset_drag_y
                else:
                    is_dragging = False

                rect_x = max(0, min(rect_x, largura - rect_w))
                rect_y = max(0, min(rect_y, altura - rect_h))

                cor_caixa = (0, 255, 0) if is_dragging else (150, 150, 150)
                cv2.rectangle(frame, (int(rect_x), int(rect_y)), (int(rect_x + rect_w), int(rect_y + rect_h)), cor_caixa, -1)

                texto_caixa = "SEGURANDO!" if is_dragging else "Arraste-me"
                cv2.putText(frame, texto_caixa, (int(rect_x) + 20, int(rect_y) + 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3)

                if clique_ativo and not is_dragging and toque_no_botao(centro_x, centro_y, bx_voltar, by_voltar, bw_voltar, bh_voltar):
                    tela_atual = "MENU"
                    cv2.waitKey(300)

            cv2.imshow(nome_janela_app, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('q'): break
            elif tecla == ord('c'):
                print("Recalibrando...")
                cv2.destroyWindow(nome_janela_app)
                biometria = rodar_calibracao(cap, landmarker)
                if 'palma_ref' in biometria:
                    salvar_biometria(biometria)
                    meu_fator_clique = biometria['multiplicador_clique']
                    meu_fator_scroll = biometria['multiplicador_scroll']

                cv2.namedWindow(nome_janela_app, cv2.WINDOW_NORMAL)
                cv2.setWindowProperty(nome_janela_app, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    cap.release()
    cv2.destroyAllWindows()

rodar_app()
