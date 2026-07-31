import cv2
import numpy as np

# Inicia a captura de vídeo da webcam (0 é a câmera padrão)
cap = cv2.VideoCapture(0)

print("Pressione 'q' para sair do programa.")

while True:
    # Lê cada frame (quadro) do vídeo
    ret, frame = cap.read()
    if not ret:
        break

    # Inverte o frame como um espelho (mais intuitivo de usar)
    frame = cv2.flip(frame, 1)

    # 1. FILTRAGEM ESPACIAL: Desfoque Gaussiano para reduzir o ruído do sensor
    # Usa uma máscara (kernel) 11x11
    frame_suavizado = cv2.GaussianBlur(frame, (11, 11), 0)

    # 2. MODELOS DE CORES: Converte de BGR para HSV
    hsv = cv2.cvtColor(frame_suavizado, cv2.COLOR_BGR2HSV)

    # 3. PROCESSAMENTO DE COR: Definindo os limites da cor AZUL no modelo HSV
    # H (Matiz): 100 a 140 é a faixa do azul
    # S e V: 150 a 255 ignora tons muito escuros ou muito desbotados
    azul_baixo = np.array([100, 150, 0])
    azul_alto = np.array([140, 255, 255])

    # Cria a máscara: Pinta de branco o que está dentro do limite azul, o resto de preto
    mascara = cv2.inRange(hsv, azul_baixo, azul_alto)

    # (Extra) Operações Morfológicas para limpar falhas na máscara
    mascara = cv2.erode(mascara, None, iterations=2)
    mascara = cv2.dilate(mascara, None, iterations=2)

    # Encontra os contornos dos objetos brancos na máscara
    contornos, _ = cv2.findContours(mascara.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Se encontrou algum contorno (ou seja, se tem algo azul na tela)
    if len(contornos) > 0:
        # Pega o maior contorno encontrado (para não pegar ruídos pequenos)
        maior_contorno = max(contornos, key=cv2.contourArea)

        # Desenha um círculo ao redor desse objeto
        ((x, y), raio) = cv2.minEnclosingCircle(maior_contorno)

        # Só desenha se o objeto for grande o suficiente (raio > 10 pixels)
        if raio > 10:
            cv2.circle(frame, (int(x), int(y)), int(raio), (0, 255, 255), 2) # Desenha um círculo amarelo

    # Exibe as janelas para você ver o processo
    cv2.imshow("Original com Rastreador", frame)
    cv2.imshow("Mascara HSV (Como o PC enxerga)", mascara)

    # Sai do loop se apertar a tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Encerra e fecha tudo
cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
