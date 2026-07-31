import cv2

# O índice 0 chama a câmera integrada do MacBook
cap = cv2.VideoCapture(0)

print("Pressione a tecla 'q' na janela do vídeo para encerrar.")

while True:
    # Captura frame a frame
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Converte a imagem colorida para tons de cinza
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Aplica o detector de bordas (ajuste os valores 50 e 150 para ver o que acontece)
    bordas = cv2.Canny(gray, 50, 150)

    # Mostra o resultado em uma janela nativa do macOS
    cv2.imshow('Visao Computacional - Bordas', bordas)

    # Condição de saída: apertar a tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpa a memória e fecha a câmera
cap.release()
cv2.destroyAllWindows()
