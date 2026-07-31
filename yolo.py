import cv2
from ultralytics import YOLO

# 1. Carrega o modelo YOLOv8 nano
model = YOLO('yolov8n.pt')

# 2. Inicializa a webcam do MacBook
cap = cv2.VideoCapture(0)

print("Iniciando YOLOv8... Pressione 'q' para sair.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Espelhar para ficar mais natural
    frame = cv2.flip(frame, 1)

    # 3. Executa a detecção no frame atual
    results = model(frame, stream=True)

    # 4. Processa os resultados e desenha na tela
    for r in results:
        annotated_frame = r.plot()

    # Mostra o resultado
    cv2.imshow("Detector de Objetos YOLOv8", annotated_frame)

    # CORREÇÃO: Máscara 0xFF aplicada corretamente
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
