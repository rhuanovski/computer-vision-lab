import cv2
import os
import subprocess
import threading
import speech_recognition as sr
from PIL import Image
from google import genai
from google.genai import types
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()
chave_secreta = os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=chave_secreta)

print("Carregando modelo YOLOv8...")
modelo_yolo = YOLO('yolov8n.pt')

config_jarvis = types.GenerateContentConfig(
    system_instruction=(
        "Você é um sistema de análise visual estrito. A imagem fornecida já está recortada mostrando apenas o objeto de interesse. "
        "Responda o que é o objeto de forma direta. "
        "Se não for um objeto claro, diga 'Não consigo ver com clareza'. "
        "Nunca invente. Responda em no máximo duas frases curtas."
    ),
    temperature=0.0
)

frame_atual = None
sistema_ativo = True

# Defina aqui as suas palavras de ativação
PALAVRAS_DE_ATIVACAO = ["jarvis", "computador", "sistema"]

def falar(texto):
    """Gera e reproduz a resposta sem interpolar texto em um comando de shell."""
    subprocess.run(
        ["pkill", "-x", "afplay"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    subprocess.run(
        [
            "edge-tts",
            "--voice",
            "pt-BR-AntonioNeural",
            "--text",
            texto,
            "--write-media",
            "resposta.mp3",
        ],
        check=True,
    )
    subprocess.Popen(["afplay", "resposta.mp3"])

def cerebro_jarvis():
    recognizer = sr.Recognizer()
    microfone = sr.Microphone()

    with microfone as source:
        recognizer.adjust_for_ambient_noise(source, duration=1)

    print("\n[🎧] Ouvido ativo. Diga 'Jarvis' antes de perguntar...")

    while sistema_ativo:
        try:
            with microfone as source:
                audio = recognizer.listen(source, timeout=3, phrase_time_limit=8)

            # Força o texto para minúsculo para facilitar a busca da palavra-chave
            texto_usuario = recognizer.recognize_google(audio, language="pt-BR").lower()

            if len(texto_usuario) > 3:
                # ==========================================
                # O FILTRO DA WAKE WORD (ECONOMIA DE API)
                # ==========================================
                ativado = any(palavra in texto_usuario for palavra in PALAVRAS_DE_ATIVACAO)

                if not ativado:
                    # Mostra no terminal o que ouviu, mas NÃO gasta a API
                    print(f"👂 Ignorado (Sem Wake Word): {texto_usuario}")
                    continue # Volta pro início do loop sem acionar o Google

                print(f"\n🗣️ Você: {texto_usuario}")

                if frame_atual is not None and sistema_ativo:
                    frame_proc = frame_atual.copy()

                    print("🔍 YOLO procurando o objeto...")
                    resultados = modelo_yolo(frame_proc, verbose=False)
                    imagem_final = frame_proc

                    if len(resultados) > 0 and len(resultados[0].boxes) > 0:
                        caixas = resultados[0].boxes
                        maior_area = 0
                        melhor_box = None

                        for box in caixas:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            area = (x2 - x1) * (y2 - y1)
                            if area > maior_area:
                                maior_area = area
                                melhor_box = (x1, y1, x2, y2)

                        if melhor_box:
                            x1, y1, x2, y2 = melhor_box
                            h, w, _ = frame_proc.shape
                            x1, y1 = max(0, x1 - 20), max(0, y1 - 20)
                            x2, y2 = min(w, x2 + 20), min(h, y2 + 20)

                            imagem_final = frame_proc[y1:y2, x1:x2]
                            print("[YOLO] 🎯 Objeto isolado do fundo!")
                    else:
                        print("[YOLO] Nenhum objeto detectado. Enviando frame total.")

                    rgb_frame = cv2.cvtColor(imagem_final, cv2.COLOR_BGR2RGB)
                    imagem_pil = Image.fromarray(rgb_frame)

                    # Chamada à API (agora protegida contra spam)
                    resposta = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=[imagem_pil, texto_usuario],
                        config=config_jarvis
                    )

                    texto_ia = resposta.text.strip().replace("'", "").replace('"', '')
                    print(f"🤖 Jarvis: {texto_ia}")

                    falar(texto_ia)

        except sr.WaitTimeoutError:
            pass
        except sr.UnknownValueError:
            pass
        except Exception as e:
            if sistema_ativo:
                print(f"[!] Erro: {e}")

thread_cerebro = threading.Thread(target=cerebro_jarvis)
thread_cerebro.start()

cap = cv2.VideoCapture(0)

print("="*50)
print("SISTEMA MULTIMODAL - PROTEÇÃO DE COTA ATIVA")
print("="*50)

while True:
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    frame_atual = frame.copy()

    cv2.putText(frame, "STATUS: AGUARDANDO WAKE WORD...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Olho do Jarvis", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        sistema_ativo = False
        break

cap.release()
cv2.destroyAllWindows()

subprocess.run(
    ["pkill", "-x", "afplay"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    check=False,
)
if os.path.exists("resposta.mp3"):
    os.remove("resposta.mp3")

thread_cerebro.join()
print("\nSistema encerrado com segurança.")
