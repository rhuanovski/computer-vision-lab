# Computer Vision Lab

Coleção de experimentos acadêmicos em visão computacional desenvolvidos para
explorar processamento de imagens, câmera em tempo real, reconhecimento de
gestos e detecção de objetos.

> Academic computer-vision playground built with Python, OpenCV, MediaPipe and
> YOLO. The repository records experiments and learning progress rather than a
> finished product.

![Imagem de teste com formas geométricas](img_teste.png)

## Experimentos

| Arquivo | O que explora |
| --- | --- |
| `transform.py` | Transformações de intensidade, negativo, log e correção gama |
| `filtro.py` e `grupo3.py` | Filtros espaciais, ruído e operações em imagens |
| `detector_bordas.py` | Detecção de bordas da webcam com Canny |
| `yolo.py` | Detecção de objetos em tempo real com YOLOv8 |
| `desenho_com_mao.py` | Quadro branco controlado por polegar e indicador |
| `gestos.py` | Reconhecimento e calibração de gestos com MediaPipe |
| `face_track.py` | Rastreamento facial e análise geométrica de landmarks |
| `eye_tracking.py` | Experimentos de rastreamento do olhar |
| `jarvis.py` | Assistente multimodal experimental com voz, YOLO e Gemini |

## Tecnologias

- Python 3.11+
- OpenCV e NumPy
- MediaPipe Tasks
- Ultralytics YOLOv8
- Google Gemini, apenas no experimento `jarvis.py`

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python detector_bordas.py
```

A maioria dos experimentos usa a câmera. Pressione `q` na janela do OpenCV
para encerrar. Os modelos MediaPipe e YOLO são baixados na primeira execução e
ficam ignorados pelo Git.

Para o assistente multimodal:

```bash
cp .env.example .env
# preencha GOOGLE_API_KEY no arquivo .env
python jarvis.py
```

No macOS, o reconhecimento de voz pode exigir PortAudio:

```bash
brew install portaudio
pip install pyaudio
```

## Observações

- `hand_properties.json` contém a calibração local da mão e não é versionado.
- Nenhuma chave de API faz parte do repositório.
- Alguns scripts são exercícios independentes e podem repetir conceitos.
- O código foi mantido próximo ao formato acadêmico original para mostrar a
  evolução dos experimentos.

## Autor

Rhuan Carlos Vieira Feitoza — projeto acadêmico de Ciência da Computação.

## Licença

Distribuído sob a licença MIT. Consulte [LICENSE](LICENSE).
