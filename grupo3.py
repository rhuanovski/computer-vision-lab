import cv2
import numpy as np

# 1. Carregar a imagem de teste
# Substitua pelo caminho de uma imagem sua. Dica: use uma imagem com bordas bem nítidas e coloridas.
caminho_imagem = 'img_teste.png'
img_original = cv2.imread(caminho_imagem)

if img_original is None:
    # Se não achar a imagem, cria uma imagem sintética para não dar erro
    print("Imagem não encontrada. Criando uma imagem sintética para o teste...")
    img_original = np.zeros((400, 400, 3), dtype=np.uint8)
    cv2.rectangle(img_original, (50, 50), (200, 350), (0, 0, 255), -1)   # Retângulo Vermelho
    cv2.circle(img_original, (250, 200), 80, (255, 0, 0), -1)            # Círculo Azul
    # Adicionando um ruído artificial para simular o problema do slide
    ruido = np.random.randint(0, 50, (400, 400, 3), dtype=np.uint8)
    img_original = cv2.add(img_original, ruido)

# Tamanho do filtro (kernel). Um kernel grande (ex: 15x15) deixa o "erro" mais visível.
tamanho_filtro = (25, 25)

# =================================================================================
# ABORDAGEM 1: PROCESSAR CANAIS SEPARADAMENTE (RGB)
# O que pode dar errado? -> Surgimento de "Cores Falsas" nas bordas.
# =================================================================================

# O OpenCV já faz a filtragem separada por canal automaticamente se você passar a imagem RGB (BGR) direto.
# Mas para fins didáticos, vamos separar (split) e processar um por um:
b, g, r = cv2.split(img_original)

# Aplica o filtro de desfoque (Blur) em cada canal isoladamente
b_filtrado = cv2.blur(b, tamanho_filtro)
g_filtrado = cv2.blur(g, tamanho_filtro)
r_filtrado = cv2.blur(r, tamanho_filtro)

# Junta (merge) os canais processados de volta
img_filtrada_separada = cv2.merge([b_filtrado, g_filtrado, r_filtrado])


# =================================================================================
# ABORDAGEM 2: PROCESSAR EM CONJUNTO / SEPARANDO A ILUMINAÇÃO (HSV)
# Solução correta para evitar distorção na matriz de cores.
# =================================================================================

# Converte de RGB(BGR) para HSV (Matiz, Saturação, Valor/Brilho)
img_hsv = cv2.cvtColor(img_original, cv2.COLOR_BGR2HSV)

# Separa os canais do HSV
h, s, v = cv2.split(img_hsv)

# APLICA A FILTRAGEM APENAS NO CANAL V (Brilho/Intensidade)!
# Nós não mexemos no H (Cor pura) nem no S (Saturação).
v_filtrado = cv2.blur(v, tamanho_filtro)

# Junta os canais novamente (agora com o V suavizado)
img_hsv_filtrada = cv2.merge([h, s, v_filtrado])

# Converte de volta para BGR para podermos exibir na tela
img_filtrada_conjunto = cv2.cvtColor(img_hsv_filtrada, cv2.COLOR_HSV2BGR)

cv2.imshow('1. Original (Com Ruido)', img_original)
cv2.imshow('2. Filtrada Separadamente (RGB)', img_filtrada_separada)
cv2.imshow('3. Filtrada Conjunto (HSV - Somente V)', img_filtrada_conjunto)

print("Preste atenção nas BORDAS dos objetos coloridos nas janelas 2 e 3.")
cv2.waitKey(0)
cv2.destroyAllWindows()
cv2.waitKey(1)
