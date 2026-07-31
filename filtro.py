import cv2
import numpy as np

# =========================================================================
# 0. CARREGANDO A IMAGEM
# =========================================================================
# Substitua 'sua_imagem.jpg' pelo nome exato do seu arquivo na pasta
caminho_imagem = 'img_teste.png'
img = cv2.imread(caminho_imagem)

# Verificação de segurança: checa se a imagem foi encontrada
if img is None:
    print(f"Erro: Não foi possível carregar '{caminho_imagem}'.")
    print("Verifique se o nome está correto e se o arquivo está na mesma pasta do script.")
    exit()

# DICA: Se a sua imagem for muito grande (ex: foto de celular),
# descomente a linha abaixo para reduzi-la e caber no monitor:
# img = cv2.resize(img, (800, 600))


# =========================================================================
# 1. FILTRAGEM ESPACIAL: Suavização para reduzir ruído
# =========================================================================
img_suavizada = cv2.GaussianBlur(img, (11, 11), 0)


# =========================================================================
# 2. MODELOS DE CORES: Conversão para HSV
# =========================================================================
hsv = cv2.cvtColor(img_suavizada, cv2.COLOR_BGR2HSV)


# =========================================================================
# 3. PROCESSAMENTO DE COR: Fatiamento (Slicing) do Vermelho
# =========================================================================
# O vermelho está nos dois extremos do cilindro HSV (0-10 e 170-179)

# Faixa 1: Tons avermelhados/alaranjados
vermelho_baixo1 = np.array([0, 120, 70])
vermelho_alto1 = np.array([10, 255, 255])
mascara1 = cv2.inRange(hsv, vermelho_baixo1, vermelho_alto1)

# Faixa 2: Tons avermelhados/rosados
vermelho_baixo2 = np.array([170, 120, 70])
vermelho_alto2 = np.array([180, 255, 255])
mascara2 = cv2.inRange(hsv, vermelho_baixo2, vermelho_alto2)

# Junta as duas partes
mascara_vermelha = mascara1 + mascara2

# Operações Morfológicas (Limpa sujeiras de fundo e preenche buracos no objeto)
mascara_vermelha = cv2.erode(mascara_vermelha, None, iterations=2)
mascara_vermelha = cv2.dilate(mascara_vermelha, None, iterations=2)


# =========================================================================
# 4. ENCONTRANDO E DESENHANDO OS OBJETOS (Visualização)
# =========================================================================
# Cria uma cópia para não desenharmos por cima da imagem original
img_resultado = img.copy()

contornos, _ = cv2.findContours(mascara_vermelha.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if len(contornos) > 0:
    for contorno in contornos:
        area = cv2.contourArea(contorno)

        # Filtra por área: só desenha se o objeto for grande o suficiente (> 500 pixels)
        # Isso ignora pequenos pontos vermelhos perdidos no fundo
        if area > 500:
            # Desenha a linha do contorno ao redor do objeto (Cor Verde: B=0, G=255, R=0)
            cv2.drawContours(img_resultado, [contorno], -1, (0, 255, 0), 2)


# =========================================================================
# 5. EXIBIÇÃO
# =========================================================================
# Mostra as três etapas do processo para você comparar
cv2.imshow("1. Imagem Original", img)
cv2.imshow("2. Mascara Binaria (Como a maquina enxerga)", mascara_vermelha)
cv2.imshow("3. Resultado Final", img_resultado)

print("Imagens processadas com sucesso! Pressione qualquer tecla nas janelas para fechar.")

# Aguarda infinitamente até você pressionar uma tecla
cv2.waitKey(0)

# Limpa a memória e fecha as janelas
cv2.destroyAllWindows()
cv2.waitKey(1)
