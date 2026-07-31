import cv2
import numpy as np

# 1. Carregar a imagem em escala de cinza (modo padrão para processamento de intensidade)
# Substitua pelo caminho real da imagem no seu macOS
caminho_imagem = 'img.png'
img = cv2.imread(caminho_imagem, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Erro: Imagem não encontrada. Verifique o caminho e a extensão do arquivo.")
    exit()

# Variável que vai receber o resultado da transformação
img_processada = None

# ==============================================================================
# todo:SEÇÃO DE TRANSFORMAÇÕES DE INTENSIDADE
# !Descomente apenas o bloco da transformação que você deseja testar.
# ==============================================================================

# todo:---> OPÇÃO 1: Transformação Identidade (Sem alteração)
#img_processada = img.copy()


# todo: ---> OPÇÃO 2: Negativo da Imagem
# !Útil para realçar detalhes brancos em fundos muito escuros.
# ?Fórmula: s = 255 - r
#img_processada = 255 - img


# todo:---> OPÇÃO 3: Transformação Logarítmica
# !Expande detalhes em áreas escuras. Ideal para imagens subexpostas.
# ?Fórmula: s = c * log(1 + r)
# !Encontra o pixel mais claro para calcular a constante 'c' de normalização
#c_log = 255 / np.log(1 + np.max(img))
# c_log = 255 / np.log(1 + np.max(img)) # <-- Comente a linha original

# Teste 1: Um multiplicador muito alto (ex: 60)
c_log = 80.0

img_float = img.astype(np.float32)
img_log_calculada = c_log * np.log(1 + img_float)

# Como forçamos o valor, alguns pixels vão passar de 255.
# Precisamos "cortar" esses excessos usando np.clip antes de converter.
img_log_calculada = np.clip(img_log_calculada, 0, 255)
img_processada = np.array(img_log_calculada, dtype=np.uint8)
# !Converte para float32 para não perder os decimais durante o logaritmo
img_float = img.astype(np.float32)
# !Aplica a fórmula e converte de volta para o formato de imagem (uint8)
img_log_calculada = c_log * np.log(1 + img_float)
img_processada = np.array(img_log_calculada, dtype=np.uint8)
"""

# todo:---> OPÇÃO 4: Transformação de Potência (Correção Gama)
# !Controla o brilho não-linear. Gama < 1 clareia, Gama > 1 escurece a imagem.
# ? Fórmula: s = c * r^gama (Aqui, c é simplificado ao normalizar a imagem para o intervalo 0 a 1)

gama = 3  #! Altere este valor para testar (ex: 0.4, 1.5, 2.5)
# !Normaliza os pixels para o intervalo [0, 1] antes de aplicar a potência
img_normalizada = img.astype(np.float32) / 255.0
# !Aplica a potência e reescala de volta para [0, 255]
img_gama_calculada = 255.0 * (img_normalizada ** gama)
img_processada = np.array(img_gama_calculada, dtype=np.uint8)
"""

if img_processada is not None:
    # Exibe a imagem original e a processada em janelas separadas
    cv2.imshow('Imagem Original', img)
    cv2.imshow('Imagem Processada', img_processada)

    # Aguarda o usuário pressionar a tecla '0' (zero) ou 'ESC' para fechar as janelas
    print("Pressione '0' ou 'ESC' na janela da imagem para encerrar.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Prevenção extra para garantir que as janelas fechem corretamente
    cv2.waitKey(1)
else:
    print("Nenhuma transformação foi selecionada. Descomente uma das opções no código.")
