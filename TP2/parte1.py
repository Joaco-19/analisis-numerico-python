from PIL import Image
import numpy as np


def texto_a_bits(texto):
    texto += '&'  # símbolo de fin de mensaje
    return ''.join(f'{ord(c):08b}' for c in texto)

def bits_a_texto(bits):
    chars = [bits[i:i+8] for i in range(0, len(bits), 8)]
    texto = ''
    for b in chars:
        c = chr(int(b, 2))
        if c == '&':
            break
        texto += c
    return texto

# -------------------- CODIFICADOR LSB --------------------

# Cargar imagen 
imagen_original = np.array(Image.open("datos/Foto.jpg").convert('L'))

# Mensaje a ocultar
mensaje = "'La pelota no se mancha' Diego Armando Maradona - 2001"

mensaje_binario = texto_a_bits(mensaje)

# Verificacion de longitud de msg
if len(mensaje_binario) > imagen_original.size:
    raise ValueError("El mensaje es demasiado largo para la imagen.")

imagen_estego = imagen_original.copy().flatten()

for i, bit in enumerate(mensaje_binario):
    imagen_estego[i] = (imagen_estego[i] & 0xFE) | int(bit)

imagen_estego = imagen_estego.reshape(imagen_original.shape).astype(np.uint8)


Image.fromarray(imagen_estego).save("resultados/Parte 1/Estego_parte1.png")

# Decodificador
imagen_cargada = np.array(Image.open("resultados/Parte 1/Estego_parte1.png").convert('L')).flatten()
bits_extraidos = ''.join(str(pixel & 1) for pixel in imagen_cargada)
mensaje_recuperado = bits_a_texto(bits_extraidos)

print("Mensaje original:", mensaje)
print("Mensaje recuperado:", mensaje_recuperado)

import matplotlib.pyplot as plt
plt.figure(figsize=(8,4))

plt.subplot(1,2,1)
plt.imshow(imagen_original, cmap='gray')
plt.title("Imagen Original")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(imagen_estego, cmap='gray')
plt.title("Imagen Estego (LSB)")
plt.axis('off')

plt.tight_layout()
plt.show()