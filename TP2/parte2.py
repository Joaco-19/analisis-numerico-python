import numpy as np
import cv2
import matplotlib.pyplot as plt

def cargar_img(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    return img

def img_binaria(img, umbral=128):
    _, img_bin = cv2.threshold(img, umbral, 1, cv2.THRESH_BINARY) 
    return img_bin

def ocultar_imagen_Fourier(portadora, img_oculta_binaria):
    if img_oculta_binaria.shape[0] > portadora.shape[0] or \
       img_oculta_binaria.shape[1] > portadora.shape[1]:
        raise ValueError("La imagen oculta es más grande que la portadora.")

    F_portadora = np.fft.fft2(portadora)
    real_F = np.real(F_portadora).copy()
    imag_F = np.imag(F_portadora).copy()

    M, N = real_F.shape
    filas_oculta, columnas_oculta = img_oculta_binaria.shape

    # Ajustar la imagen oculta para que no se salga de los límites de la matriz
    inicio_x = M // 2
    if inicio_x + filas_oculta > M:
        inicio_x = M - filas_oculta
    inicio_y = N // 2 - columnas_oculta // 2
    if inicio_y < 0:
        inicio_y = 0
    elif inicio_y + columnas_oculta > N:
        inicio_y = N - columnas_oculta

    for i in range(filas_oculta):
        for j in range(columnas_oculta):
            x = inicio_x + i
            y = inicio_y + j

            bit = img_oculta_binaria[i, j]

            magnitud_real_actual = abs(real_F[x, y])
            magnitud_imag_actual = abs(imag_F[x, y])

            if bit == 1:
                nueva_real = -magnitud_real_actual
                nueva_imag = -magnitud_imag_actual
            else:
                nueva_real = magnitud_real_actual
                nueva_imag = magnitud_imag_actual

            real_F[x, y] = nueva_real
            imag_F[x, y] = nueva_imag

            xs = (M - x) % M
            ys = (N - y) % N

            real_F[xs, ys] = nueva_real
            imag_F[xs, ys] = -nueva_imag

    F_modificada = real_F + 1j * imag_F
    img_mod_complejo = np.fft.ifft2(F_modificada)
    img_mod = np.real(img_mod_complejo)

    img_mod = cv2.normalize(img_mod, None, 0, 255, cv2.NORM_MINMAX)
    img_mod = np.uint8(img_mod)

    return img_mod # Devuelve la img ya modificada


def recuperar_imagen_oculta(imagen_estego, shape_oculta):
    F_estego = np.fft.fft2(imagen_estego)
    real_F_estego = np.real(F_estego)
    imag_F_estego = np.imag(F_estego)

    M_estego, N_estego = real_F_estego.shape
    filas_oculta, columnas_oculta = shape_oculta

    margen = 2
    inicio_x = M_estego // 2
    if inicio_x + filas_oculta + margen > M_estego:
        inicio_x = M_estego - filas_oculta - margen
    else:
        inicio_x += margen // 2

    inicio_y = N_estego // 2 - columnas_oculta // 2
    if inicio_y < margen:
        inicio_y = margen
    elif inicio_y + columnas_oculta + margen > N_estego:
        inicio_y = N_estego - columnas_oculta - margen
    else:
        inicio_y += margen // 2

    suma_real_imag = real_F_estego[inicio_x:inicio_x+filas_oculta, inicio_y:inicio_y+columnas_oculta] + \
                    imag_F_estego[inicio_x:inicio_x+filas_oculta, inicio_y:inicio_y+columnas_oculta]

    max_val = np.max(np.abs(suma_real_imag))
    if max_val == 0:
        max_val = 1e-6
    suma_norm = suma_real_imag / max_val

    epsilon = 0.2 * np.std(suma_norm)

    imagen_recuperada_bin = np.zeros((filas_oculta, columnas_oculta), dtype=np.uint8)

    for i in range(filas_oculta):
        for j in range(columnas_oculta):
            val_real = real_F_estego[inicio_x + i, inicio_y + j]
            val_imag = imag_F_estego[inicio_x + i, inicio_y + j]

            if val_real < -epsilon:
                imagen_recuperada_bin[i, j] = 1
            else:
                imagen_recuperada_bin[i, j] = 0

    return imagen_recuperada_bin * 255



def mostrar_imagenes(original, oculta, estego, recuperada):
    plt.figure(figsize=(12,8))
    plt.subplot(2,2,1)
    plt.title("Imagen Original")
    plt.imshow(original, cmap='gray')
    plt.axis('off')

    plt.subplot(2,2,2)
    plt.title("Imagen Oculta (Binaria)") # Ya está en 0 o 255 si viene de recuperar_imagen_oculta
    plt.imshow(oculta, cmap='gray', vmin=0, vmax=255)
    plt.axis('off')

    plt.subplot(2,2,3)
    plt.title("Imagen Esteganográfica")
    plt.imshow(estego, cmap='gray')
    plt.axis('off')

    plt.subplot(2,2,4)
    plt.title("Imagen Recuperada")
    plt.imshow(recuperada, cmap='gray', vmin=0, vmax=255)
    plt.axis('off')

    plt.tight_layout()
    
    plt.savefig("resultados/Parte 2/Resultados_parte2.png")
    
    plt.show()

def main():
    try:
        portadora = cargar_img("datos/Foto.jpg")
        img_oculta_original = cargar_img("datos/ImagenOculta.jpg")

        img_oculta_binaria = img_binaria(img_oculta_original)

        imagen_estego = ocultar_imagen_Fourier(portadora, img_oculta_binaria)

        imagen_recuperada_bin_visual = recuperar_imagen_oculta(imagen_estego, img_oculta_binaria.shape)

        mostrar_imagenes(portadora, img_oculta_binaria * 255, imagen_estego, imagen_recuperada_bin_visual)

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Error Inesperado: {e}")

if __name__ == "__main__":
    main()
