import numpy as np
import cv2
import matplotlib.pyplot as plt

def calcular_psnr(img1, img2):
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))

def cargar_img(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se encontró la imagen: {path}")
    return img

def img_binaria(img, umbral=128):
    _, img_bin = cv2.threshold(img, umbral, 1, cv2.THRESH_BINARY)
    return img_bin

def ocultar_img_F(portadora, img_oculta_binaria, delta):
    if img_oculta_binaria.shape[0] > portadora.shape[0] or \
       img_oculta_binaria.shape[1] > portadora.shape[1]:
        raise ValueError("La imagen oculta es más grande que la portadora.")

    F_portadora = np.fft.fft2(portadora)
    real_F = np.real(F_portadora).copy()
    img_F = np.imag(F_portadora).copy()

    M, N = real_F.shape
    filas_oculta, columnas_oculta = img_oculta_binaria.shape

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

            a = real_F[x, y]
            b = img_F[x, y]

            signo_a = 1 if a >= 0 else -1
            signo_b = 1 if b >= 0 else -1

            q_a = abs(round(a / delta))
            if (q_a % 2 == 0 and bit == 1) or (q_a % 2 == 1 and bit == 0):
                q_a += 1
            a_mod = signo_a * q_a * delta

            q_b = abs(round(b / delta))
            if (q_b % 2 == 0 and bit == 1) or (q_b % 2 == 1 and bit == 0):
                q_b += 1
            b_mod = signo_b * q_b * delta

            real_F[x, y] = a_mod
            img_F[x, y] = b_mod

            xs = (M - x) % M
            ys = (N - y) % N
            real_F[xs, ys] = a_mod
            img_F[xs, ys] = -b_mod

    F_modificada = real_F + 1j * img_F
    img_mod_complejo = np.fft.ifft2(F_modificada)
    img_mod = np.real(img_mod_complejo)

    img_mod = cv2.normalize(img_mod, None, 0, 255, cv2.NORM_MINMAX)
    img_mod = np.uint8(img_mod)

    return img_mod

def recuperar_imagen_oculta(imagen_estego, forma_oculta, delta):
    F_estego = np.fft.fft2(imagen_estego)
    real_F = np.real(F_estego)

    M, N = real_F.shape
    filas_oculta, columnas_oculta = forma_oculta

    inicio_x = M // 2
    if inicio_x + filas_oculta > M:
        inicio_x = M - filas_oculta
    inicio_y = N // 2 - columnas_oculta // 2
    if inicio_y < 0:
        inicio_y = 0
    elif inicio_y + columnas_oculta > N:
        inicio_y = N - columnas_oculta

    img_rec_binaria = np.zeros((filas_oculta, columnas_oculta), dtype=np.uint8)

    for i in range(filas_oculta):
        for j in range(columnas_oculta):
            x = inicio_x + i
            y = inicio_y + j
            a = real_F[x, y]
            q_a = abs(round(a / delta))
            img_rec_binaria[i, j] = 255 if q_a % 2 == 1 else 0

    return img_rec_binaria

def mostrar_resultados(portadora, img_oculta_binaria, resultados, deltas):
    for idx, (estego, recuperada) in enumerate(resultados):
        delta = deltas[idx]

        # Mostrar resultados por separado
        plt.figure(figsize=(10, 3))

        plt.subplot(1, 3, 1)
        plt.imshow(portadora, cmap='gray')
        plt.title("Portadora")
        plt.axis('off')

        plt.subplot(1, 3, 2)
        plt.imshow(estego, cmap='gray')
        plt.title(f"Estego (δ={delta})")
        plt.axis('off')

        plt.subplot(1, 3, 3)
        plt.imshow(recuperada, cmap='gray', vmin=0, vmax=255)
        plt.title("Recuperada")
        plt.axis('off')

        plt.tight_layout()
        
        plt.savefig(f"resultados/Parte 3/Res_parte3_delta_{delta}.png")
        
        plt.show()

        cv2.imwrite(f"resultados/Parte 3/estego_delta{delta}.png", estego)
        cv2.imwrite(f"resultados/Parte 3/recuperada_delta{delta}.png", recuperada)

def main():
    try:
        portadora = cargar_img("datos/Foto.jpg")
        img_a_ocultar = cargar_img("datos/ImagenOculta.jpg")
        img_oculta_binaria = img_binaria(img_a_ocultar)

        deltas =  [-10000, -1000, -100, 1, 500, 1000, 10000]
        resultados = []
        psnr_values = []

        for delta in deltas:
            estego = ocultar_img_F(portadora, img_oculta_binaria, delta)
            recuperada = recuperar_imagen_oculta(estego, img_oculta_binaria.shape, delta)
            resultados.append((estego, recuperada))

            psnr = calcular_psnr(portadora, estego)
            psnr_values.append(psnr)
            print(f"Delta = {delta}, PSNR = {psnr:.2f} dB")

        mostrar_resultados(portadora, img_oculta_binaria * 255, resultados, deltas)

        plt.figure()
        plt.plot(deltas, psnr_values, marker='o')
        plt.title("PSNR vs. Delta")
        plt.xlabel("Delta (δ)")
        plt.ylabel("PSNR (dB)")
        plt.grid(True)
        plt.tight_layout()
        
        plt.savefig("resultados/Parte 3/psnr_vs_delta.png")
        
        plt.show()

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except ValueError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"Error Inesperado: {e}")

if __name__ == "__main__":
    main()
