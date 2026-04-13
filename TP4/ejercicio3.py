import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

DIRECCION_IMAGENES = "TP4_imagenes"
ESCALA_M_PX = 4.13e-6   # metros/pixel
FPS = 20538
DENSIDAD= 7380  # kg/m^3

# Funciones
def procesar_imagen(path_img):
    img = cv2.imread(path_img)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(thresh, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contorno = max(contours, key=cv2.contourArea)
    y_max = np.max(contorno[:, 0, 1])
    contorno[:, 0, 1] = y_max - contorno[:, 0, 1]  # ajustar base en y=0
    return contorno[:, 0, :]

def separar_lados(contorno):
    x_coords = contorno[:, 0]
    cx = (np.min(x_coords) + np.max(x_coords)) / 2
    izquierda = contorno[contorno[:, 0] <= cx]
    derecha = contorno[contorno[:, 0] >= cx]
    izquierda = izquierda[np.argsort(izquierda[:, 1])]
    derecha = derecha[np.argsort(derecha[:, 1])]
    return izquierda, derecha

def calcular_perimetro(puntos):
    return cv2.arcLength(puntos.reshape((-1,1,2)).astype(np.float32), True)

def factor_esparcimiento(contorno):
    y_base_max = np.min(contorno[:,1]) + 5
    base_points = contorno[contorno[:,1] <= y_base_max]
    if len(base_points) < 2:
        base_points = contorno
    diametro_base = (np.max(base_points[:,0]) - np.min(base_points[:,0])) * ESCALA_M_PX
    altura_max = np.max(contorno[:,1]) * ESCALA_M_PX
    return diametro_base / altura_max if altura_max != 0 else 0

def calcular_centroide(contorno):
    M = cv2.moments(contorno.reshape((-1,1,2)).astype(np.float32))
    if M['m00'] != 0:
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']
    else:
        cx, cy = 0, 0
    return np.array([cx, cy])

def altura_maxima(contorno):
    return np.max(contorno[:,1]) * ESCALA_M_PX

# Procesamiento
imagenes = sorted([f for f in os.listdir(DIRECCION_IMAGENES) if f.lower().endswith(".jpg")])

perimetro_izq = []
perimetro_der = []
factor_Sf = []
centros = []
alturas = []

for fname in imagenes:
    contorno = procesar_imagen(os.path.join(DIRECCION_IMAGENES, fname))
    if contorno is None:
        continue

    izquierda, derecha = separar_lados(contorno)

    # Perímetros
    p_izq = calcular_perimetro(izquierda)
    p_der = calcular_perimetro(derecha)
    perimetro_izq.append(p_izq * ESCALA_M_PX)
    perimetro_der.append(p_der * ESCALA_M_PX)

    # Factor de esparcimiento
    Sf = factor_esparcimiento(contorno)
    factor_Sf.append(Sf)

    # Centroide
    centros.append(calcular_centroide(contorno))

    # Altura máxima
    alturas.append(altura_maxima(contorno))

perimetro_izq = np.array(perimetro_izq)
perimetro_der = np.array(perimetro_der)
factor_Sf = np.array(factor_Sf)
centros = np.array(centros)
alturas = np.array(alturas)

# Simetría relativa
asimetria_perimetro = np.abs(perimetro_izq - perimetro_der) / ((perimetro_izq + perimetro_der)/2)

# Velocidades por diferencia finita (en m/s)
velocidades = np.diff(centros, axis=0) * FPS * ESCALA_M_PX
velocidad_magnitud = np.linalg.norm(velocidades, axis=1)

# Volumen aproximado (cilindro base*altura como simplificación)
radio_base = ((np.max(centros[:,0]) - np.min(centros[:,0]))/2) * ESCALA_M_PX
volumenes = np.pi * radio_base**2 * alturas[:-1]

# Energía cinética por frame
energias_cineticas = 0.5 * DENSIDAD* volumenes * velocidad_magnitud**2

# Graficas todas juntas
tiempos_ms = np.arange(len(perimetro_izq)) / FPS * 1000

fig, axs = plt.subplots(2, 2, figsize=(14, 8))

# Energía cinética 
axs[0,0].plot(tiempos_ms[:-1], energias_cineticas, 'm-')
axs[0,0].set_xlabel("Tiempo [ms]")
axs[0,0].set_ylabel("Energía cinética [J]")
axs[0,0].set_title("Energía cinética de la gota vs tiempo")
axs[0,0].grid(True)

# Simetría del perímetro
axs[0,1].plot(tiempos_ms, asimetria_perimetro, 'b-')
axs[0,1].set_xlabel("Tiempo [ms]")
axs[0,1].set_ylabel("Asimetría relativa")
axs[0,1].set_title("Simetría del perímetro")
axs[0,1].grid(True)

# Factor de esparcimiento 
axs[1,0].plot(tiempos_ms, factor_Sf, 'r-')
axs[1,0].set_xlabel("Tiempo [ms]")
axs[1,0].set_ylabel("Sf (adimensional)")
axs[1,0].set_title("Factor de esparcimiento")
axs[1,0].grid(True)

# Perímetros izquierdo y derecho 
axs[1,1].plot(tiempos_ms, perimetro_izq*1e6, 'g-', label="Izquierdo (µm)")
axs[1,1].plot(tiempos_ms, perimetro_der*1e6, 'r--', label="Derecho (µm)")
axs[1,1].set_xlabel("Tiempo [ms]")
axs[1,1].set_ylabel("Perímetro [µm]")
axs[1,1].set_title("Perímetros izquierdo y derecho")
axs[1,1].grid(True)
axs[1,1].legend()

plt.tight_layout()
plt.show()
