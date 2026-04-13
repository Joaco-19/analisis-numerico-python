import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

DIRECCION_IMAGENES = "TP4_imagenes"
FPS = 20538
ESCALA_M_PX = 4.13e-6   # m/px
ESCALA_UM_PX = ESCALA_M_PX * 1e6  #µm/px
CANT_FRAMES_REFLEJO = 11   # para usar reflejo en frames 0..10
Y_REF = 130             

IMAGENES_SALIDA = "img_con_contornos"
os.makedirs(IMAGENES_SALIDA, exist_ok=True)

# Funciones
def segmentar(gray): #Umbralización Otsu + bordes Canny.
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    edges = cv2.Canny(thr, 50, 150)
    return thr, edges

def mayor_contorno(edges):
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)

def centroide(contorno_xy_img):
    M = cv2.moments(contorno_xy_img.reshape(-1,1,2).astype(np.float32))
    if M["m00"] == 0:
        return None
    cx = M["m10"]/M["m00"]
    cy = M["m01"]/M["m00"]
    return float(cx), float(cy)

def espejar_y(y, y_ref): #reflejo respecto a la recta y=y_ref
    return 2*y_ref - y

def Coordenadas_y0(contorno_xy_img, y_ref):#Convierte (x, y_img) -> (x, y0) con y0 = y_ref - y_img (arriba positivo). 
    out = contorno_xy_img.copy().astype(np.float32)
    out[:,1] = y_ref - out[:,1]
    return out

def from_y0_to_img(contorno_xy0, y_ref): #Convierte (x, y0) -> (x, y_img) con y_img = y_ref - y0.
    out = contorno_xy0.copy().astype(np.float32)
    out[:,1] = y_ref - out[:,1]
    return out

# Procesamiento
imagenes = sorted([f for f in os.listdir(DIRECCION_IMAGENES) if f.lower().endswith(".jpg")])

contornos_y0 = []   # lista de arrays (N_i x 2) en coords y0
centros_y0 = []     # lista de (cx, cy0)
fuente = []         # "reflejo" o "superior"
frames = []         # índices de frame

frame_contacto_debug = None

for i, fname in enumerate(imagenes):
    path = os.path.join(DIRECCION_IMAGENES, fname)
    img_full = cv2.imread(path)
    if img_full is None:
        continue

    gray_full = cv2.cvtColor(img_full, cv2.COLOR_BGR2GRAY)
    h, w = gray_full.shape

    usar_reflejo = (i < CANT_FRAMES_REFLEJO)

    if usar_reflejo:
        roi = gray_full[Y_REF:min(h, Y_REF + (h - Y_REF)), :]
        y_offset = Y_REF
    else:
        roi = gray_full[0:Y_REF, :]
        y_offset = 0

    thr, edges = segmentar(roi)
    cnt = mayor_contorno(edges)
    if cnt is None:
        continue

    cnt_img = cnt.reshape(-1,2).astype(np.float32)
    cnt_img[:,1] += y_offset

    if usar_reflejo:
        cnt_img[:,1] = espejar_y(cnt_img[:,1], Y_REF)
        fuente.append("reflejo")
    else:
        fuente.append("superior")

    c = centroide(cnt_img)
    if c is None:
        continue
    cx_img, cy_img = c

    cnt_y0 = Coordenadas_y0(cnt_img, Y_REF)
    cy0 = Y_REF - cy_img
    if cy0 < 0:
        cy0 = 0.0

    contornos_y0.append(cnt_y0)
    centros_y0.append((cx_img, cy0))
    frames.append(i)

    dbg = img_full.copy()
    cv2.line(dbg, (0, Y_REF), (w-1, Y_REF), (0,0,255), 1)
    cnt_img_to_draw = from_y0_to_img(cnt_y0, Y_REF).astype(np.int32)
    cv2.drawContours(dbg, [cnt_img_to_draw.reshape(-1,1,2)], -1, (0,255,0), 1)
    cv2.circle(dbg, (int(round(cx_img)), int(round(cy_img))), 3, (255,0,0), -1)
    cv2.imwrite(os.path.join(IMAGENES_SALIDA, f"contorno_{i:03d}_{fuente[-1]}.png"), dbg)

    if frame_contacto_debug is None:
        if np.min(cnt_y0[:,1]) <= 1.5:
            thr_full, edges_full = segmentar(gray_full)
            frame_contacto_debug = (img_full.copy(), thr_full, edges_full)

# Almacenamiento
contornos_y0 = np.array(contornos_y0, dtype=object)
centros_y0 = np.array(centros_y0, dtype=float)
frames = np.array(frames, dtype=int)
fuente = np.array(fuente, dtype=object)

np.savez(
    "contornos_centros_y0.npz",
    contornos_y0=contornos_y0,
    centros_y0=centros_y0,
    frames=frames,
    fuente=fuente,
    y_ref=np.array([Y_REF], dtype=int),
)
print(f"Guardados {len(contornos_y0)} frames en contornos_centros_y0.npz (y_ref={Y_REF}px).")
"""
# Gráfico: Distancia vs tiempo 
if len(centros_y0) > 0:
    frames = np.array(frames)
    tiempo_s = frames / FPS
    dist_px = centros_y0[:,1]
    dist_um = dist_px * ESCALA_UM_PX

    plt.figure(figsize=(7.5,5.5))
    plt.plot(tiempo_s, dist_um, 'o-', ms=4, label="Centro de la gota")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Altura centro de la gota (µm)")
    plt.title("Trayectoria vertical del centro de la gota")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

# Imagen comparativa
if frame_contacto_debug is not None:
    img_c, thr_c, edges_c = frame_contacto_debug
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1); plt.imshow(cv2.cvtColor(img_c, cv2.COLOR_BGR2RGB)); plt.title("Original"); plt.axis("off")
    plt.subplot(1,3,2); plt.imshow(thr_c, cmap="gray"); plt.title("Umbralizada (Otsu)"); plt.axis("off")
    plt.subplot(1,3,3); plt.imshow(edges_c, cmap="gray"); plt.title("Bordes (Canny)"); plt.axis("off")
    plt.suptitle("Frame de contacto (primer toque con el sustrato)")
    plt.tight_layout()
    plt.show()
else:
    print("No se detectó un frame de contacto (ningún contorno tocó y0≈0 px).")
"""