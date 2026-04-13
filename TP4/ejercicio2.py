import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline

fps = 20538

# Cargo contornos desde archivo .npz
datos = np.load("contornos_centros_y0.npz", allow_pickle=True)
contornos_ajustados = [c for c in datos["contornos_y0"]]

# Funciones
def separar_lados(contorno):
    x_coords = contorno[:,0]
    cx = (np.min(x_coords) + np.max(x_coords)) / 2
    izquierda = contorno[contorno[:,0] <= cx]
    derecha = contorno[contorno[:,0] >= cx]
    izquierda = izquierda[np.argsort(izquierda[:,1])]
    derecha = derecha[np.argsort(derecha[:,1])]
    return izquierda, derecha

def ajuste_polinomial(y, x, grado):
    coefs = np.polyfit(y, x, grado)
    return np.poly1d(coefs)

# ---------- CORRECCIÓN CLAVE ----------
def calcular_angulo_contacto(p_func, y0, lado="izq"):
    """
    p_func: puede ser np.poly1d (x(y)) o UnivariateSpline ajustada x(y)
    y0: coordenada y donde evaluar (base)
    lado: "izq" o "der"
    Retorna theta en grados en [0,180]. Luego las gráficas fijan 90..180.
    """
    # obtener dx/dy en y0
    if isinstance(p_func, np.poly1d):
        dx_dy = np.polyder(p_func)(y0)
    else:
        # UnivariateSpline.derivatives(y0) devuelve lista [f(y0), f'(y0), ...]
        dx_dy = p_func.derivatives(y0)[1]

    # calculo robusto del ángulo de la tangente: phi = atan2(1, dx/dy)
    # (evita división explícita por cero y preserva cuadrante)
    phi = np.degrees(np.arctan2(1.0, dx_dy))

    # normalizar phi a 0..180
    if phi < 0:
        phi += 180.0
    if phi > 180.0:
        phi = 360.0 - phi

    # convertir según lado: izquierda = phi, derecha = 180 - phi
    if lado == "izq":
        theta = phi
    else:
        theta = 180.0 - phi

    # asegurar rango físico
    theta = float(np.clip(theta, 0.0, 180.0))
    return theta
# --------------------------------------

def obtener_punto_base(contorno):
    y0 = 0
    base_points = contorno[np.isclose(contorno[:,1], y0, atol=2)]
    if base_points.size == 0:
        min_y = np.min(contorno[:,1])
        base_points = contorno[contorno[:,1] == min_y]
    base_izq = base_der = None
    if base_points.size > 0:
        base_izq = base_points[np.argmin(base_points[:,0])]
        base_der = base_points[np.argmax(base_points[:,0])]
    return base_izq, base_der

def media_movil(arr, ventana=5):
    if len(arr) < ventana:
        return np.array(arr)
    return np.convolve(arr, np.ones(ventana)/ventana, mode='same')

# Ajustes
grado_polinomio = 2
tipos_splines = [
    ("Spline k=1 s=5", lambda y,x: UnivariateSpline(y, x, k=1, s=5)),
    ("Spline k=2 s=5", lambda y,x: UnivariateSpline(y, x, k=2, s=5)),
    ("Spline k=3 s=5", lambda y,x: UnivariateSpline(y, x, k=3, s=5)),
]

# Preparo arrays
tiempos = []
angulos_poly_izq, angulos_poly_der = [], []
angulos_splines_izq = {nombre: [] for nombre,_ in tipos_splines}
angulos_splines_der = {nombre: [] for nombre,_ in tipos_splines}

# Procesamiento
for i, contorno in enumerate(contornos_ajustados):
    izquierda, derecha = separar_lados(contorno)
    base_izq, base_der = obtener_punto_base(contorno)
    if base_izq is None or base_der is None:
        continue

    rango_altura = 20
    izq_cercanos = izquierda[izquierda[:,1] <= rango_altura]
    der_cercanos = derecha[derecha[:,1] <= rango_altura]
    if len(izq_cercanos) < 2 or len(der_cercanos) < 2:
        continue

    # Polinomios
    p_izq_poly = ajuste_polinomial(izq_cercanos[:,1], izq_cercanos[:,0], grado_polinomio)
    p_der_poly = ajuste_polinomial(der_cercanos[:,1], der_cercanos[:,0], grado_polinomio)
    ang_poly_izq = calcular_angulo_contacto(p_izq_poly, base_izq[1], lado="izq")
    ang_poly_der = calcular_angulo_contacto(p_der_poly, base_der[1], lado="der")
    angulos_poly_izq.append(ang_poly_izq)
    angulos_poly_der.append(ang_poly_der)
    tiempos.append(i / fps)

    # Splines
    for nombre, spline_constructor in tipos_splines:
        y_izq_sorted, ind_izq = np.unique(izq_cercanos[:,1], return_index=True)
        x_izq_sorted = izq_cercanos[:,0][ind_izq]
        y_der_sorted, ind_der = np.unique(der_cercanos[:,1], return_index=True)
        x_der_sorted = der_cercanos[:,0][ind_der]

        sp_izq = spline_constructor(y_izq_sorted, x_izq_sorted)
        sp_der = spline_constructor(y_der_sorted, x_der_sorted)
        ang_spline_izq = calcular_angulo_contacto(sp_izq, base_izq[1], lado="izq")
        ang_spline_der = calcular_angulo_contacto(sp_der, base_der[1], lado="der")

        angulos_splines_izq[nombre].append(ang_spline_izq)
        angulos_splines_der[nombre].append(ang_spline_der)

# Suavizado
ang_poly_izq_s = media_movil(angulos_poly_izq, ventana=5)
ang_poly_der_s = media_movil(angulos_poly_der, ventana=5)
ang_splines_izq_s = {k: media_movil(v, ventana=5) for k,v in angulos_splines_izq.items()}
ang_splines_der_s = {k: media_movil(v, ventana=5) for k,v in angulos_splines_der.items()}

# Gráficos
fig, axes = plt.subplots(2,2, figsize=(14,10), sharex=True, sharey=True)
axes = axes.ravel()
t_ms = np.array(tiempos) * 1000

# Polinomio
axes[0].plot(t_ms, ang_poly_izq_s, 'r-', label='Izquierda')
axes[0].plot(t_ms, ang_poly_der_s, 'b--', label='Derecha')
axes[0].set_title("Polinomio grado 2")
axes[0].set_ylabel("Ángulo de contacto [°]")
axes[0].grid(True)
axes[0].legend()

# Splines
for idx, (nombre, _) in enumerate(tipos_splines, start=1):
    axes[idx].plot(t_ms, ang_splines_izq_s[nombre], 'r-', label='Izquierda')
    axes[idx].plot(t_ms, ang_splines_der_s[nombre], 'b--', label='Derecha')
    axes[idx].set_title(nombre)
    axes[idx].set_ylabel("Ángulo de contacto [°]")
    axes[idx].grid(True)
    axes[idx].legend()

for ax in axes[2:]:
    ax.set_xlabel("Tiempo [ms]")

# Forzamos el mismo eje Y y que muestre la banda hidrofóbica
for ax in axes:
    ax.set_ylim(90, 180)

plt.suptitle("Ángulos de contacto (hidrofóbica, 90°–180°)")
plt.tight_layout(rect=[0,0,1,0.96])
plt.show()
