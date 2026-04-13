import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from scipy.integrate import simpson, trapezoid

# Datos del ejercicio1
try:
    datos = np.load("contornos_centros_y0.npz", allow_pickle=True)
    contornos = datos["contornos_y0"]
    fps = 20538
    print(f"Cargados {len(contornos)} contornos desde 'contornos_centros_y0.npz'.")
except FileNotFoundError:
    print("Error: El archivo 'contornos_centros_y0.npz' no fue encontrado.")
    exit()

# Funciones adaptadas del ejercicio2.py del anterior tp
def separar_lados(contorno):
    # Divide el contorno en sus mitades izquierda y derecha.
    coord_en_x = contorno[:, 0]
    cx = (np.min(coord_en_x) + np.max(coord_en_x)) / 2
    izquierda = contorno[contorno[:, 0] <= cx]
    derecha = contorno[contorno[:, 0] >= cx]
    izquierda = izquierda[np.argsort(izquierda[:, 1])]
    derecha = derecha[np.argsort(derecha[:, 1])]
    return izquierda, derecha

def ajustar_polinomio(y, x, grado=2):
    # Ajusta un polinomio x(y) de grado 2 (mínimos cuadrados).
    coefs = np.polyfit(y, x, grado)
    return np.poly1d(coefs)

def ajustar_spline(y, x, k=3, s=50):
    # Ajusta un spline cúbico x(y).
    y_unicos, indices = np.unique(y, return_index=True)
    x_unicos = x[indices]
    return UnivariateSpline(y_unicos, x_unicos, k=k, s=s)

# Implementamos los Metodos
def calcular_volumen_y_area(perfil_func, y_min, y_max, n_puntos=5):
    # Calcula el volumen y el área de superficie usando la regla del trapecio y de Simpson.
    y = np.linspace(y_min, y_max, n_puntos)
    x = perfil_func(y)
    
    if isinstance(perfil_func, np.poly1d):
        derivada_x = perfil_func.deriv()
        dx_dy = derivada_x(y)
    else: # Es un spline
        dx_dy = perfil_func.derivative(n=1)(y)
        
    integrando_volumen = np.pi * x**2
    integrando_area = 2 * np.pi * x * np.sqrt(1 + dx_dy**2)
    
    resultados = {
        "volumen_trapecio": trapezoid(integrando_volumen, y),
        "volumen_simpson": simpson(integrando_volumen, y),
        "area_trapecio": trapezoid(integrando_area, y),
        "area_simpson": simpson(integrando_area, y)
    }
    return resultados


resultados_frames = []
for i, contorno in enumerate(contornos):
    if len(contorno) < 10:
        continue
    _, derecha = separar_lados(contorno)
    y_data = derecha[:, 1]
    x_data = derecha[:, 0]
    if len(y_data) < 5:
        continue
    y_min, y_max = np.min(y_data), np.max(y_data)
    p_poly = ajustar_polinomio(y_data, x_data)
    res_poly = calcular_volumen_y_area(p_poly, y_min, y_max)
    p_spline = ajustar_spline(y_data, x_data)
    res_spline = calcular_volumen_y_area(p_spline, y_min, y_max)
    resultados_frames.append({
        "frame": i,
        "poly": res_poly,
        "spline": res_spline
    })
print(f"Procesados {len(resultados_frames)} frames para cálculo de volumen y área.")


tiempos_ms = np.array([r["frame"] for r in resultados_frames]) / fps * 1000
escala_m_px = 4.13e-6
escala_vol_px3_a_uL = (escala_m_px**3) * 1e9
escala_area_px2_a_mm2 = (escala_m_px**2) * 1e6
vol_poly_trap = np.array([r["poly"]["volumen_trapecio"] for r in resultados_frames]) * escala_vol_px3_a_uL
vol_poly_simp = np.array([r["poly"]["volumen_simpson"] for r in resultados_frames]) * escala_vol_px3_a_uL
vol_spline_trap = np.array([r["spline"]["volumen_trapecio"] for r in resultados_frames]) * escala_vol_px3_a_uL
vol_spline_simp = np.array([r["spline"]["volumen_simpson"] for r in resultados_frames]) * escala_vol_px3_a_uL
area_poly_trap = np.array([r["poly"]["area_trapecio"] for r in resultados_frames]) * escala_area_px2_a_mm2
area_poly_simp = np.array([r["poly"]["area_simpson"] for r in resultados_frames]) * escala_area_px2_a_mm2
area_spline_trap = np.array([r["spline"]["area_trapecio"] for r in resultados_frames]) * escala_area_px2_a_mm2
area_spline_simp = np.array([r["spline"]["area_simpson"] for r in resultados_frames]) * escala_area_px2_a_mm2


fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
fig.suptitle("Análisis de Volumen y Área de Superficie de la Gota", fontsize=16)
ax1.plot(tiempos_ms, vol_poly_trap, 'r-', label="Trapecio")
ax1.plot(tiempos_ms, vol_poly_simp, 'b--', label="Simpson")
ax1.set_title("Volumen con Ajuste Polinomial")
ax1.set_ylabel("Volumen (µL)")
ax1.grid(True, alpha=0.5)
ax1.legend()
ax2.plot(tiempos_ms, vol_spline_trap, 'r-', label="Trapecio")
ax2.plot(tiempos_ms, vol_spline_simp, 'b--', label="Simpson")
ax2.set_title("Volumen con Ajuste Spline")
ax2.grid(True, alpha=0.5)
ax2.legend()
ax3.plot(tiempos_ms, area_poly_trap, 'g-', label="Trapecio")
ax3.plot(tiempos_ms, area_poly_simp, 'm--', label="Simpson")
ax3.set_title("Área de Superficie con Ajuste Polinomial")
ax3.set_xlabel("Tiempo (ms)")
ax3.set_ylabel("Área (mm²)")
ax3.grid(True, alpha=0.5)
ax3.legend()
ax4.plot(tiempos_ms, area_spline_trap, 'g-', label="Trapecio")
ax4.plot(tiempos_ms, area_spline_simp, 'm--', label="Simpson")
ax4.set_title("Área de Superficie con Ajuste Spline")
ax4.set_xlabel("Tiempo (ms)")
ax4.grid(True, alpha=0.5)
ax4.legend()
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


# --- NUEVA SECCIÓN: Visualización de un frame representativo ---
frame_idx = len(contornos) // 2  # Toma un frame intermedio
contorno = contornos[frame_idx]

izquierda, derecha = separar_lados(contorno)
y_data = derecha[:, 1]
x_data = derecha[:, 0]
y_min, y_max = np.min(y_data), np.max(y_data)

# Ajustes
p_poly = ajustar_polinomio(y_data, x_data)
p_spline = ajustar_spline(y_data, x_data)

# Malla de puntos para graficar los ajustes
y_fit = np.linspace(y_min, y_max, 200)
x_poly = p_poly(y_fit)
x_spline = p_spline(y_fit)

# Gráfico
plt.figure(figsize=(7, 8))
plt.plot(contorno[:, 0], contorno[:, 1], 'k.', alpha=0.4, label='Contorno completo')
plt.plot(derecha[:, 0], derecha[:, 1], 'r.', label='Mitad derecha usada')
plt.plot(x_poly, y_fit, 'b--', lw=2, label='Ajuste Polinomial')
plt.plot(x_spline, y_fit, 'g-', lw=2, label='Ajuste Spline')
plt.axvline(x=np.mean(contorno[:, 0]), color='gray', linestyle=':', label='Eje de simetría')
plt.gca().invert_yaxis()  # Mantiene la orientación original de la imagen
plt.title(f"Frame {frame_idx}: Perfil de media gota y ajustes")
plt.xlabel("x [px]")
plt.ylabel("y [px]")
plt.legend()
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig("perfil_media_gota.png", dpi=300)
plt.show()

print("Gráfico 'perfil_media_gota.png' generado correctamente.")
