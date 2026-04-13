import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import os

# Parametros
NPX_TO_M = 4.13e-6       
FPS = 20538          
DENSIDAD = 7380         
k_init = 2.0           
c_init = 5e-4        
#integrador RK45
ATOL = 1e-8
RTOL = 1e-6
#otros métodos
H_TAYLOR = 1e-5         #Taylor 
H_ABM = 1e-5            #Adams-Bashforth-Moulton ABM

NPZFILE = "contornos_centros_y0.npz"
if not os.path.exists(NPZFILE):
    raise FileNotFoundError(f"No se encontró '{NPZFILE}'.")

data = np.load(NPZFILE, allow_pickle=True)

if "centros_y0" in data:
    centros = data["centros_y0"]
else:
    raise RuntimeError("Error")

frames = data.get("frames", np.arange(len(centros)))
y_px = np.array(centros[:, 1], dtype=float)
t_s = np.array(frames, dtype=float) / FPS


valid = ~np.isnan(y_px)
t_s = t_s[valid]
y_m = y_px[valid] * NPX_TO_M 

if len(y_m) < 3:
    raise RuntimeError("No hay suficientes datos.")

# masa 
def estimate_mass(npz, npxto_m=NPX_TO_M, dens=DENSIDAD):
    # Estimamos la masa de la gota por volumen de revolución del primer contorno.
    if "contornos_y0" in npz and len(npz["contornos_y0"]) > 0:
        cont0 = npz["contornos_y0"][0].astype(float)
        x, y = cont0[:, 0], cont0[:, 1]
        cx = 0.5 * (x.min() + x.max())
        right_profile = cont0[cont0[:, 0] >= cx]
        if len(right_profile) >= 3:
            ys, idx = np.unique(right_profile[:, 1], return_index=True)
            xs = right_profile[:, 0][idx]
            ord_idx = np.argsort(ys)
            ys_m, xs_m = ys[ord_idx] * npxto_m, xs[ord_idx] * npxto_m
            V = np.trapezoid(np.pi * xs_m**2, ys_m)
            if V > 0:
                return dens * V, V
    print("Advertencia: No se pudo calcular el volumen por revolución. Usando una aproximación cilíndrica.")
    r = 0.5 * (np.max(centros[:,0]) - np.min(centros[:,0])) * npxto_m
    h = np.max(centros[:,1]) * npxto_m
    V = np.pi * r**2 * h
    return dens * V, V

m_est, V_est = estimate_mass(data)
print(f"Estimación de masa: m = {m_est:.3e} kg (basado en V = {V_est:.3e} m³)")


y0 = y_m[0]
v0 = (y_m[1] - y_m[0]) / (t_s[1] - t_s[0]) if len(y_m) > 1 else 0.0
yeq = np.mean(y_m[-max(1, int(0.1 * len(y_m))):]) 
print(f"Condiciones iniciales: y0={y0:.3e} m, v0={v0:.3e} m/s, yeq={yeq:.3e} m")
m = m_est
t0, tf = t_s[0], t_s[-1]


#Modelos
def rhs(t, z, m, c, k, yeq):
    # Define el sistema de EDOs de primer orden.
    y, v = z
    a = -(c / m) * v - (k / m) * (y - yeq)
    return np.array([v, a])

def objective_function(params, t_exp, y_exp, y0, v0, m, yeq):
    # Función de costo (RMSE) para la optimización.
    k_test, c_test = params
    sol = solve_ivp(
        lambda t, z: rhs(t, z, m, c_test, k_test, yeq),
        (t_exp[0], t_exp[-1]), [y0, v0],
        method='RK45', t_eval=t_exp, atol=ATOL, rtol=RTOL
    )
    if not sol.success: return np.inf
    return np.sqrt(np.mean((sol.y[0, :] - y_exp)**2))


#Parametros K y C
result = minimize(
    objective_function,
    [k_init, c_init],
    args=(t_s, y_m, y0, v0, m, yeq),
    method='Nelder-Mead'
)
k_opt, c_opt = result.x
print("Optimización finalizada:")
print(f"  k_opt = {k_opt:.4f} N/m")
print(f"  c_opt = {c_opt:.4e} kg/s")
print(f"  RMSE final = {result.fun:.3e} m")
k, c = k_opt, c_opt


# Metodos numericos
def integrate_taylor3(t0, tf, y0, v0, h, m, c, k, yeq):
    # Integrador de Taylor de Orden 3 con paso fijo.
    ts, ys = [t0], [y0]
    t, y, v = t0, y0, v0
    steps = 0
    while t < tf - 1e-14:
        hh = min(h, tf - t)
        a = -(c/m)*v - (k/m)*(y - yeq)      #y'
        da_dt = -(c/m)*a - (k/m)*v          
        d2a_dt2 = -(c/m)*da_dt - (k/m)*a    
        y_next = y + hh*v + (hh**2/2)*a + (hh**3/6)*da_dt
        v_next = v + hh*a + (hh**2/2)*da_dt + (hh**3/6)*d2a_dt2
        t, y, v = t + hh, y_next, v_next
        ts.append(t); ys.append(y)
        steps += 1
    return np.array(ts), np.array(ys), steps

def integrate_abm3(t0, tf, y0, v0, h, m, c, k, yeq):
    # Integrador Predictor-Corrector AB3/AM3 con paso fijo.
    def f(z): return rhs(0, z, m, c, k, yeq)
    N = int(np.ceil((tf - t0) / h))
    ts = np.linspace(t0, tf, N + 1)
    zs = np.zeros((N + 1, 2)); zs[0] = [y0, v0]
    for i in range(2):
        k1 = f(zs[i]); k2 = f(zs[i] + 0.5*h*k1); k3 = f(zs[i] + 0.5*h*k2); k4 = f(zs[i] + h*k3)
        zs[i+1] = zs[i] + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    for n in range(2, N):
        f_n, f_n1, f_n2 = f(zs[n]), f(zs[n-1]), f(zs[n-2])
        z_pred = zs[n] + h * ((23/12)*f_n - (16/12)*f_n1 + (5/12)*f_n2) # AB3
        f_pred = f(z_pred)
        zs[n+1] = zs[n] + h * ((5/12)*f_pred + (8/12)*f_n - (1/12)*f_n1) # AM3
    return ts, zs[:, 0], N



print(f"\nEjecutando simulaciones con h_taylor={H_TAYLOR:.1e}s, h_abm={H_ABM:.1e}s")

# Taylor
start_time = time.time()
ts_t, ys_t, steps_t = integrate_taylor3(t0, tf, y0, v0, H_TAYLOR, m, c, k, yeq)
t_taylor = time.time() - start_time

# RK45
start_time = time.time()
sol = solve_ivp(
    lambda t, z: rhs(t, z, m, c, k, yeq), (t0, tf), [y0, v0],
    method='RK45', t_eval=t_s, atol=ATOL, rtol=RTOL
)
t_rk = time.time() - start_time
ys_rk = sol.y[0, :]

# ABM
start_time = time.time()
ts_abm, ys_abm, steps_abm = integrate_abm3(t0, tf, y0, v0, H_ABM, m, c, k, yeq)
t_abm = time.time() - start_time

# Interpolamos resultados
from scipy.interpolate import interp1d
y_taylor_on_exp = interp1d(ts_t, ys_t, kind='cubic')(t_s)
y_abm_on_exp = interp1d(ts_abm, ys_abm, kind='cubic')(t_s)

print("\n--- Comparación de Costos y Precisión ---")
print(f"Taylor 3:      Pasos={steps_t:<7} | Tiempo={t_taylor:.4f}s | RMSE={np.sqrt(np.mean((y_taylor_on_exp - y_m)**2)):.3e} m")
print(f"RK45 (solve_ivp): Eval={sol.nfev:<7} | Tiempo={t_rk:.4f}s | RMSE={np.sqrt(np.mean((ys_rk - y_m)**2)):.3e} m")
print(f"ABM P-C:       Pasos={steps_abm:<7} | Tiempo={t_abm:.4f}s | RMSE={np.sqrt(np.mean((y_abm_on_exp - y_m)**2)):.3e} m")

plt.figure(figsize=(12, 7))
t_ms = (t_s - t0) * 1000.0
plt.plot(t_ms, y_m * 1e6, 'ko', ms=5, label='Datos Experimentales', alpha=0.7)
plt.plot(t_ms, ys_rk * 1e6, '-', lw=2, label=f'RK45 (k={k:.2f}, c={c:.2e})')
plt.plot(t_ms, y_taylor_on_exp * 1e6, '--', lw=2, label='Taylor Orden 3')
plt.plot(t_ms, y_abm_on_exp * 1e6, ':', lw=2, label='ABM Predictor-Corrector')
plt.xlabel('Tiempo (ms)')
plt.ylabel('Altura del Centro de Masa (µm)')
plt.title('Dinámica del Centro de Masa: Modelo vs. Experimento')
plt.legend()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.savefig("TP5ejercicio2.png", dpi=300)
print("\nGráfico guardado como 'TP5ejercicio2.png'")
plt.show()