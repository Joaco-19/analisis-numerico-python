import time
import numpy as np
import pandas as pd
import sys
import os

# --- Robust Imports ---
print("Cargando módulos...")
try:
    from incisoA import crank_nicolson_1d, gaussiana_inicial
    # Importamos PARAMETROS (que ahora es un alias de PARAMETROS_VG en incisoB)
    from incisoB import resuelve_richards_fdm, PARAMETROS
    from incisoC import ejecutar_resolucion_2D
    from incisoD import resolucion_radial, resuelve_2D
    from incisoE import resuelve_eliptica
except ImportError as e:
    print(f"ERROR FATAL: Falta algún archivo o función ({e}). Verifique los nombres de archivo.")
    sys.exit(1)

def ejecutar_incisoF():
    print("\n=== Inciso (f): Análisis de Costos Computacionales ===")
    print("Ejecutando simulaciones representativas para generar tabla...\n")
    
    data = []
    
    # --- A: Difusión 1D (Crank-Nicolson) ---
    dx_a = 0.005
    # Criterio de estabilidad relajado para CN (implícito), pero usamos conservador aquí
    dt_a = 0.5 * dx_a**2 / 0.01 
    nt_a = int(0.1 / dt_a)
    x_a = np.arange(-0.5, 0.5 + dx_a, dx_a)
    u0 = gaussiana_inicial(x_a, 0.005)
    
    t0 = time.perf_counter()
    crank_nicolson_1d(u0, 0.01, dx_a, dt_a, nt_a)
    cpu_a = time.perf_counter() - t0
    data.append(["A", "Calor 1D (CN)", f"{dx_a:.4f}", f"{dt_a:.4e}", len(x_a), nt_a, f"{cpu_a:.4f}"])
    
    # --- B: Richards 1D (Implícito - Van Genuchten) ---
    # Nota: El nuevo incisoB optimizado detecta que no es __main__ y no imprime basura en consola
    dx_b = 0.002
    dt_b = 0.5
    L_b, T_b = 0.5, 1000.0
    
    t0 = time.perf_counter()
    x_b, _, _ = resuelve_richards_fdm(PARAMETROS, L=L_b, T=T_b, dx=dx_b, dt=dt_b)
    cpu_b = time.perf_counter() - t0
    nt_b = int(T_b/dt_b)
    # Actualizamos la etiqueta para ser específicos
    data.append(["B", "Richards (VG)", f"{dx_b:.4f}", f"{dt_b:.4f}", len(x_b), nt_b, f"{cpu_b:.4f}"])
    
    # --- C: Difusión 2D (Explícito) ---
    dx_c = 0.01
    t0 = time.perf_counter()
    _, _, _, _, dt_c, nt_c = ejecutar_resolucion_2D(dx_c, t_final=0.05)
    cpu_c = time.perf_counter() - t0
    nodes_c = int(1.0/dx_c + 1)**2
    data.append(["C", "Difusión 2D", f"{dx_c:.4f}", f"{dt_c:.4e}", nodes_c, nt_c, f"{cpu_c:.4f}"])
    
    # --- D: Radial 1D ---
    Nr_d = 200
    R_d = 1.0
    t0 = time.perf_counter()
    _, _, dt_d1, nt_d1 = resolucion_radial(0.01, R_d, Nr_d, 0.5, 0.2)
    cpu_d1 = time.perf_counter() - t0
    dr_d = R_d / (Nr_d - 1)
    data.append(["D", "Radial 1D", f"{dr_d:.4f}", f"{dt_d1:.4e}", Nr_d, nt_d1, f"{cpu_d1:.4f}"])
    
    # --- D: Gota 2D ---
    N_d2 = 51 
    t0 = time.perf_counter()
    _, _, dt_d2, nt_d2 = resuelve_2D(0.01, 2.0, N_d2, 0.5, 0.2)
    cpu_d2 = time.perf_counter() - t0
    dx_d2 = 2.0/(N_d2-1)
    data.append(["D", "Gota 2D", f"{dx_d2:.4f}", f"{dt_d2:.4e}", N_d2**2, nt_d2, f"{cpu_d2:.4f}"])
    
    # --- E: Gota Elíptica ---
    N_e = 51
    t0 = time.perf_counter()
    _, _, _, _, dt_e, nt_e = resuelve_eliptica(0.01, 1.0, N_e, 0.1, 0.2, 0.1)
    cpu_e = time.perf_counter() - t0
    dx_e = 1.0/(N_e-1)
    data.append(["E", "Elíptica 2D", f"{dx_e:.4f}", f"{dt_e:.4e}", N_e**2, nt_e, f"{cpu_e:.4f}"])
    
    # --- Imprimo Tabla Formateada ---
    df = pd.DataFrame(data, columns=["Inciso", "Modelo", "dx (m)", "dt (s)", "Nodos", "Pasos", "Tiempo (s)"])
    print("\n" + df.to_string(index=False))
    
    # Guardo a CSV
    df.to_csv("tabla_costos_final.csv", index=False)
    print("\n-> Tabla guardada en 'tabla_costos_final.csv'")

if __name__ == "__main__":
    ejecutar_incisoF()