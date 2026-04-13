import os
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = "resultados_incisoA"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Funciones Auxiliares ---  

# Condición inicial: Campana de Gauss centrada en 0 (Representa una inyección puntual de masa que se difunde.)
def gaussiana_inicial(x, a):
    
    return np.exp(-x**2 / (4.0*a))

# Solución exacta de la ecuación de difusión 1D en medio infinito para una condición inicial gaussiana.
def solucion_analitica(x, t, a, D):
    return np.sqrt(a / (a + D*t)) * np.exp(-x**2 / (4.0*(a + D*t)))

# Solver numérico usando el esquema Crank-Nicolson (Implícito, orden 2).
def crank_nicolson_1d(u0, D, dx, dt, nt, bc='neumann'):
    
    nx = len(u0)
    r = D * dt / (2.0 * dx * dx)
    
    # Construcción de Matriz A (Lado Izquierdo - Futuro)
    mainA = (1 + 2*r) * np.ones(nx)
    offA = -r * np.ones(nx-1)
    A = np.diag(mainA) + np.diag(offA, 1) + np.diag(offA, -1)
    
    # Construcción de Matriz B (Lado Derecho - Pasado)
    mainB = (1 - 2*r) * np.ones(nx)
    offB = r * np.ones(nx-1)
    B = np.diag(mainB) + np.diag(offB, 1) + np.diag(offB, -1)

    # Implementación de Condiciones de Borde: Neumann (Simetría/Flujo Nulo)
    # Se asume u_{-1} = u_{1} ("nodo fantasma")
    if bc == 'neumann':
        # Borde Izquierdo (x=0)
        A[0,0] = 1 + 2*r;   A[0,1] = -2*r
        B[0,0] = 1 - 2*r;   B[0,1] = 2*r
        
        # Borde Derecho (x=L)
        A[-1,-1] = 1 + 2*r; A[-1,-2] = -2*r
        B[-1,-1] = 1 - 2*r; B[-1,-2] = 2*r

    # Loop Temporal
    u = u0.copy()
    for _ in range(nt):
        rhs = B.dot(u)
        u = np.linalg.solve(A, rhs)
    return u

# --- Bloque Principal ---

def ejecutar_incisoA():
    print("=== Inciso (a): Verificación Difusividad Constante (Crank-Nicolson) ===")
    
    # Parámetros del modelo (Genéricos para validación matemática)
    # NO se usa la Tabla 1 aquí porque es D constante, no Van Genuchten.
    D = 0.01        # Difusividad hipotética [m^2/s]
    a = 0.005       # Ancho inicial de la gaussiana
    xmax = 0.5      # Dominio [m]
    t_final = 0.1   # Tiempo final [s]
    
    # Lista de mallas para verificar convergencia
    dx_list = [0.02, 0.01, 0.005]

    plt.figure(figsize=(8,5))
    
    print(f"{'dx':^10} | {'Error L2':^15}")
    print("-" * 30)

    for dx in dx_list:
        # Configuración temporal dependiente de dx para mantener precisión
        x = np.arange(-xmax, xmax + dx, dx)
        dt = 0.5 * dx**2 / D  
        nt = int(np.ceil(t_final / dt))
        dt = t_final / nt 

        # 1. Condición Inicial
        u0 = gaussiana_inicial(x, a)
        
        # 2. Solución Numérica
        u_num = crank_nicolson_1d(u0, D, dx, dt, nt, bc='neumann')
        
        # 3. Solución Analítica
        u_ana = solucion_analitica(x, t_final, a, D)
        
        # 4. Cálculo de Error (Validación)
        err_L2 = np.sqrt(np.sum((u_num - u_ana)**2) * dx)
        print(f"{dx:^10.4f} | {err_L2:^15.4e}")
        
        # Graficar
        plt.plot(x, u_num, '--', linewidth=1.5, label=f'Numérico dx={dx}')

    # Graficar Analítica (Referencia)
    plt.plot(x, u_ana, 'k-', alpha=0.6, linewidth=2.5, label='Analítica Exacta')
    
    # --- Estética del Gráfico ---
    plt.title("Validación Crank-Nicolson 1D (Difusión con D constante)")
    plt.xlabel("Posición x (m)", fontsize=12)
    plt.ylabel("Concentración u (adimensional)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    output_path = os.path.join(OUTPUT_DIR, "comparacion_a.png")
    plt.savefig(output_path)
    print(f"\nGráfico guardado en: {output_path}")

if __name__ == "__main__":
    ejecutar_incisoA()