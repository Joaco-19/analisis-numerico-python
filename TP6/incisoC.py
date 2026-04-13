import numpy as np
import matplotlib.pyplot as plt
import os
import time

OUTPUT_DIR = "resultados_incisoC"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def analitica_2d_gauss(x, y, t, a, D):
    """
    Solución exacta de difusión gaussiana en 2D.
    u(x,y,t) se achata y ensancha con el tiempo.
    """
    # El factor de decaimiento de amplitud en 2D es a / (a + Dt)
    amplitud = a / (a + D*t)
    # El argumento de la exponencial es -(r^2) / 4(a + Dt)
    spread = 4 * (a + D*t)
    exponente = -(x**2 + y**2) / spread
    return amplitud * np.exp(exponente)

def ejecutar_resolucion_2D(dx, D=0.01, a=0.005, t_final=0.05):
    """
    Resuelve la ecuación de difusión 2D con D constante usando Diferencias Finitas Explícitas.
    Retorna el Error L2 y el campo final u.
    """
    # Configuración del Dominio [-0.5, 0.5] x [-0.5, 0.5]
    xmax, ymax = 0.5, 0.5
    nx = int(2*xmax/dx) + 1
    ny = nx # Malla cuadrada
    
    x = np.linspace(-xmax, xmax, nx)
    y = np.linspace(-ymax, ymax, ny)
    X, Y = np.meshgrid(x, y, indexing='ij') # ij para coincidir con matrices (filas, cols)
    
    # 1. Condición Inicial (Gaussiana)
    # En t=0, el denominador es 4a
    u = np.exp(-(X**2 + Y**2)/(4*a))
    
    # 2. Configuración Temporal (Criterio de Estabilidad Von Neumann 2D)
    # dt <= dx^2 / (4*D)
    dt_stable = 0.9 * (dx**2) / (4*D)
    nt = int(np.ceil(t_final / dt_stable))
    dt = t_final / nt
    
    # Coeficiente de difusión adimensional (Número de Fourier)
    r = D * dt / (dx**2)
    
    # 3. Loop Temporal
    # Uso vectorización de NumPy (para mejor eficiencia)
    for n in range(nt):
        u_new = u.copy()
        
        # Laplaciano Discreto (5 puntos)
        # u_xx = (u[i+1,j] - 2u[i,j] + u[i-1,j])
        uxx = u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]
        uyy = u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]
        
        # Actualización Explícita
        u_new[1:-1, 1:-1] += r * (uxx + uyy)
        
        # Condiciones de Borde: Neumann (Derivada cero en bordes)
        # Copio el valor del vecino interior al borde
        u_new[0, :] = u_new[1, :]   # Borde izquierdo
        u_new[-1, :] = u_new[-2, :] # Borde derecho
        u_new[:, 0] = u_new[:, 1]   # Borde inferior
        u_new[:, -1] = u_new[:, -2] # Borde superior
        
        u = u_new
        
    # 4. Comparación Analítica
    u_ana = analitica_2d_gauss(X, Y, t_final, a, D)
    
    # Error Global L2 (Integral aproximada del error cuadrado)
    # L2 = sqrt( sum(error^2) * dx * dy )
    campo_error = u - u_ana
    err_L2 = np.sqrt(np.sum(campo_error**2) * dx * dx)
    
    # Retorno todos los valores necesarios (incluyendo dt y nt para el inciso F)
    return err_L2, u, X, Y, dt, nt

def ejecutar_incisoC():
    print("=== Inciso (c): Análisis de Convergencia 2D ===")
    
    # Lista de refinamiento de malla (cada vez más fina)
    dx_list = [0.04, 0.02, 0.01, 0.005]
    errors = []
    
    # Variables para guardar la simulación más fina para graficar el mapa
    u_final_plot = None
    X_plot = None
    Y_plot = None
    
    print(f"{'dx':^10} | {'Error L2':^15}")
    print("-" * 30)

    for dx in dx_list:
        # Desempaquetamos todos los valores
        err, u_res, X_res, Y_res, _, _ = ejecutar_resolucion_2D(dx)
        errors.append(err)
        print(f"{dx:^10.4f} | {err:^15.4e}")
        
        # Guardamos la última (la más precisa) para el mapa de calor
        if dx == dx_list[-1]:
            u_final_plot = u_res
            X_plot = X_res
            Y_plot = Y_res

    # --- Gráfico 1: Convergencia Log-Log ---
    plt.figure(figsize=(8,6))
    plt.loglog(dx_list, errors, 'o-', linewidth=2, label='Error Numérico Experimental')
    
    # Línea de referencia pendiente 2 (Teórica)
    # Ajusto la altura de la referencia para que coincida con el primer punto
    ref = [errors[0] * (d/dx_list[0])**2 for d in dx_list]
    plt.loglog(dx_list, ref, 'k--', label='Referencia Orden 2 (Teórico)')
    
    plt.xlabel(r'Espaciado de malla $\Delta x$ (m)', fontsize=12)
    plt.ylabel(r'Error Global Norma $L^2$', fontsize=12)
    plt.title('Análisis de Convergencia Espacial 2D', fontsize=14)
    plt.grid(True, which="both", linestyle='--', alpha=0.6)
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "convergencia_2d.png"))
    print(f"Gráfico de convergencia guardado en {OUTPUT_DIR}")
    
    # --- Gráfico 2: Mapa de Calor de la Solución (Visualización Física) ---
    plt.figure(figsize=(7,6))
    
    plt.contourf(X_plot, Y_plot, u_final_plot, levels=20, cmap='viridis')
    cbar = plt.colorbar()
    cbar.set_label('Concentración u', rotation=270, labelpad=15)
    
    plt.title(f"Difusión Gaussiana 2D (dx={dx_list[-1]})")
    plt.xlabel("Posición x (m)", fontsize=12)
    plt.ylabel("Posición y (m)", fontsize=12)
    plt.axis('equal') 
    
    plt.savefig(os.path.join(OUTPUT_DIR, "solucion_fisica_2d.png"))
    print(f"Mapa de calor guardado en {OUTPUT_DIR}")

if __name__ == "__main__":
    ejecutar_incisoC()