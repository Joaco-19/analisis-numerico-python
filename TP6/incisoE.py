import numpy as np
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "resultados_incisoE"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def resuelve_eliptica(D, L, N, t_final, a, b):
    """
    Resuelve la difusión de una gota elíptica en 2D.
    Retorna: x, u, X, Y, dt, nt
    """
    dx = L / (N - 1)
    x = np.linspace(-L/2, L/2, N)
    X, Y = np.meshgrid(x, x)
    
    # Condición Inicial Elíptica: (x/a)^2 + (y/b)^2 <= 1
    u = np.zeros_like(X)
    u[(X/a)**2 + (Y/b)**2 <= 1.0] = 1.0
    
    # Configuración Temporal
    dt = 0.2 * dx**2 / D
    nt = int(np.ceil(t_final / dt))
    dt = t_final / nt
    r = D * dt / dx**2
    
    # Loop Temporal (Esquema Explícito)
    for _ in range(nt):
        un = u.copy()
        # Laplaciano Vectorizado
        un[1:-1, 1:-1] += r * (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1] + 
                               u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2])
        u = un
        
    return x, u, X, Y, dt, nt

def ejecutar_incisoE():
    print("=== Inciso (e): Gota Elíptica ===")
    # Parámetros: D=0.01, L=1.0, N=101, t=0.1, a=0.2, b=0.1
    x, u, X, Y, _, _ = resuelve_eliptica(0.01, 1.0, 101, 0.1, 0.2, 0.1)
    
    # --- Gráfica 2D (Mapa de Calor) ---
    plt.figure(figsize=(7, 6))
    plt.imshow(u, extent=[-0.5, 0.5, -0.5, 0.5], origin='lower', cmap='viridis')
    cbar = plt.colorbar()
    cbar.set_label(r'Saturación $\theta$', rotation=270, labelpad=15)
    
    # Superponer Borde Inicial (Elipse Roja) para comparación
    th = np.linspace(0, 2*np.pi, 100)
    plt.plot(0.2*np.cos(th), 0.1*np.sin(th), 'r--', linewidth=1.5, label='Borde Inicial (t=0)')
    
    # Etiquetas y Títulos
    plt.xlabel('Posición x (m)', fontsize=12)
    plt.ylabel('Posición y (m)', fontsize=12)
    plt.title("Difusión de Gota Elíptica (t=0.1s)", fontsize=14)
    plt.legend(loc='upper right')
    plt.axis('equal') # Importante para ver la elipse real
    
    save_path = os.path.join(OUTPUT_DIR, "gota_eliptica.png")
    plt.savefig(save_path)
    print(f"Gráfico guardado en: {save_path}")

if __name__ == "__main__":
    ejecutar_incisoE()