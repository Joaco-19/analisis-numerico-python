import numpy as np
import matplotlib.pyplot as plt
import os

OUTPUT_DIR = "resultados_incisoD"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def resolucion_radial(D, R_max, Nr, t_final, R_drop):
    """
    Resuelve la difusión radial 1D.
    Retorna: r, u, dt, nt (4 valores) para compatibilidad con incisoF.
    """
    dr = R_max / (Nr - 1)
    r = np.linspace(0, R_max, Nr)
    u = np.zeros_like(r)
    u[r <= R_drop] = 1.0
    
    # Paso de tiempo
    dt = 0.2 * dr**2 / D
    nt = int(np.ceil(t_final / dt))
    dt = t_final / nt # Ajuste fino
    
    print(f"Resolucion Radial 1D: Nr={Nr}, dt={dt:.2e}, Pasos={nt}")
    
    for _ in range(nt):
        u_new = u.copy()
        # Esquema radial conservativo
        for i in range(1, Nr-1):
            flux_r = (u[i+1]-u[i])/dr
            flux_l = (u[i]-u[i-1])/dr
            rp = r[i] + 0.5*dr
            rm = r[i] - 0.5*dr
            div = (rp*flux_r - rm*flux_l)/r[i]
            u_new[i] += dt * D * div / dr
            
        # Simetría en r=0
        u_new[0] = u_new[1]
        u_new[-1] = 0
        u = u_new
        
    return r, u, dt, nt  

def resuelve_2D(D, L, N, t_final, R_drop):
    """
    Resuelve la difusión 2D cartesiana.
    Retorna: x, u, dt, nt (4 valores).
    """
    dx = L / (N - 1)
    x = np.linspace(-L/2, L/2, N)
    X, Y = np.meshgrid(x, x)
    u = np.zeros_like(X)
    u[X**2 + Y**2 <= R_drop**2] = 1.0
    
    dt = 0.2 * dx**2 / D
    nt = int(np.ceil(t_final / dt))
    dt = t_final / nt
    r = D * dt / dx**2
    
    print(f"Resolucion 2D: N={N}, dt={dt:.2e}, Pasos={nt}")
    
    for _ in range(nt):
        un = u.copy()
        uxx = un[2:, 1:-1] - 2*un[1:-1, 1:-1] + un[:-2, 1:-1]
        uyy = un[1:-1, 2:] - 2*un[1:-1, 1:-1] + un[1:-1, :-2]
        u[1:-1, 1:-1] += r * (uxx + uyy)
        
    return x, u, dt, nt 

def ejecutar_incisoD():
    print("=== Inciso (d): Comparación Radial vs 2D ===")
    D, R_drop, t_final = 0.01, 0.2, 0.5
    
    r_1d, u_1d, _, _ = resolucion_radial(D, 1.0, 200, t_final, R_drop)
    x_2d, u_2d, _, _ = resuelve_2D(D, 2.0, 101, t_final, R_drop)
    
    # Gráfico 1: Comparación de perfiles
    medio = len(x_2d)//2
    u_cut = u_2d[medio, medio:]
    x_cut = x_2d[medio:]
    
    plt.figure(figsize=(8,6))
    plt.plot(r_1d, u_1d, 'r-', label='Radial 1D')
    plt.plot(x_cut, u_cut, 'b--', label='Corte 2D')
    plt.xlim(0, 1.0)
    plt.title(f"Validación de Simetría Radial: 1D vs 2D (t={t_final}s)")
    plt.xlabel("Distancia al centro r (m)")
    plt.ylabel(r"Saturación $\theta$")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "radial_vs_2d.png"))
    print(f"Gráfico de perfiles guardado en {OUTPUT_DIR}")
    
    # Gráfico 2: Mapa de Calor 2D (Radial)
    plt.figure(figsize=(7, 6))
    plt.imshow(u_2d, extent=[-1, 1, -1, 1], origin='lower', cmap='viridis')
    cbar = plt.colorbar()
    cbar.set_label(r'Saturación $\theta$', rotation=270, labelpad=15)
    
    # Círculo referencia inicial
    theta_circ = np.linspace(0, 2*np.pi, 100)
    plt.plot(R_drop*np.cos(theta_circ), R_drop*np.sin(theta_circ), 'r--', linewidth=1, label='Gota Inicial')
    
    plt.title(f"Difusión Gota Circular 2D (t={t_final}s)")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend(loc='upper right')
    
    plt.savefig(os.path.join(OUTPUT_DIR, "mapa_2d_circular.png"))
    print(f"Mapa 2D guardado en {OUTPUT_DIR}")

if __name__ == "__main__":
    ejecutar_incisoD()