import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.linalg import solve_banded
import matplotlib.pyplot as plt
import os
import sys

# Crear carpeta de salida si no existe
OUTPUT_DIR = "resultados_incisoB"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 1. PARÁMETROS FÍSICOS (Tabla 1 del TP)
# ==========================================

# Modelo Van Genuchten (Papel Whatman 1)
# n = 8.093 genera un frente muy abrupto.
PARAMETROS_VG = {
    'model': 'VanGenuchten',
    'theta_r': 0.004943, 'theta_s': 0.43,
    'n': 8.093, 'l': 2.344,
    'alpha': 1.0, 'Ks': 2.079e-6
}
PARAMETROS_VG['m'] = 1.0 - 1.0/PARAMETROS_VG['n']

# --- FIX CRÍTICO PARA INCISO F ---
# Definimos 'PARAMETROS' como alias de VG para que incisoF.py lo encuentre.
PARAMETROS = PARAMETROS_VG 
# ---------------------------------

# Modelo Brooks-Corey (Parámetros alternativos)
PARAMETROS_BC = {
    'model': 'BrooksCorey',
    'theta_r': 2.378e-5, 'theta_s': 0.43,
    'n': 0.2837, 'l': 4.795,
    'alpha': 1.0, 'Ks': 3.983e-6
}

# ==========================================
# 2. FUNCIONES CONSTITUTIVAS
# ==========================================

def get_funciones_constitutivas(p):
    """
    Retorna las funciones Se(h), K(h), theta(h) y sus derivadas.
    Incluye protección contra overflow para succiones muy altas.
    """
    if p['model'] == 'VanGenuchten':
        def Se(h):
            # PROTECCIÓN OVERFLOW:
            # Si la succión es > 100,000m, truncamos. El suelo ya está seco.
            h_neg = np.maximum(-h, 0.0)
            h_safe = np.minimum(h_neg, 1.0e5) 
            return (1.0 + (p['alpha'] * h_safe)**p['n'])**(-p['m'])
        
        def K(h):
            S = Se(h)
            m = p['m']
            # Clip para asegurar que el término dentro de la raíz no sea negativo por error numérico
            term = np.clip(1.0 - S**(1.0/m), 0.0, 1.0)
            return p['Ks'] * (S**p['l']) * ((1.0 - term**m)**2)

    elif p['model'] == 'BrooksCorey':
        def Se(h):
            h_abs = np.abs(h)
            # Manejo seguro tanto para escalares como vectores
            if np.ndim(h) == 0:
                val = 1.0
                if (p['alpha'] * h_abs) > 1.0:
                    val = (p['alpha'] * h_abs)**(-p['n'])
            else:
                val = np.ones_like(h)
                mask = (p['alpha'] * h_abs) > 1.0
                val[mask] = (p['alpha'] * h_abs[mask])**(-p['n'])
            return val
            
        def K(h):
            S = Se(h)
            return p['Ks'] * (S**p['l'])

    # Funciones derivadas comunes
    def theta(h): 
        return p['theta_r'] + (p['theta_s'] - p['theta_r']) * Se(h)
    
    # Derivada numérica de Capacidad C = d(theta)/dh
    def C_numeric(h, dh=1e-6): 
        return (theta(h+dh) - theta(h-dh)) / (2.0*dh)
    
    # Derivada numérica de K
    def Kprime_numeric(h, dh=1e-6): 
        return (K(h+dh) - K(h-dh)) / (2.0*dh)

    return Se, theta, K, C_numeric, Kprime_numeric

# ==========================================
# 3. SOLVER ODE (TRANSFORMACIÓN DE BOLTZMANN)
# ==========================================

def resuelve_boltzmann(params_dict, h_surf, h_inf, eta_max=0.2):
    """
    Resuelve la Ecuación Ordinaria (ODE) usando el Método de Disparo.
    Encuentra la pendiente inicial h'(0) tal que h(eta_max) = h_inf.
    """
    Se, th_func, K_func, C_func, Kp_func = get_funciones_constitutivas(params_dict)
    
    # Sistema ODE de 1er orden: y = [h, h']
    def rhs(eta, y):
        h, hp = y
        # Regularización para evitar división por cero o valores inválidos
        h = min(h, -1e-5) 
        Kh = max(K_func(h), 1e-20)
        Ch = max(C_func(h), 1e-20)
        Kph = Kp_func(h)
        
        # Ecuación transformada: (K h')' + (eta/2) C h' = 0
        # Despejando h'': h'' = - (K' h'^2 + (eta/2) C h') / K
        hpp = - (Kph * hp**2 + (eta/2.0) * Ch * hp) / Kh
        return [hp, hpp]

    # Función de error para el optimizador (Shooting)
    def objetivo(q_guess):
        try:
            # Usamos Radau (método implícito) por la rigidez del problema
            sol = solve_ivp(rhs, [1e-6, eta_max], [h_surf, q_guess], method='Radau', rtol=1e-4, atol=1e-6)
            # Retornamos la diferencia con la condición de borde infinito
            return abs(sol.y[0][-1] - h_inf)
        except:
            return 1e9 # Penalización si falla

    print(f"   > Resolviendo Boltzmann (ODE) para {params_dict['model']}...")
    
    try:
        # Rango de búsqueda AMPLIO para capturar pendientes muy abruptas (n=8)
        # Bounds: buscamos derivada entre -5000 y -0.0001
        res = minimize_scalar(objetivo, bounds=(-5000.0, -1e-4), method='bounded')
        
        # Resolvemos finalmente con el valor óptimo
        sol = solve_ivp(rhs, [1e-6, eta_max], [h_surf, res.x], method='Radau', dense_output=True, rtol=1e-4, atol=1e-6)
        return sol, th_func
    except Exception as e:
        print(f"     [AVISO] No convergió ODE para {params_dict['model']}: {e}")
        return None, th_func

# ==========================================
# 4. SOLVER PDE (RICHARDS - FDM IMPLÍCITO)
# ==========================================

def resuelve_richards_fdm(params_dict, L=0.1, T=100.0, h_surf=-0.01, h_inf=-20.0, dx=0.002, dt=0.5):
    """
    Resuelve Richards 1D usando Diferencias Finitas Implícitas.
    """
    Se, th_func, K_func, C_func, _ = get_funciones_constitutivas(params_dict)
    
    nx = int(L/dx) + 1
    x = np.linspace(0, (nx-1)*dx, nx)
    nt = int(T/dt)
    
    h = np.ones(nx) * h_inf
    h[0] = h_surf
    
    alpha_num = dt / dx**2
    ab = np.zeros((3, nx)) # Matriz bandas para solve_banded
    
    if __name__ == "__main__":
        print(f"   > Resolviendo Richards (PDE) para {params_dict['model']} (N={nx}, Pasos={nt})...")

    for _ in range(nt):
        # Coeficientes linealizados (Lagged)
        Kvec = np.maximum(K_func(h), 1e-20)
        Cvec = np.maximum(C_func(h), 1e-20)
        
        # Promedios inter-nodo
        K_mid = 0.5 * (Kvec[1:-1] + Kvec[0:-2]) * alpha_num 
        K_plus = 0.5 * (Kvec[2:] + Kvec[1:-1]) * alpha_num  
        
        # Construcción matriz tridiagonal
        ab[0, 2:] = -K_plus                         # Diagonal Superior
        ab[1, 1:-1] = Cvec[1:-1] + K_mid + K_plus   # Diagonal Principal
        ab[2, :-2] = -K_mid                         # Diagonal Inferior
        
        rhs = Cvec * h
        
        # Condiciones de Borde
        ab[1, 0] = 1.0; ab[0, 1] = 0.0; rhs[0] = h_surf
        ab[1, -1] = 1.0; ab[2, -2] = 0.0; rhs[-1] = h_inf
        
        # Resolución del sistema lineal
        h = solve_banded((1, 1), ab, rhs)
        
    return x, h, th_func(h)

# ==========================================
# 5. EJECUCIÓN PRINCIPAL Y GRÁFICOS
# ==========================================

def ejecutar_incisoB():
    print("\n=== INCISO B: Ecuación de Richards y Boltzmann ===")
    
    # --- GRÁFICO 1: Comparación de Modelos (Rango Completo) ---
    eta_max = 2.0 
    eta_plot = np.linspace(0, eta_max, 300)
    
    sol_vg, th_vg_func = resuelve_boltzmann(PARAMETROS_VG, -0.001, -50.0, eta_max)
    th_vg = th_vg_func(sol_vg.sol(eta_plot)[0]) if sol_vg else np.zeros_like(eta_plot)
        
    sol_bc, th_bc_func = resuelve_boltzmann(PARAMETROS_BC, -0.001, -50.0, eta_max)
    th_bc = th_bc_func(sol_bc.sol(eta_plot)[0]) if sol_bc else np.zeros_like(eta_plot)

    plt.figure(figsize=(10, 6))
    plt.plot(eta_plot, th_vg, 'b-', linewidth=2.5, label='Van Genuchten (Whatman 1)')
    plt.plot(eta_plot, th_bc, 'r--', linewidth=2.5, label='Brooks-Corey (Alternativo)')
    plt.xlabel(r'Variable de Similitud $\eta = x/\sqrt{t}$')
    plt.ylabel(r'Contenido de Humedad $\theta$')
    plt.title('Comparación de Modelos Constitutivos')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "comparacion_modelos.png"))
    print("   -> Gráfico guardado: comparacion_modelos.png")

    # --- GRÁFICO 2: Validación Cruzada (Solo Van Genuchten) ---
    print("\n   > Validando FDM vs Boltzmann (Zoom en frente de mojado)...")
    T_sim = 500.0
    # Resolvemos Richards (FDM)
    x_pde, _, th_pde = resuelve_richards_fdm(PARAMETROS_VG, L=1.0, T=T_sim, dx=0.002, dt=0.5)
    eta_pde = x_pde / np.sqrt(T_sim)
    
    # Resolvemos Boltzmann (ODE) para referencia en zona corta
    eta_ref = np.linspace(0, 0.3, 200)
    sol_ref, th_ref_func = resuelve_boltzmann(PARAMETROS_VG, -0.001, -50.0, 0.3)
    th_ref = th_ref_func(sol_ref.sol(eta_ref)[0]) if sol_ref else np.zeros_like(eta_ref)

    plt.figure(figsize=(10, 6))
    plt.plot(eta_ref, th_ref, 'k-', linewidth=3, alpha=0.6, label='Referencia ODE (Boltzmann)')
    # Graficamos solo puntos cercanos al frente para ver el detalle
    mask = eta_pde < 0.3
    plt.plot(eta_pde[mask][::4], th_pde[mask][::4], 'ro', markersize=5, label='Solución FDM (Richards)')
    
    plt.xlabel(r'$\eta = x/\sqrt{t}$')
    plt.ylabel(r'Saturación $\theta$')
    plt.title('Validación: Richards (FDM) vs Boltzmann (ODE)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "validacion_fdm_boltzmann.png"))
    print("   -> Gráfico guardado: validacion_fdm_boltzmann.png")
    
    # --- GRÁFICO 3: Difusividad ---
    # (Opcional pero útil para el informe)
    h_vals = -np.logspace(-3, 4, 200)
    _, _, K_vg, C_vg, _ = get_funciones_constitutivas(PARAMETROS_VG)
    D_vg = K_vg(h_vals) / np.maximum(np.abs(C_vg(h_vals)), 1e-20)
    
    plt.figure()
    plt.loglog(np.abs(h_vals), D_vg)
    plt.xlabel("|h| (m)"); plt.ylabel("Difusividad (m2/s)")
    plt.title("Difusividad Van Genuchten")
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "difusividad.png"))

    print("\n=== INCISO B COMPLETADO ===")

if __name__ == "__main__":
    ejecutar_incisoB()