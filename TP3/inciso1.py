import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from sympy.utilities.lambdify import lambdify

def derivar_funcion(f_str):
    x = sp.Symbol('x')
    f_sym = sp.sympify(f_str)
    df_sym = sp.diff(f_sym, x)
    d2f_sym = sp.diff(df_sym, x)
    return f_sym, df_sym, d2f_sym, x

def convertir_func_num(f_sym, df_sym, d2f_sym, x):
    f = lambdify(x, f_sym, modules='numpy')
    df = lambdify(x, df_sym, modules='numpy')
    d2f = lambdify(x, d2f_sym, modules='numpy')
    return f, df, d2f

def graficar_funcion(f, xmin, xmax, pasos=10000, raices=None, archivo_guardado=None):
    x_vals = np.linspace(xmin, xmax, pasos)
    y_vals = f(x_vals)

    plt.figure(figsize=(10, 6))
    plt.axhline(0, color='gray', linestyle='--')
    plt.plot(x_vals, y_vals, label="f(x)", color='b')

    if raices is not None:
        for r in raices:
            plt.plot(r, 0, 'ro')
            plt.text(r, 0.05, f"{r:.4f}", color='red', fontsize=10, ha='center', va='bottom')

    plt.title("Visualización de f(x) con raíces marcadas", fontsize=14)
    plt.xlabel("x", fontsize=12)
    plt.ylabel("f(x)", fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()

    y_min, y_max = plt.ylim()
    plt.ylim(min(y_min, -10), max(y_max, 10))
    plt.tight_layout()

    if archivo_guardado is not None:
        plt.savefig(archivo_guardado)

    plt.show()
    return x_vals, y_vals

def obtener_raices_simbolicas(f_sym, x, dominio=None):
    try:
        soluciones = sp.solve(f_sym, x)
    except Exception:
        return []

    raices = []
    for sol in soluciones:
        try:
            val = float(sol.evalf())
            if np.isreal(val):
                val = float(np.real(val))
                if dominio is None or (dominio[0] <= val <= dominio[1]):
                    raices.append(val)
        except Exception:
            continue
    return sorted(set(raices))

#Funcion que se encarga de ir encontrando los intervalos en los que hay raices
def buscar_intervalos_signo_opuesto(f, xmin, xmax, pasos=100000):
    x_vals = np.linspace(xmin, xmax, pasos)
    y_vals = f(x_vals)
    intervalos = []
    for i in range(len(y_vals) - 1):
        if np.sign(y_vals[i]) != np.sign(y_vals[i + 1]):
            intervalos.append((x_vals[i], x_vals[i + 1]))
    return intervalos

def unir_intervalos_raices(intervalos, raices, delta=1e-6):
    nuevos = list(intervalos)
    for r in raices:
        cubierto = any((a - delta <= r <= b + delta) for (a, b) in nuevos)
        if not cubierto:
            nuevos.append((r - delta, r + delta))
    nuevos = sorted(nuevos, key=lambda x: x[0])
    unidos = []
    for intrvl in nuevos:
        if not unidos:
            unidos.append(intrvl)
        else:
            a1, b1 = unidos[-1]
            a2, b2 = intrvl
            if a2 <= b1 + delta:
                unidos[-1] = (a1, max(b1, b2))
            else:
                unidos.append(intrvl)
    return unidos

def calcular_orden_convergencia(errores):
    errores_filtrados = [e for e in errores if e > 1e-10]
    if len(errores_filtrados) < 3:
        return None
    try:
        e_n2, e_n1, e_n = errores_filtrados[-3:]
        if e_n1 == 0 or e_n2 == 0 or e_n == 0:
            return None
        ratio1 = e_n / e_n1
        ratio2 = e_n1 / e_n2
        if ratio1 <= 0 or ratio2 <= 0:
            return None
        orden = np.log(ratio1) / np.log(ratio2)
        if np.isfinite(orden) and 0 < orden < 10:
            return orden
    except Exception:
        return None
    return None

# -- TAYLOR -- 
def metodo_taylor(f, df, d2f, x0, tol=1e-10, max_iter=100):
    pasos = [x0]
    errores = []
    try:
        for _ in range(max_iter):
            fx, dfx, d2fx = f(x0), df(x0), d2f(x0)
            if dfx == 0 or d2fx == 0:
                break
            delta = dfx**2 - 2 * fx * d2fx
            if delta < 0:
                break
            x1 = x0 - (dfx / d2fx) * (1 - np.sqrt(delta) / abs(dfx))
            pasos.append(x1)
            errores.append(abs(x1 - x0))
            if abs(x1 - x0) < tol:
                break
            x0 = x1
        orden = calcular_orden_convergencia(errores)
    except Exception as e:
        return "Error", pasos, errores, None

    if len(pasos) < 4:
        return pasos[-1], pasos + [pasos[-1]]*(4 - len(pasos)), errores + [0]*(4 - len(errores)), orden
    return pasos[-1], pasos, errores, orden

# -- COMBINADO (Taylor + Biseccion) -- 
def metodo_combinado(f, df, d2f, a, b, tol=1e-8, max_iter=100):
    pasos = []
    metodos = []
    errores = []
    try:
        for _ in range(max_iter):
            x0 = (a + b) / 2
            fx, dfx, d2fx = f(x0), df(x0), d2f(x0)
            usar_taylor = (dfx != 0 and d2fx != 0 and (dfx**2 - 2 * fx * d2fx) >= 0)
            if usar_taylor:
                delta = dfx**2 - 2 * fx * d2fx
                x1 = x0 - (dfx / d2fx) * (1 - np.sqrt(delta) / abs(dfx))
                metodo = "Taylor"
            else:
                x1 = x0
                metodo = "Bisección"
            if pasos:
                errores.append(abs(x1 - pasos[-1]))
            pasos.append(x1)
            metodos.append(metodo)
            if abs(f(x1)) < tol or abs(b - a) < tol:
                break
            if f(a) * f(x1) < 0:
                b = x1
            else:
                a = x1
        errores_taylor = [errores[i] for i, m in enumerate(metodos[1:]) if m == "Taylor"]
        orden = calcular_orden_convergencia(errores_taylor) if len(errores_taylor) >= 3 else None
    except Exception as e:
        return "Error", pasos, metodos, errores, None

    return pasos[-1], pasos, metodos, errores, orden

def intervalo_automatico(f_sym, x, margen=1):
    df_sym = sp.diff(f_sym, x)
    puntos_criticos = sp.solve(df_sym, x)
    puntos_reales = [p.evalf() for p in puntos_criticos if p.is_real]
    if not puntos_reales:
        return -10, 10
    xmin = min(puntos_reales) - margen
    xmax = max(puntos_reales) + margen
    return float(xmin), float(xmax)

def resolver_inciso1(f_str, xmin=None, xmax=None):
    f_sym, df_sym, d2f_sym, x = derivar_funcion(f_str)
    f, df, d2f = convertir_func_num(f_sym, df_sym, d2f_sym, x)

    if xmin is None or xmax is None:
        xmin, xmax = intervalo_automatico(f_sym, x)

    intervalos = buscar_intervalos_signo_opuesto(f, xmin, xmax)
    raices_simbolicas = obtener_raices_simbolicas(f_sym, x, dominio=(xmin, xmax))
    intervalos = unir_intervalos_raices(intervalos, raices_simbolicas)

    if not intervalos:
        print("No se encontraron intervalos con cambio de signo ni raíces.")
        return {}

    resultados = {}
    raices_estimadas = []

    for i, (a, b) in enumerate(intervalos):
        x0 = (a + b) / 2
        raiz_taylor, pasos_taylor, errores_taylor, orden_taylor = metodo_taylor(f, df, d2f, x0)
        raiz_comb, pasos_comb, metodos_comb, errores_comb, orden_comb = metodo_combinado(f, df, d2f, a, b)

        resultados[f"raiz_{i+1}"] = {
            "intervalo": (a, b),
            "x0": x0,
            "raiz_taylor": raiz_taylor,
            "iteraciones_taylor": len(pasos_taylor) - 1 if isinstance(pasos_taylor, list) else 0,
            "errores_taylor": errores_taylor,
            "orden_convergencia_taylor": orden_taylor,
            "raiz_combinado": raiz_comb,
            "iteraciones_combinado": len(pasos_comb) if isinstance(pasos_comb, list) else 0,
            "errores_combinado": errores_comb,
            "orden_convergencia_combinado": orden_comb,
            "metodos_combinado": metodos_comb
        }

        if isinstance(raiz_comb, (float, int)):
            raices_estimadas.append(raiz_comb)

    graficar_funcion(f, xmin, xmax, pasos=100000, raices=raices_estimadas, archivo_guardado="grafica_raices.png")

    return resultados
