import numpy as np
from scipy.constants import R
from inciso1 import metodo_taylor, metodo_combinado

def van_der_waals(v, P, T, a, b):
    return (P + a / v**2) * (v - b) - R * T

def d_vdw(v, P, T, a, b):
    return -2 * a * (v - b) / v**3 + (P + a / v**2)

def d2_vdw(v, P, T, a, b):
    return 6 * a * (v - b) / v**4 - 4 * a / v**3

def resolver_inciso2(P, T, a, b, metodo='taylor', intervalo=(1e-5, 1e-1), x0=1e-3):
    f = lambda v: van_der_waals(v, P, T, a, b)
    df = lambda v: d_vdw(v, P, T, a, b)
    d2f = lambda v: d2_vdw(v, P, T, a, b)

    if metodo == 'taylor':
        raiz, pasos, errores, orden = metodo_taylor(f, df, d2f, x0)
        return {
            "raiz": raiz,
            "iteraciones": len(pasos) - 1,
            "error_final": errores[-1] if errores else None,
            "orden": orden,
            "metodo_final": "Taylor"
        }

    elif metodo == 'combinado':
        raiz, pasos, metodos, errores, orden = metodo_combinado(f, df, d2f, *intervalo)
        return {
            "raiz": raiz,
            "iteraciones": len(pasos),
            "error_final": errores[-1] if errores else None,
            "orden": orden,
            "metodo_final": metodos[-1] if metodos else "Desconocido"
        }

    else:
        raise ValueError("Método no reconocido.")
