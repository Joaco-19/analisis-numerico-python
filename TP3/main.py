from inciso1 import resolver_inciso1
from inciso2 import resolver_inciso2

# === INCISO 1 ===
print("=== INCISO 1 ===")

# ACA SE PUEDE MODIFICAR LA FUNCION PARA PROBAR CON OTRAS
funcion = "(x - 1)**2 * (x - 3) * (x + 2)"
resultado1 = resolver_inciso1(funcion, xmin=None, xmax=None)

for i, (clave, datos) in enumerate(resultado1.items(), start=1):
    raiz = datos["raiz_combinado"]
    metodo_final = datos["metodos_combinado"][-1] if datos["metodos_combinado"] else "Desconocido"
    error_final = datos["errores_combinado"][-1] if datos["errores_combinado"] else None
    orden = datos["orden_convergencia_taylor"]
    iter_taylor = datos["iteraciones_taylor"]
    iter_comb = datos["iteraciones_combinado"]

    print(f"Raíz {i}:")
    print(f"  Valor estimado:           {raiz:.10f}")
    print(f"  Método final utilizado:   {metodo_final}")
    print(f"  Iteraciones (Taylor):     {iter_taylor}")
    print(f"  Iteraciones (Combinado):  {iter_comb}")
    print(f"  Error final absoluto:     {error_final:.2e}" if error_final is not None else "  Error final:              No disponible")
    print(f"  Orden de convergencia:    {orden:.4f}" if orden is not None else "  Orden de convergencia:    No disponible")
    print("-" * 50)

# === INCISO 2 ===
print("\n=== INCISO 2 ===")
a_CO2 = 0.364  # atm·L²/mol² (convertido a SI)
b_CO2 = 4.27e-5  # m³/mol
T = 200  # K

def mostrar_resultado(desc, resultado):
    print(f"{desc}")
    print(f"  Volumen molar estimado:     {resultado['raiz']:.6e} m³/mol")
    print(f"  Iteraciones:                {resultado['iteraciones']}")
    print(f"  Método final utilizado:     {resultado['metodo_final']}")
    if resultado['error_final'] is not None:
        print(f"  Error final absoluto:       {resultado['error_final']:.2e}")
    else:
        print(f"  Error final absoluto:       No disponible")
    if resultado['orden'] is not None:
        print(f"  Orden de convergencia:      {resultado['orden']:.4f}")
    else:
        print(f"  Orden de convergencia:      No disponible")
    print("-" * 60)

# Presión 5 MPa, solo Taylor
r1 = resolver_inciso2(P=5e6, T=T, a=a_CO2, b=b_CO2, metodo='taylor', x0=1e-3)
mostrar_resultado("P = 5 MPa (Taylor)", r1)

# Presión 0.5 MPa, solo Taylor
r2 = resolver_inciso2(P=0.5e6, T=T, a=a_CO2, b=b_CO2, metodo='taylor', x0=1e-2)
mostrar_resultado("P = 0.5 MPa (Taylor)", r2)

# Presión 0.5 MPa, combinado
r3 = resolver_inciso2(P=0.5e6, T=T, a=a_CO2, b=b_CO2, metodo='combinado')
mostrar_resultado("P = 0.5 MPa (Combinado)", r3)
