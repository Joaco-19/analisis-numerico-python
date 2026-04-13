import incisoA
import incisoB #as incisoB # Alias para no romper el resto del código
import incisoC
import incisoD
import incisoE
import incisoF
import time

def main():
    print("=== TP06 Ejecución Completa ===")
    t0 = time.time()
    
    try:
        # Inciso A
        incisoA.ejecutar_incisoA()
        print("-" * 60)
        
        # Inciso B 
        incisoB.ejecutar_incisoB()
        print("-" * 60)
        
        # Inciso C
        incisoC.ejecutar_incisoC()
        print("-" * 60)
        
        # Inciso D
        incisoD.ejecutar_incisoD()
        print("-" * 60)
        
        # Inciso E
        incisoE.ejecutar_incisoE()
        print("-" * 60)
        
        # Inciso F
        incisoF.ejecutar_incisoF()
        
    except Exception as e:
        print(f"\nERROR DURANTE LA EJECUCIÓN: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n=== Fin. Tiempo Total: {time.time()-t0:.2f}s ===")

if __name__ == "__main__":
    main()