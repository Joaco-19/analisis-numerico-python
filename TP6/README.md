🌊 Trabajo Práctico 6: Transporte en Medios Porosos

Este proyecto se centra en la modelización del transporte de líquidos en medios porosos, un fenómeno gobernado por la Ecuación de Richards.

El objetivo es resolver numéricamente la difusión no lineal utilizando el Método de Diferencias Finitas (FDM) en 1D y 2D, validando los resultados mediante la Transformación de Boltzmann y analizando el comportamiento en diferentes geometrías (circular y elíptica).

📂 Estructura del proyecto

main.py: Script principal que integra y ejecuta los módulos del TP6 en orden, mostrando resultados consolidados.

incisoA.py: Resuelve la ecuación lineal del calor en 1D mediante el esquema implícito de Crank-Nicolson y valida contra la solución analítica gaussiana.

incisoB.py: Implementa la ecuación de Richards (no lineal) y la valida mediante la transformación de Boltzmann (ODE) utilizando un método de disparo (Shooting Method) e integrador Radau. Compara modelos de Van Genuchten y Brooks-Corey.

incisoC.py: Implementa un solver 2D explícito para verificar el orden de convergencia espacial cuadrático del método.

incisoD.py: Compara la difusión de una gota circular modelada en coordenadas radiales (1D) versus coordenadas cartesianas (2D), validando simetría.

incisoE.py: Simula la difusión de una gota con condición inicial elíptica para analizar la evolución geométrica y efectos de anisotropía.

incisoF.py: Ejecuta simulaciones representativas de todos los casos para medir y tabular los costos computacionales (tiempo, nodos y pasos).

🛠️ Requisitos

Instalar las dependencias necesarias mediante el siguiente comando:

pip install -r requerimientos.txt


Librerías utilizadas:

numpy: Cálculo numérico, manejo de arrays y operaciones matriciales.

matplotlib: Visualización de resultados, perfiles 1D y mapas de calor 2D.

scipy: Solvers avanzados para ecuaciones diferenciales (Radau) y funciones de interpolación.

pandas: Tabulación y exportación de los datos de costos computacionales.

🚀 Cómo ejecutar

Para ejecutar la suite completa de simulaciones:

python main.py


Autor: Joaquín Sánchez