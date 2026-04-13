💧 Trabajo Práctico 5: Geometría y Dinámica de Gotas

Este proyecto resuelve los incisos 1 y 2 del Trabajo Práctico N°5, centrado en el análisis geométrico y dinámico de gotas mediante métodos numéricos en Python.

El objetivo es calcular el volumen y área superficial de la gota a partir de sus contornos, y modelar la dinámica del centro de masa utilizando ecuaciones diferenciales ordinarias con distintos métodos de integración. Además, se incluye la corrección del cálculo del ángulo de contacto del TP4, que mejora la precisión de los contornos utilizados.

📂 Estructura del proyecto

main.py: Script principal que coordina la ejecución de los módulos del TP5 y muestra los resultados consolidados.

ejercicio1.py: Reutilizado del TP4; realiza el procesamiento de imágenes, extracción de contornos y cálculo del centro de masa de la gota.

TP5ejercicio1.py: Obtiene el perfil de media gota y calcula el volumen y el área superficial aplicando los métodos de integración de Simpson y Trapecio sobre ajustes polinomiales y splines. Genera gráficas comparativas.

TP5ejercicio2.py: Modela la dinámica del centro de masa mediante un sistema oscilatorio amortiguado, resolviendo la ecuación diferencial con distintos métodos numéricos (Taylor orden 3, Runge-Kutta 45 y Adams-Bashforth-Moulton). Incluye optimización de parámetros k y c.

🛠️ Requisitos

Asegurate de tener Python 3.x instalado. Instalá las dependencias ejecutando:

pip install -r requerimientos.txt


Librerías utilizadas:

numpy: Cálculo numérico y manejo de arrays vectorizados.

matplotlib: Generación de gráficos y visualización de resultados.

scipy.interpolate: Ajuste de curvas mediante splines unidimensionales.

scipy.integrate: Métodos de integración numérica (trapecio, Simpson y solve_ivp).

scipy.optimize: Optimización de parámetros dinámicos (minimización de funciones de costo).

time y os: Medición de tiempos de ejecución y manejo de rutas.

🚀 Cómo ejecutar

Para correr el proyecto completo, simplemente ejecutá:

python main.py


Autor: Joaquín Sánchez