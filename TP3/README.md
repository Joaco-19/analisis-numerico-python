🧮 Trabajo Práctico 3: Búsqueda de Raíces y Ecuaciones No Lineales

Este proyecto resuelve los incisos 1 y 2 del TP3 de Análisis Numérico. El objetivo principal es la implementación y combinación de métodos numéricos para encontrar raíces de funciones y aplicar estos conceptos a problemas de termodinámica real.

Se aplica la Ecuación de Van der Waals para estimar el volumen molar del CO₂ bajo condiciones específicas de presión y temperatura.

📂 Estructura del proyecto

main.py: Script principal que ejecuta ambos incisos y consolida los resultados.

inciso1.py: Implementación del Método de Taylor (utilizando hasta la 2da derivada) y su combinación con el Método de Bisección para asegurar la convergencia en la búsqueda de raíces.

inciso2.py: Aplicación práctica de los métodos de búsqueda de raíces para resolver la ecuación de estado de Van der Waals.

🛠️ Requisitos

Para instalar las dependencias necesarias, ejecutá:

pip install -r requerimientos.txt


Librerías utilizadas:

numpy: Cálculo numérico y manejo eficiente de arrays.

sympy: Cálculo y derivación simbólica automática.

matplotlib: Graficación y análisis visual de las funciones.

scipy.constants: Provisión de la constante universal de los gases ideales.

🚀 Cómo ejecutar

Para visualizar los resultados de ambos incisos, ejecutá:

python main.py


Autor: Joaquín Sánchez