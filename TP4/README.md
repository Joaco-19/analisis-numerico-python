💧 Trabajo Práctico 4: Análisis de Gotas y Ángulo de Contacto

Este proyecto resuelve los incisos 1, 2 y 3 del TP4, y se enfoca en el procesamiento de imágenes para el análisis morfológico de gotas de fluido.

El código extrae parámetros físicos y geométricos a partir de imágenes reales, evaluando variables críticas como el ángulo de contacto, la altura, el perímetro, y la energía cinética de la gota.

📂 Estructura del proyecto

main.py: Script principal que coordina los tres ejercicios y centraliza los resultados.

ejercicio1.py: Módulo de procesamiento de imágenes (OpenCV). Se encarga de la extracción de los contornos de las gotas, el cálculo de sus centroides y el ajuste referencial de la altura.

ejercicio2.py: Ajuste matemático de los contornos detectados utilizando polinomios y splines. Realiza el cálculo de los ángulos de contacto y grafica la evolución de la gota en el tiempo.

ejercicio3.py: Análisis de variables físicas auxiliares (perímetros, factor de esparcimiento, variaciones de altura y centros) y estimación de la energía cinética del fluido.

🛠️ Requisitos

Instalá todas las dependencias necesarias ejecutando:

pip install -r requerimientos.txt


Librerías utilizadas:

numpy: Cálculo numérico vectorial.

matplotlib: Graficación y visualización de la evolución temporal.

scipy.interpolate: Generación de splines para el ajuste de curvas en los bordes de la gota.

opencv-python (cv2): Procesamiento de imágenes, binarización y detección automática de contornos.

🚀 Cómo ejecutar

Para ejecutar el análisis completo de las imágenes, utilizá:

python main.py


Autor: Joaquín Sánchez