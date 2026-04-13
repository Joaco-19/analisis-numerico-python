🕵️‍♂️ Trabajo Práctico 2: Esteganografía y Procesamiento de Imágenes

Este proyecto se centra en la aplicación de técnicas de esteganografía para el ocultamiento de información dentro de imágenes digitales mediante análisis numérico.

Se implementan metodologías tanto en el dominio espacial como en el dominio de las frecuencias, evaluando la calidad de las imágenes resultantes mediante la métrica PSNR.

📂 Estructura del proyecto

main.py: Script principal que ejecuta y coordina las 3 partes del trabajo práctico.

parte1.py: Implementación de la técnica LSB (Least Significant Bit) para la ocultación de mensajes de texto.

parte2.py: Esteganografía en el dominio de las frecuencias utilizando la Transformada de Fourier 2D (TF2D) para insertar marcas/signos.

parte3.py: Variación de esteganografía con TF2D incorporando el parámetro δ y cálculo del PSNR para medir la distorsión.

Nota: Para la correcta ejecución, las imágenes originales (Foto.jpg e ImagenOculta.jpg) deben estar en la misma carpeta que los scripts, asegurando que la imagen original tenga un tamaño mayor a la que se desea ocultar.

🛠️ Requisitos

Instalá las dependencias requeridas ejecutando:

pip install -r requerimientos.txt


🚀 Cómo ejecutar

Ejecutá el archivo principal con el siguiente comando:

python main.py


📊 Resultados

Las imágenes generadas (tanto estego-imágenes como imágenes recuperadas) se guardarán automáticamente en el directorio resultados/. Además, el programa desplegará ventanas interactivas utilizando matplotlib para la visualización inmediata.

Autor: Joaquín Sánchez