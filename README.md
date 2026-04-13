<div align="center">
<h1>🔬 Laboratorio de Análisis Numérico</h1>
<p><i>Implementaciones en Python de métodos numéricos, procesamiento de imágenes y modelado de sistemas físicos.</i></p>
</div>

📝 Sobre este repositorio

Este repositorio compila una serie de Trabajos Prácticos desarrollados para la cátedra de Análisis Numérico. El objetivo principal de estos proyectos es aplicar métodos matemáticos y algoritmos computacionales para la resolución de problemas físicos y de ingeniería, utilizando Python como herramienta principal.

Cada carpeta contiene el código fuente, los informes técnicos detallados, los enunciados originales y las instrucciones de ejecución específicas.

🗂️ Índice de Trabajos Prácticos

A continuación, se detalla el contenido de cada proyecto (podés entrar a cada carpeta para ver más detalles):

📁 TP 1 y 2: Procesamiento de Señales y Esteganografía

Objetivo: Ocultamiento de información en imágenes (Esteganografía).

Métodos: Técnica LSB (Least Significant Bit) para texto y Transformada de Fourier 2D (TF2D) para inserción de marcas de agua / signos. Evaluación de calidad mediante PSNR.

Tecnologías: numpy, matplotlib.

📁 TP 3: Búsqueda de Raíces y Ecuación de Van der Waals

Objetivo: Resolución de ecuaciones no lineales aplicadas a termodinámica (Cálculo de volumen molar de CO₂).

Métodos: Método de Taylor (2da derivada) combinado con el Método de la Bisección. Derivación simbólica automática.

Tecnologías: numpy, sympy, scipy.constants.

📁 TP 4: Procesamiento de Imágenes y Análisis de Gotas

Objetivo: Análisis del ángulo de contacto y factores de esparcimiento de gotas a partir de imágenes reales.

Métodos: Extracción de contornos, cálculo de centroides, ajuste de curvas mediante polinomios y splines. Estimación de energía cinética.

Tecnologías: OpenCV (cv2), numpy, scipy.interpolate.

📁 TP 5: Geometría y Dinámica de Gotas (EDOs)

Objetivo: Cálculo de volumen/área superficial y modelado del centro de masa de una gota como un sistema oscilatorio amortiguado.

Métodos: Integración numérica (Simpson y Trapecio). Resolución de Ecuaciones Diferenciales Ordinarias (EDOs) mediante Taylor (orden 3), Runge-Kutta (RK45) y Adams-Bashforth-Moulton. Optimización de parámetros físicos.

Tecnologías: scipy.integrate (solve_ivp), scipy.optimize.

📁 TP 6: Transporte en Medios Porosos (Ecuación de Richards)

Objetivo: Modelización de la difusión no lineal de líquidos (Ecuación de Richards).

Métodos: Método de Diferencias Finitas (FDM) en 1D (Crank-Nicolson) y 2D (esquema explícito). Validación mediante la Transformación de Boltzmann (Shooting Method con integrador Radau). Análisis de anisotropía y simetría radial.

Tecnologías: numpy, scipy (Radau), pandas.

🛠️ Instalación y Requisitos Generales

Para ejecutar los scripts de cualquier trabajo práctico, se requiere Python 3.x.

Clonar el repositorio:

git clone [https://github.com/Joaco-19/analisis-numerico-python.git](https://github.com/Joaco-19/analisis-numerico-python.git)


Instalar las dependencias generales:

pip install numpy pandas matplotlib scipy sympy opencv-python


(Nota: Cada TP incluye su propio requerimientos.txt e instrucciones de ejecución detalladas en su carpeta correspondiente).