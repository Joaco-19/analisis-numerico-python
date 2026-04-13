import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftfreq
import pandas as pd  

# Guardo la ruta absoluta del archivo para usar rutas relativas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Cargar señales
# Función para leer los archivos de señales EEG y convertirlos a arrays de floats
def cargar_senal(nombre_archivo):
    ruta = os.path.join(BASE_DIR, nombre_archivo)
    with open(ruta, "r") as file:
        return np.array([float(line.strip()) for line in file])

# Cargo las tres señales desde la carpeta 'datos'
senal_sana = cargar_senal("datos/Signal_1.txt")
senal_interictal = cargar_senal("datos/Signal_2.txt")
senal_convulsion = cargar_senal("datos/Signal_3.txt")

# Defino la frecuencia de muestreo y genero el vector de tiempo
fs = 173.61  
n = len(senal_sana) #longitud señal
t = np.linspace(0, n/fs, n)

# INCISO 1: Filtro pasa bajos
# Aplico un filtro pasa bajos de 30 Hz (orden 5) para eliminar ruido de alta frecuencia
def filtrar_senal(senal, cutoff=30, orden=5):
    b, a = butter(orden, cutoff / (0.5 * fs), btype='low')
    return filtfilt(b, a, senal)

# Filtro cada una de las señales
senal_sana_filtrada = filtrar_senal(senal_sana)
senal_interictal_filtrada = filtrar_senal(senal_interictal)
senal_convulsion_filtrada = filtrar_senal(senal_convulsion)

# Grafico las señales filtradas
plt.figure(figsize=(15, 4))
plt.subplot(1, 3, 1)
plt.plot(t, senal_sana_filtrada)
plt.title("Señal Sana - Filtrada")
plt.xlabel("Tiempo [s]")

plt.subplot(1, 3, 2)
plt.plot(t, senal_interictal_filtrada)
plt.title("Señal Interictal - Filtrada")
plt.xlabel("Tiempo [s]")

plt.subplot(1, 3, 3)
plt.plot(t, senal_convulsion_filtrada)
plt.title("Señal Convulsión - Filtrada")
plt.xlabel("Tiempo [s]")

plt.suptitle("Inciso 1: Señales filtradas con pasa bajos (30 Hz)")
plt.tight_layout()
plt.show()

# INCISO 2: FFT
# Función para obtener el espectro de potencia usando la FFT
def obtener_fft(senal):
    N = len(senal)
    fft_vals = np.abs(fft(senal))**2  # Calculo potencia espectral
    freqs = fftfreq(N, 1/fs)
    mask = freqs >= 0  # Me quedo con frecuencias positivas
    return freqs[mask], fft_vals[mask]

# Aplico FFT a las señales filtradas
freq_sana, fft_sana = obtener_fft(senal_sana_filtrada)
freq_interictal, fft_interictal = obtener_fft(senal_interictal_filtrada)
freq_convulsion, fft_convulsion = obtener_fft(senal_convulsion_filtrada)

# Grafico el espectro de frecuencia de cada señal
plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plt.plot(freq_sana, fft_sana)
plt.title("FFT - Sana")
plt.xlabel("Frecuencia [Hz]")

plt.subplot(1, 3, 2)
plt.plot(freq_interictal, fft_interictal)
plt.title("FFT - Interictal")
plt.xlabel("Frecuencia [Hz]")

plt.subplot(1, 3, 3)
plt.plot(freq_convulsion, fft_convulsion)
plt.title("FFT - Convulsión")
plt.xlabel("Frecuencia [Hz]")

plt.suptitle("Inciso 2: Espectros de frecuencia (FFT)")
plt.tight_layout()
plt.show()

# INCISO 3: Potencia por banda
# Defino los rangos de frecuencia de cada banda cerebral
bands = {
    "Delta (0.5–4 Hz)": (0.5, 4),
    "Theta (4–8 Hz)": (4, 8),
    "Alpha (8–13 Hz)": (8, 13),
    "Beta (13–30 Hz)": (13, 30),
    "Gamma (30–40 Hz)": (30, 40)
}

# Función para calcular la potencia en una banda específica
def potencia_por_banda(freqs, fft_vals, fmin, fmax):
    mask = (freqs >= fmin) & (freqs <= fmax)
    return np.sum(fft_vals[mask])

# Calculo la potencia por banda para cada señal
def calcular_potencias_por_senal(freqs, fft_vals):
    return {nombre: potencia_por_banda(freqs, fft_vals, *rango) for nombre, rango in bands.items()}

potencias_sana = calcular_potencias_por_senal(freq_sana, fft_sana)
potencias_interictal = calcular_potencias_por_senal(freq_interictal, fft_interictal)
potencias_convulsion = calcular_potencias_por_senal(freq_convulsion, fft_convulsion)

# Muestro los resultados en una tabla con Pandas
df_potencias = pd.DataFrame({
    "Sana": potencias_sana,
    "Interictal": potencias_interictal,
    "Convulsión": potencias_convulsion
})

print("\nInciso 3: Potencia espectral por banda (con Pandas)")
print(df_potencias.round(2))

# También muestro la tabla como imagen
fig, ax = plt.subplots(figsize=(6, 3))
ax.axis('tight')
ax.axis('off')

tabla = ax.table(cellText=df_potencias.round(2).values,
                 colLabels=df_potencias.columns,
                 rowLabels=df_potencias.index,
                 cellLoc='center',
                 loc='center')

tabla.scale(1.2, 1.5)
plt.title("Inciso 3: Potencia espectral por banda en (µV)²", pad=10, loc='center')
plt.tight_layout()
plt.show()

# INCISO 4: Autocorrelación
# Función para calcular la autocorrelación normalizada
def autocorrelacion(senal):
    n = len(senal)
    return np.correlate(senal - np.mean(senal), senal - np.mean(senal), mode='full') / n

# Calculo la autocorrelación de cada señal
auto_sana = autocorrelacion(senal_sana_filtrada)
auto_interictal = autocorrelacion(senal_interictal_filtrada)
auto_convulsion = autocorrelacion(senal_convulsion_filtrada)
lags = np.arange(-n + 1, n)

# Grafico la autocorrelación de las tres señales
plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
plt.plot(lags, auto_sana)
plt.title("Autocorrelación - Sana")
plt.xlabel("Desfase")

plt.subplot(1, 3, 2)
plt.plot(lags, auto_interictal)
plt.title("Autocorrelación - Interictal")
plt.xlabel("Desfase")

plt.subplot(1, 3, 3)
plt.plot(lags, auto_convulsion)
plt.title("Autocorrelación - Convulsión")
plt.xlabel("Desfase")

plt.suptitle("Inciso 4: Autocorrelación de las señales")
plt.tight_layout()
plt.show()