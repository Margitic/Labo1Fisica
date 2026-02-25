# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

from numbers import Number
# NOTE: Si añaden una función a .funciones.py, hay que cargarla por acá!
from funciones import lector, importarDatos, _derivada, indices_flancos, autoRango, digitalización

# %% Constantes
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

#+-0.1 es suficiente para filtrar
ALTO_SEN1 = 4.5
BAJO_SEN1 = 0.25
ALTO_SEN2 = 4.3
BAJO_SEN2 = 0.4

# %% Cargar datasets
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ CARGA DE DATASETS                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Obter los nombres de los archivos
lista_datasets = os.listdir('./datasets')
lista_datasets.remove('preliminar')
lista_datasets.remove('prueba1')
datos = {}

# Cargar todos los datasets
for archivo in lista_datasets:
    
    # Tasa de muestreo
    tasa_muestreo = archivo.split('_')[1]
    # Serie por ángulo (a,b,c,d)
    serie = archivo[-1]

    if serie not in datos:
        datos[serie] = {}
    
    datos[serie][tasa_muestreo] = importarDatos(archivo)

# %% TODO lo que sigue ahora es para una sola serie de mediciones,
# para un solo sensor (el primero)

señal = datos['a']['150hz']
tiempo = señal[:,0]
tension = señal[:,1]

a, b = autoRango(señal[:,[0,1]])

# Cálculo de derivada
derivada = _derivada(señal[:,[0,1]])

# Extraigo INDICES de flancos
I_bajada , I_subida = indices_flancos(señal[:,[0,1]])

# Busco los tiempos de esos índices
tiempos_bajada = tiempo[:-1][I_bajada]
tiempos_subida = tiempo[:-1][I_subida]
# %%

# Mostrar los flancos de bajada es más interesante en este caso
print('------------------[sensor 1]------------------\n')
print('Tiempos de flancos de bajada')
print(tiempos_bajada)

print('\n')

# Me fijo las diferencias
print('Diferencia de tiempos de flancos de subida')
print( np.diff(tiempos_bajada) )

# %%
# Cambiar según se muestre bajada ó subida (bajada umbral negativo)
UMBRAL = -300
fig, axx = plt.subplots(2,1, figsize=(10,8), sharex=True, constrained_layout=True)
ax0, ax1 = axx

# Grafico tensión en función del tiempo
ax0.plot( tiempo[a:b], tension[a:b] , '.-')
# plt.xlabel('tiempo [s]')
ax0.set_ylabel('señal [V]')

# Grafico la derivada y el umbral
ax1.plot( tiempo[:-1][a:b], derivada[a:b], '.-' , label='derivada')
ax1.axhline(UMBRAL, color='red', ls='--', label='umbral')

# Agrego puntitos en los tiempos de flanco detectados
ax1.plot( tiempos_bajada , derivada[I_bajada] , 'o', label='flancos detectados')

ax1.set_xlabel('tiempo [s]')
ax1.set_ylabel('derivada [V/s]')
ax1.legend()

# Agrego puntitos en los tiempos de flanco detectados del primer subplot
ax0.plot( tiempos_bajada , tension[:-1][I_bajada] , 'o', label='flancos detectados')


for ax in axx:
  ax.grid(True,ls=':')

# plt.savefig('photogate_señal.png')
# plt.savefig('photogate_señal.svg')
###############################################################


