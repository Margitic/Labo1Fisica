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
# Longitud de muescas de la rejilla (en orden de aparición siguiendo ->)
L_MUESCAS = np.array([0.00045, 0.00045, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005])
SERIES = ['a','b','c','d']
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

if not os.path.isdir("img"): 
    os.makedirs("img")  # Aseguramos que exista la carpeta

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
# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR SEÑALES                                                            ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
def mostrar_señales_y_flancos_por_sensor(señales, visible=True):
    """
        Mostrar las señal y flancos de una serie de sensores
    """
    # Cambiar según se muestre bajada ó subida (bajada umbral negativo)
    tiempo = señales[:,0]
    
    UMBRAL = 300

    fig, ax = plt.subplots(2,2, figsize=(10,8), 
                        #    sharex=True,
                        layout='constrained')
    
    n_señales = señales.shape[1] - 1

    for i, I_sensor in zip([0,1],list(range(n_señales,0,-1))):

        tension = señales[:,I_sensor]

        a, b = autoRango(señales[:,[0,I_sensor]])

        # Cálculo de derivada
        derivada = _derivada(señales[:,[0,I_sensor]])

        # Extraigo INDICES de flancos
        I_flancos = indices_flancos(señales[:,[0,I_sensor]], separados=False)

        # Busco los tiempos de esos índices
        tiempos_flancos = tiempo[:-1][I_flancos]

        # Grafico tensión en función del tiempo
        ax[0][i].plot( tiempo[a:b], tension[a:b] , '.-')
        # plt.xlabel('tiempo [s]')
        if i == 0:
            ax[0][i].set_ylabel('Tensión (V)', fontsize=14)

        # Agrego puntitos en los tiempos de flanco detectados del primer subplot
        ax[0][i].plot( tiempos_flancos , tension[:-1][I_flancos] , 'o', label='flancos detectados')
        ax[0][i].set_title(f'Sensor {I_sensor}', color='red', fontsize=16)
        
        # Guardar límites del eje X
        xlim = ax[0][i].get_xlim()
        
        ax[0][i].grid(True,ls=':')
        

        # Grafico la derivada y el umbral+
        ax[1][i].plot( tiempo[:-1][a:b], derivada[a:b], '.-' , label='derivada')
        ax[1][i].axhline(UMBRAL, color='red', ls='--', label='umbral')
        ax[1][i].axhline(-UMBRAL, color='red', ls='--')

        # Agrego puntitos en los tiempos de flanco detectados
        ax[1][i].plot( tiempos_flancos , derivada[I_flancos] , 'o', label='flancos detectados')

        ax[1][i].set_xlabel('Tiempo (s)', fontsize=14)

        if i == 0:
            ax[1][i].set_ylabel('Derivada (V/s)', fontsize=14)
        
        ax[1][i].set_xlim(xlim)
        ax[1][i].legend()
        ax[1][i].grid(True,ls=':')

        fig.align_ylabels()

    if visible:
        plt.close(fig)
        return fig
    else:
        return None

for serie in SERIES:
    for frecuencia in list(datos[serie].keys()):
        fig = mostrar_señales_y_flancos_por_sensor(datos[serie][frecuencia])
        fig.savefig(f'img/señales_y_flancos-{serie}_{frecuencia}.png')

# %%
# Mostrar los flancos de bajada es más interesante en este caso
# print('------------------[sensor 1]------------------\n')
# print('Tiempos de flancos de bajada')
# print(tiempos_bajada)
# print('\n')
# Me fijo las diferencias
# print('Diferencia de tiempos de flancos de subida')
# print( np.diff(tiempos_bajada))


###############################################################

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ POSICIÓN                                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
#      Objeto      --->         Señal
#  -------------       ----   -   -   -   ---- 
# | | | | | | | |          | | | | | | | |
#  -------------   --->    | | | | | | | | 
# | | | | | | | |          | | | | | | | |
#  -------------            -   -   -   - 
# Tiene 13 muescas
# Calcular distancia entre puntos

def calcularPosicion(señal):
    pass

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR UN MODELO                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ VELOCIDAD Y ACELERACIÓN                                                     ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║                                                                             ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""