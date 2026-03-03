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
# ALTO_SEN1 = 4.5
# BAJO_SEN1 = 0.25
# ALTO_SEN2 = 4.3
# BAJO_SEN2 = 0.4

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
        # ax[0][i].set_xticks([])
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
║ POSICIÓN, VELOCIDAD Y ACELERACIÓN                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# TODO: estoy haciendo pruebas acá, me da cualquier cosa el código que saqué de los colabs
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

def calcularVelocidad(señal):
    np.diff(tiempos_flancos)

    tiempos = señal[:,0]
    # Elimino último y primer flanco (correspondientes al "inicio/fin" de la plancha
    I_flancos = indices_flancos(señal,separados=False)[1:-1]
    tiempos_flancos = np.array([tiempos[I_flancos[i]]-tiempos[I_flancos[i-1]] for i in range(1,len(I_flancos),2)])
    velocidades = L_MUESCAS/tiempos_flancos

    plt.plot(tiempos[[I_flancos[i] for i in range(0,len(I_flancos),2)]], velocidades)


# %%
señal = datos['a']['500hz'][:,[0,1]]
a, b = autoRango(datos['a']['500hz'][:,[0,1]])
tiempo = señal[:,0]
senal = señal[:,1]

delta = np.diff(senal)

#Vamos a asumir que la derivada la calculamos en el medio. Es esta una buena aproximación?
#Tenemos el problema que vamos a calcular la velocidad instantánea. Ref al paper que subió Joaquin.
tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2

# Vamos a detectar los cambios abruptos en la señal.
flancos = np.where(np.abs(delta) > 2)[0]

# Usar tiempo promedio entre puntos donde ocurre el salto
tiempo_flancos = tiempo_promedio[flancos]

# Ahora para calcular la velocidad solamente tenemos que calcular el intervalo
# de tiempo entre dos picos.

# Calcular intervalos entre picos consecutivos
intervalos = np.diff(tiempo_flancos)

# Si las franjas son todas iguales:
ancho_franja = 0.5
err_ancho_franja = 0.001

err_relat_ancho_franja = err_ancho_franja / ancho_franja

# Error del
err_tiempo = tiempo[1] - tiempo[0]
err_rel_tiempo = err_tiempo/intervalos


# Graficar error

# Calcular velocidades
velocidades = ancho_franja / intervalos
tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2

# Calcular error de la velocidad
err_velocidad = np.zeros_like(velocidades)
# err_velocidad = velocidades * np.sqrt((err_ancho_franja / ancho_franja)**2 + (err_tiempo / intervalos)**2)
print(err_velocidad/velocidades)

# Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos

plt.errorbar(tiempo_medio_flancos, velocidades,yerr=err_velocidad)
plt.xlabel(r"$t/\mathrm{s}$")
plt.ylabel(r"$v/\mathrm{m\,s^{-1}}$")


# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR UN MODELO                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
