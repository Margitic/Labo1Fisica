# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# NOTE: Si añaden una función a .funciones.py, hay que cargarla por acá!
# Funciones varias
from funciones import lector, importarDatos, _derivada, indices_flancos, autoRango, digitalización, intercalar
# Funciones gráficas
from funciones import mostrar_señal, mostrar_señales_y_flancos_por_sensor
# %% Constantes
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Longitud de muescas de la rejilla (en orden de aparición siguiendo ->)
L_MUESCAS = np.array([0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.006])
L_ESPACIOS = np.ones(len(L_MUESCAS)+1)*0.006
L_TODOS = intercalar(L_ESPACIOS,L_MUESCAS)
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

# Esto es para ver las frecuencias que nos sirven
# Deben obtenerse 28 flancos por sensor (13 muescas + 14 espacios entre muescas + 1)
# , de otra forma, la tasa de muestreo es insuficiente
n_flancos = {'Sensor 1': {}, 'Sensor 2': {}}
for sensor in [1,2]:
    for serie in SERIES:
        if serie not in n_flancos:
            n_flancos[f'Sensor {sensor}'][serie] = {}
        
        for frecuencia in list(datos[serie].keys()):
            if frecuencia not in n_flancos:
                n_flancos[f'Sensor {sensor}'][serie][frecuencia] = {}
            
            flancos = indices_flancos(datos[serie][frecuencia][:,[0,sensor]], separados=False)
            n_flancos[f'Sensor {sensor}'][serie][frecuencia] = len(flancos)

            # print(f'{serie}, {frecuencia} --> {len(flancos)} flancos detectados')

# True si detecta todos los 28 flancos en ambos sensores
detecta_flancos = pd.DataFrame(n_flancos['Sensor 1']).eq(28) & pd.DataFrame(n_flancos['Sensor 2']).eq(28)

print("¿Se detectan correctamente los flancos?")
print(detecta_flancos)
datasets_validos = pd.DataFrame(datos)[detecta_flancos]

# Datos ahora son solos los datasets donde se detectan todos los flancos.
datos = {idx: row.dropna().to_dict() for idx, row in datasets_validos.T.iterrows()}

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR SEÑALES                                                            ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# %%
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
# Tiene 13 muescas + 14 espacios + 1 = 28 flancos de activación

# def calcularPosicion(señal):
#     pass

def calcularVelocidad(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2
    # t_1  t_2  t_3 ... t_n-1 t_n 
    #   t*_1 t*_2   ...   t_n-1
    # (mismo inicio)

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=False)

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    # Si las franjas son todas iguales:
    ancho_franja = 0.005
    err_ancho_franja = 0.001

    err_relat_ancho_franja = err_ancho_franja / ancho_franja

    # Error del
    err_tiempo = tiempo[1] - tiempo[0]
    err_rel_tiempo = err_tiempo/intervalos

    # Calcular velocidades
    # velocidades = ancho_franja / intervalos
    # Probando variaciones en anchos de la rejilla
    anchos = intercalar(np.ones(14)*0.005, np.ones(13)*0.005)
    # anchos[-1] = 0.01
    velocidades = anchos / intervalos

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2
    # Calcular error de la velocidad
    err_velocidad = np.zeros_like(velocidades)
    # err_velocidad = velocidades * np.sqrt((err_ancho_franja / ancho_franja)**2 + (err_tiempo / intervalos)**2)

    # Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos
    plt.plot(tiempo_medio_flancos, velocidades)

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    margen = 0.004
    ymin = np.round(np.min(velocidades), 3) - margen
    ymax = np.round(np.max(velocidades), 3) + margen
    plt.ylim(ymin, ymax)
    # plt.errorbar(tiempo_medio_flancos, velocidades,yerr=err_velocidad, fmt='.')
    plt.xlabel(r"Tiempo (s)")
    plt.ylabel(r"Velocidad $(V/\mathrm{m\,s^{-1}}$)")

#     # Elimino último y primer flanco (correspondientes al "inicio/fin" de la plancha
#     I_flancos = indices_flancos(señal,separados=False)[1:-1]
#     tiempo_flancos = np.array([tiempos[I_flancos[i]]-tiempos[I_flancos[i-1]] for i in range(1,len(I_flancos),2)])
#     velocidades = L_MUESCAS/tiempo_flancos

#     plt.plot(tiempos[[I_flancos[i] for i in range(0,len(I_flancos),2)]], velocidades)

señal = datos['a']['500hz'][:,[0,1]]
a, b = autoRango(datos['b']['500hz'][:,[0,1]])

calcularVelocidad(señal)

# ------------GRAFICO SEÑAL VELOCIDAD ACELERACION

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR UN MODELO                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
