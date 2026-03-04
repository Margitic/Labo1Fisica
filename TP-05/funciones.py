# -*-coding:utf-8 -*-
"""
@File    :   funciones.py
@Time    :   2026/02/27 23:03:18
@Author  :   Alessia Lourdes Lima; Francisco Margitic; Juan Ignacio Bianchini
@Version :   1.0
@Desc    :   Funciones auxiliares.
"""

import numpy as np
import pandas as pd
from numbers import Number
import matplotlib.pyplot as plt
from ipywidgets import interact, IntSlider, FloatSlider, fixed, Button

# Función auxiliar para leer archivos con separador decimal=','
def lector(x):
    "Transforma las comas en puntos"
    return float(x.replace(',','.'))

# Función para importar archivo de dos columnas
def importarDatos(archivo: str):
    CARPETA = './datasets/'
    
    NUM_COLUMNAS = 3
    conversor = { num:lector for num in range(NUM_COLUMNAS) }
    
    datos = np.genfromtxt(CARPETA+archivo,skip_header=4,converters=conversor)

    return datos

def _derivada(señal: np.ndarray) -> np.ndarray:
    """"Derivada de la señal"""
    # Verifica que la señal tiene una serie (tiempo, tension) -> 2 columnas
    if señal.shape[1] != 2:
        raise ValueError("El arreglo debe tener dos columnas")

    return np.diff(señal[:,1])/np.diff(señal[:,0])

def indices_flancos(señal, separados = True):
    """"Detección de flancos. Retorna los índices en la señal original.
        Sí separadus=True, retorna los índices de los flancos de bajada y subida individualmente.
        Sí separados=False, retorna los índices de flancos combinados (ordenados).
    """
    UMBRAL = 300 # esto se debería de poder seleccionarse automáticamente

    # Cálculo de derivada
    derivada = _derivada(señal)

    # True si la derivada es menor que -umbral
    es_bajada = derivada < -UMBRAL
    # True si la derivada es mayor que el umbral
    es_subida = derivada > UMBRAL

    if separados:
        I_bajada = np.where(es_bajada)[0]
        I_subida = np.where(es_subida)[0]
        return I_bajada, I_subida    
    else:
        # True si la derivada es mayor o menor que ±umbra
        es_flanco = es_subida | es_bajada

        # Extraigo INDICES de flancos
        I_flancos = np.where(es_flanco)[0]
        return I_flancos

def autoRango(señal: np.ndarray) -> tuple[Number, Number]:
    """
    Recorta auotomáticamente la señal desde la primera hasta la última activación, por detección de flancos.
    """

    # Recordando que el sensor 1 se activa después que el sensor 2
    REDUNDANCIA = 10
    # Esto se puede seleccionar de forma inteligente:
    # la densidad de muestras por unidad de tiempo aumenta según la velocidad de muestreo
    # -> según la etiqueta se debería de poder calcular automáticamente en términos %

    # Extraigo INDICES de flancos
    I_flancos = indices_flancos(señal, separados=False)
    
    # Comprobar validez de los índices
    inicio = I_flancos[0] - REDUNDANCIA if I_flancos[0] - REDUNDANCIA > 0 else 0
    final = I_flancos[-1] + REDUNDANCIA if I_flancos[-1] + REDUNDANCIA < len(señal) else len(señal) - 1
    
    # print(f'Rango calculado -> Rango seguro')
    # print(f'({I_flancos[0]-REDUNDANCIA},{I_flancos[-1]+REDUNDANCIA}) -> ({inicio},{final})')

    rango = (inicio, final)

    return rango
    
# Función para convertir señal analógica a digital
def digitalización(señal):
    """
    Cuantización a nivel lógico de la tensión de la señal
    Detección por umbral:
    * (V > UMBRAL) -> True
    * (V <= UMBRAL) -> False
    """
    # No hay problemas con esto porque la tensión salta bruscamente (de ~0.5 a  ~4.2)
    UMBRAL = 2.5
    señal = pd.DataFrame(señal)
    # Si el valor es mayor a UMBRAL es True, de otra forma False
    señal_logica = señal.gt(UMBRAL)

    # Conserva la columna de tiempo original
    señal_logica[[0]] = señal[[0]]
    # Convierte el data frame a un ndarray
    return señal_logica.to_numpy()


def intercalar(a: np.array, b: np.array) -> np.array:
    """
        Intercala dos arrays: [a1,b1,a2,b2]
    """
    min_len = min(len(a), len(b))
    
    # Intercalar hasta el tamaño del menor array
    intercalado = np.empty(2*min_len, dtype=a.dtype)
    intercalado[0::2] = a[:min_len]
    intercalado[1::2] = b[:min_len]
    
    # Si los arrays tienen distinto largo, añadir el resto
    if len(a) > min_len:
        intercalado = np.concatenate([intercalado, a[min_len:]])
    elif len(b) > min_len:
        intercalado = np.concatenate([intercalado, b[min_len:]])
    
    return intercalado
    # ¿Porqué una función?
    # Esto es para probar un ajuste de longitudes de los espacios entre muescas L_ESPACIOS
    # Parecen que afectan mucho a la medición de la velocidad,
    # talque al graficar tiempo x velocidad  se obtiene un gráfico que oscila con picos
    # -> hay que "aplanar esas oscilaaciones" -> encontrar una distancia que 
    # reduzca la brusquedad del cambio en la velocidad -> encontrar el o los L_ESPACIOS

def mostrar_señal(señal, explorar=True):
    a,b = autoRango(señal)
    def _mostrar_señal(señal, a,b):
        tiempo = señal[:,0]
        tension = señal[:,1]
        rango = (a,b)
        plt.plot(tiempo[rango[0]:rango[1]],tension[rango[0]:rango[1]], '-')
        plt.xlabel('Tiempo (s)', fontsize=14)
        plt.ylabel('Tensión (V)', fontsize=14)
        plt.grid()

    if explorar:
        # Pasas la func. y los parámetros
        interact(
            _mostrar_señal,
            señal=fixed(señal),
            a=IntSlider(min=0, max=len(señal)-1, step=1,value=a, description="Límite inferior"),
            b=IntSlider(min=0, max=len(señal)-1, step=1, value=b, description="Límite superiro")
        )
    else:
        _mostrar_señal(señal, a, b)

# %%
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
        ax[0][i].set_xticks([])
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


#---------
# %%
# %%
# from ipywidgets import IntSlider, Button, HBox, VBox, fixed, interactive_output
# from IPython.display import display
# import matplotlib.pyplot as plt

# def mostrar_señal(señal, explorar=True):
#     a, b = autoRango(señal)
#     a, b = int(a), int(b)

#     def _mostrar_señal(señal, inicio, ancho):
#         fin = min(inicio + ancho, len(señal)-1)
#         tiempo = señal[:,0]
#         tension = señal[:,1]

#         plt.figure()
#         plt.plot(tiempo[inicio:fin], tension[inicio:fin], '-')
#         plt.xlabel('Tiempo (s)', fontsize=14)
#         plt.ylabel('Tensión (V)', fontsize=14)
#         plt.grid()

#     if explorar:

#         ancho_inicial = b - a

#         slider_ancho = IntSlider(
#             min=10,
#             max=len(señal),
#             step=1,
#             value=ancho_inicial,
#             description="Ancho"
#         )

#         slider_inicio = IntSlider(
#             min=0,
#             max=len(señal)-ancho_inicial,
#             step=1,
#             value=a,
#             description="Inicio"
#         )

#         # Ajustar límites cuando cambia el ancho
#         def actualizar_limites(change):
#             slider_inicio.max = len(señal) - slider_ancho.value

#         slider_ancho.observe(actualizar_limites, names='value')

#         boton_reset = Button(description="AutoRango")

#         def resetear(_):
#             a_new, b_new = autoRango(señal)
#             a_new, b_new = int(a_new), int(b_new)
#             slider_ancho.value = b_new - a_new
#             slider_inicio.value = a_new

#         boton_reset.on_click(resetear)

#         out = interactive_output(
#             _mostrar_señal,
#             {
#                 'señal': fixed(señal),
#                 'inicio': slider_inicio,
#                 'ancho': slider_ancho
#             }
#         )

#         display(VBox([HBox([slider_inicio, slider_ancho]), boton_reset, out]))

#     else:
#         _mostrar_señal(señal, a, b-a)