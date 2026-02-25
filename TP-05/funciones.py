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
    REDUNDANCIA = 100
    # Esto se puede seleccionar de forma inteligente:
    # la densidad de muestras por unidad de tiempo aumenta según la velocidad de muestreo
    # -> según la etiqueta se debería de poder calcular automáticamente en términos %

    # Extraigo INDICES de flancos
    I_flancos = indices_flancos(señal, separados=False)
    
    print(I_flancos)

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