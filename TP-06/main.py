# NOTA este código es una copia de codigo.py para que me funcione (juan)

# borrar main y usar este codigo como main
# agregue un ejercicio que faltaba: realizar un ajuste lineal a partir de la ecuacion w = sqrt(k/m) para hallar k
# hice dos ajustes lineales que no se si estan bien. no me decido con ninguno pq en ambos esta el mismo problema de que 
# deberia haber una ordenada al origen que no esta 
# despues de eso, creo que ya esta el codigo 

# -*-coding:utf-8 -*-
"""
@File    :   main.py
@Time    :   2026/03/02 08:58:33
@Author  :   Alessia Lourdes Lima; Francisco Margitic; Juan Ignacio Bianchini
@Version :   1.0
@Desc    :   Description
"""

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import os
from scipy.optimize import curve_fit

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Largo de todo el sistema (resorte + casita)
L_BASE = 46.8 / 100
PESO_RESORTE =  64.70/1000
PESO_CASITA = 19.53/1000
PESO_SISTEMA = 84.23/1000 # Sin las pesitas

G_REF = 9.8
# Errores
ERR_L = 0.001
ERR_M = 0.01 / 1000
ERR_F = 0.01 # Tods los valores son menores a 50N, usamos la escala de 10N

MASAS = np.array([40, 80, 100, 150, 200]) / 1000

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ CARGA DE DATASETS                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

largoporpeso = pd.read_csv('./datasets/largoporpeso.csv')
largoporpeso["Largo (cm)"] = largoporpeso["Largo (cm)"] / 100
largoporpeso = largoporpeso.rename(columns={"Largo (cm)": "Largo (m)"})
largoporpeso["Masa (g)"] = largoporpeso["Masa (g)"] / 1000
largoporpeso = largoporpeso.rename(columns={"Masa (g)": "Masa (kg)"})

masaFrecuencia = pd.read_csv('./datasets/masaFrecuencia.csv')

# Función auxiliar para leer archivos con separador decimal=','
def lector(x):
    "Transforma las comas en puntos"
    return float(x.replace(',','.'))

# Función para importar archivo de dos columnas
def importarDatos(archivo: str):
    CARPETA = './datasets/'
    
    NUM_COLUMNAS = 2
    conversor = { num:lector for num in range(NUM_COLUMNAS) }
    
    datos = np.genfromtxt(CARPETA+archivo,skip_header=4,converters=conversor)

    return datos

# Obter los nombres de los archivos
lista_datasets = os.listdir('./datasets')
lista_datasets.remove('largoporpeso.csv')
lista_datasets.remove('masaFrecuencia.csv')
lista_datasets.remove('pesitos.csv')
lista_datasets.remove('preeliminal_200g')
datos = {}

# Cargar todos los datasets
for archivo in lista_datasets:
    peso = archivo.split('_')[1]
    datos[f'{peso}'] = importarDatos(archivo)

KEYS_ORD = ['40g', '80g', '100g', '150g', '200g']

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ VISUALIZACIONES                                                             ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# plt.plot(largoporpeso['Masa (kg)']+ PESO_CASITA + PESO_RESORTE, largoporpeso['Largo (m)'])
plt.errorbar(largoporpeso['Masa (kg)']+ PESO_CASITA + PESO_RESORTE, largoporpeso['Largo (m)'], yerr=ERR_L, fmt='o')
plt.xlabel('Masa Total (g)')
plt.ylabel('Longitud (m)')

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ MODELADO                                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# TODO: Cambiar nombres y estilo
# %%
# Mientras defino cosas redundantes para que funcione:
masas = largoporpeso['Masa (kg)'] + PESO_SISTEMA
elongaciones = largoporpeso['Largo (m)']
error = np.ones(len(largoporpeso))*ERR_L

# Definimos modelo lineal
def recta(masa, a, b):
    return a * masa + b

# (ERR_M/masas < ERR_L/elongaciones)
# según esto
# * todos True -> masas en x
# * todos False -> masas en y
# %%

# Ajuste analítico por mínimos cuadrados ponderad
# Encuentra la mejor recta considerando que cada punto tine un error diferente

# pesos
w = 1 / error**2 # Def.: peso w= 1/(sigma_i)²
S = np.sum(w)
Sx = np.sum(w * masas)
Sy = np.sum(w * elongaciones)
Sxx = np.sum(w * masas**2)
Sxy = np.sum(w * masas * elongaciones)

delta = S * Sxx - Sx**2

pendiente_ana = (S * Sxy - Sx * Sy) / delta
ordenada_ana = (Sxx * Sy - Sx * Sxy) / delta

error_pendiente = np.sqrt(S / delta)
error_ordenada = np.sqrt(Sxx / delta)

print(f"\nAjuste analítico:")
print(f"Pendiente: a = {pendiente_ana:.4f} ± {error_pendiente:.4f} m/g")
print(f"Ordenada al origen: b = {ordenada_ana:.4f} ± {error_ordenada:.4f} m\n")
print("----------------------------\n")
print(f"Constante elástica: k ={(G_REF/pendiente_ana):.4f} ± {(G_REF*error_pendiente/pendiente_ana**2):.4f} N/kg")

# Preparar residuos y banda de error
residuos = elongaciones - recta(masas, pendiente_ana, ordenada_ana)
residuos_error = error
residuos_modelo = recta(masas, pendiente_ana, ordenada_ana)
# %% Ploting utilizando ajust analítico con R² ponderado
# %% Esto usa curve_fit, lo dejo de ej. (hay que usar el anterior)

# Ajuste con curve_fit, lo que vamos a hacer en geneal
# Lo que me llevo del método: popt: array con parametros optimos, pcov: matriz de covarianza para esos valores
# Los inputs de las funciones: el modelo, el x (masas), el y(x), sigma es el error y absolute_sigma es para que los tenga en cuenta
popt, pcov = curve_fit(recta, masas, elongaciones, sigma=error, absolute_sigma=True)
a_fit, b_fit = popt
da, db = np.sqrt(np.diag(pcov))

print(f"\n \n Ajuste con curve_fit:")
print(f"Pendiente: a = {a_fit:.4f} ± {da:.4f} m/g")
print(f"Ordenada al origen: b = {b_fit:.4f} ± {db:.4f} m")
print("----------------------------\n")
print(f"Constante elástica: k ={(G_REF/pendiente_ana):.4f} ± {(G_REF*error_pendiente/pendiente_ana**2):.4f} N/kg")

# %% Ploting utilizando curve_fit

# Figura con subplots
fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# Plot superior: datos + ajuste
ax[0].errorbar(masas, elongaciones, yerr=error, fmt='o', capsize=5, capthick=1, 
                ecolor='blue', markersize=6, linewidth=1, alpha=1, label="Datos")
_x = np.linspace(np.min(masas), np.max(masas), 100)
y_fit = recta(_x, a_fit, b_fit)
ax[0].plot(_x, y_fit, '-', label='Modelo')

# Residuos visualmente
for i, masa in enumerate(masas):
    y_obs = elongaciones[i]
    y_model = recta(masa, pendiente_ana, ordenada_ana)
    ax[0].plot([masa, masa], [y_obs, y_model], color='red', linewidth=1.5)

ax[0].set_ylabel("Longitud (m)", fontsize=14)
ax[0].grid(True)
ax[0].legend()

# Plot inferior: residuos
ax[1].errorbar(masas, residuos, yerr=residuos_error, fmt='o', capsize=5, capthick=1, 
                ecolor='blue', markersize=6, linewidth=1, alpha=1)
ax[1].axhline(0, color='gray', linestyle='--')
residuos_shade = np.ones_like(_x)*residuos_error[0]
ax[1].fill_between(_x, -residuos_shade, residuos_shade, color='red', alpha=0.2)
ax[1].set_xlabel("Masa Total (kg)", fontsize=14)
ax[1].set_ylabel("Residuos (m)", fontsize=14)

ax[1].grid(True)

fig.align_ylabels()

plt.tight_layout()
plt.show()


# %%

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


#%% Ejemplo de análisis COMPLETO ##############################################
###############################################################################

"""
Usamos como referencia de código la explicación de esta web:
    https://marceluda.github.io/python-para-fisicos/tuto/labo2/03_ajustes/
"""

from numpy import *
from scipy.optimize import curve_fit

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Toolkit para ajustes no lineales.

Ejemplo para una función armónica

"""


# Importamos librerías estándares

from numpy import *
import matplotlib.pyplot as plt

from IPython.display import HTML

"""
Este archivo se organizará por bloques
En cada bloque se realizará algún paso de la tarea
"""

#Funciones auxiliares ######################################################

from scipy.stats.distributions import  t,chi2

def estadistica(datos_x,datos_y,modelo,pcov,parametros,nombres=None,modelo_x_arr=None,alpha=0.05):

    if nombres is None:
        nombres = [ f'{j}' for j in range(len(parametros)) ]

    # Cantidad de parámetros
    P = len(parametros)

    # Número de datos
    N = len(datos_x)

    # Grados de libertas (Degrees Of Freedom)
    dof = N-P-1

    # Cauculamos coordenadas del modelo
    modelo_x    = datos_x if modelo_x_arr is None else modelo_x_arr
    modelo_y    = modelo( modelo_x, *parametros )

    # Predicción del modelo para los datos_x medidos
    prediccion_modelo = modelo( datos_x, *parametros )

    # Calculos de cantidades estadísticas relevantes
    COV       = pcov                                      # Matriz de Covarianza
    SE        = sqrt(diag( COV  ))                        # Standar Error / Error estandar de los parámetros
    residuos  = datos_y - prediccion_modelo               # diferencia enrte el modelo y los datos

    SSE       = sum(( residuos )**2 )                     # Resitual Sum of Squares
    SST       = sum(( datos_y - mean(datos_y))**2)        # Total Sum of Squares

    # http://en.wikipedia.org/wiki/Coefficient_of_determination
    # Expresa el porcentaje de la varianza que logra explicar el modelos propuesto
    Rsq       =  1 - SSE/SST                               # Coeficiente de determinación
    Rsq_adj   = 1-(1-Rsq) * (N-1)/(N-P-1)                  # Coeficiente de determinación Ajustado

    # https://en.wikipedia.org/wiki/Pearson_correlation_coefficient#In_least_squares_regression_analysis
    # Expresa la correlación que hay entre los datos y la predicción del modelo
    r_pearson = corrcoef( datos_y ,  prediccion_modelo )[0,1]

    # Reduced chi squared
    # https://en.wikipedia.org/wiki/Reduced_chi-squared_statistic
    chi2_red  = sum( residuos**2 )/(N-P)

    # Chi squared test
    chi2_test = sum( residuos**2 / abs(prediccion_modelo) )
    # p-value del ajuste
    p_val  = chi2(dof).cdf( chi2_test )


    sT = t.ppf(1.0 - alpha/2.0, N - P ) # student T multiplier
    CI = sT * SE                        # Confidence Interval

    print('R-squared    ',Rsq)
    print('R-sq_adjusted',Rsq_adj)
    print('chi2_test    ',chi2_test)
    print('r-pearson    ',r_pearson)
    print('p-value      ',p_val)
    print('')
    print('Error Estandard (SE):')
    for i in range(P):
        print(f'parametro[{nombres[i]:>5s}]: ' , parametros[i], ' ± ' , SE[i])
    print('')
    print('Intervalo de confianza al '+str((1-alpha)*100)+'%:')
    for i in range(P):
        print(f'parametro[{nombres[i]:>5s}]: ' , parametros[i], ' ± ' , CI[i])

    return dict(R2=Rsq,R2_adj=Rsq_adj,chi2=chi2_test,r=r_pearson,pvalue=p_val,
                SE=SE,CI=CI)


# %%

# def modelo(t, A,x0,f,fase):
#     return A*np.cos(fase+2*pi*f*t)+x0

def modelo(t, A,y0,f,fase):
    return A*cos(fase+2*pi*f*t)+y0

def k_porfrecang(f,M, err_f, err_M):
    w = 2*np.pi*f
    err_w = 2*np.pi*err_f
    k = M*(2*np.pi*f)**2
    err_k = np.sqrt((2*M*err_w)**2+(w*err_M)**2)*w
    return k, err_k

# def X_porfuerza(F,k, err_F, err_k):
#     x = (L_BASE*k - F)/k
#     err_x = np.sqrt((err_F/k)**2+(err_k*(L_BASE/k-(-F+k*L_BASE)/k**2))**2+(ERR_L)**2)

#     return x, err_x

def ajusteParámetros(x_datos, y_datos, y_error,parametros_iniciales, señal):
    # Hacemos el ajuste con curve_fit
    # parametros, pcov = curve_fit(modelo, x_datos, y_datos, p0=parametros_iniciales)
    parametros, pcov = curve_fit(
        modelo,
        x_datos,
        y_datos,
        p0=parametros_iniciales,
        sigma=y_error,
        absolute_sigma=True
    )

    residuos =  y_datos - modelo(x_datos, *parametros)
    # curve_fit devuelve dos resultados. El primero (popt) son los
    # parámetros óptimos hallados. El segundo (pcov) es la matriz de
    # covarianza de los parámetros hallados.

    # x_modelo  = x_datos.copy()
    x_modelo = np.linspace(x_datos.min(), x_datos.max(), 1000)
   # plt.title(señal)


    # print("Impresion cruda de los parametros:")
    # print(parametros)

    # De la matriz de covarinza podemos obtener
    # el error estandar de los parámetros hallados
    err_parámetros = sqrt(diag(pcov))

    nombres_de_param = ['A', 'y0', 'f', 'fase']
    print('-'*30+'\n')
    rta=estadistica(x_datos,y_datos,modelo,pcov,parametros,nombres=nombres_de_param)

    return parametros, err_parámetros, residuos

def mostrar_TxF(x_datos, y_datos, y_error, modelo, parámetros, err_parámetros, residuos):
    fig, ax = plt.subplots(2,1, figsize=(10,8),  constrained_layout=True,
                                gridspec_kw={'height_ratios': [1,0.3]},
                                sharex=True)
    # fig.set_constrained_layout_pads(w_pad=2/72, h_pad=2/72, hspace=0, wspace=0.2)

    # x_modelo  = x_datos.copy()
    x_modelo = np.linspace(x_datos.min(), x_datos.max(),1000)
    
    y_modelo = modelo(x_modelo, *parametros)
    ax[0].plot(x_datos, y_datos, 'o', label='datos')
    # ax[0].errorbar(x_datos,y_datos,yerr=y_error,fmt='o',capsize=4,label='datos')

    ax[0].plot(x_modelo, y_modelo, color='purple', label='modelo')

    ax[0].set_ylabel('Fuerza (N)',fontsize=16)
    ax[0].legend(loc='upper right', fontsize=12)

    ax[1].plot( x_datos, residuos, '.',ms=2)
    # ax[1].errorbar(x_datos,residuos,yerr=y_error,fmt='.',ms=4)
    ax[1].axhline( 0 , color='red')
    ax[1].set_ylabel('Residuos (m)',fontsize=16)
    ax[1].set_xlabel('Tiempo (s)',fontsize=16)

    sigma = y_error if np.isscalar(y_error) else np.mean(y_error)
    ax[1].fill_between(x_modelo,-sigma,sigma,color='red',alpha=0.2)
    
    for axx in ax:
        axx.grid(ls=':')

    fig.align_ylabels()

    return

# %%
frecuencias = []
err_frecuencias = []
residuos_dict = {}
parametros_iniciales = {
    '40g':  [1, 1, 1.5, 1],
    '80g':  [2, 2, 2, 2],
    '100g': [2, 1.6, 2, 0.15],
    '150g': [2, 1.6, 1, 0.15],
    '200g': [3, 1.6, 1, 0],
    }
#Mejoro el estimador de la amplitud
# for señal in KEYS_ORD:
#     parametros_iniciales[señal][0] = np.ptp(datos[señal][:,1])/2

for señal in KEYS_ORD:
    a,b = (200,300)
    print(señal)
    x_datos = datos[señal][:,0][a:b]
    y_datos = datos[señal][:, 1][a:b]

    # Parámetros iniciales con los que vamos a iniciar el proceso de fiteo
    parametros, err_parametros, residuos = ajusteParámetros(x_datos, y_datos, ERR_F, parametros_iniciales[señal], señal)

    mostrar_TxF(x_datos,y_datos,ERR_F,modelo,parametros, err_parametros, residuos)

    frecuencias.append(parametros[2])
    err_frecuencias.append(err_parametros[2])
    residuos_dict[señal] = residuos

# %% Intento por ver qué masa falta

def modelo_f(M, k, m0):
    return (1/(2*np.pi))*np.sqrt(k/(M+m0))

popt, pcov = curve_fit(
    modelo_f,
    MASAS,
    frecuencias,
    sigma=err_frecuencias,
    absolute_sigma=True,
    p0=[30,0.02]
)

k_est, m0_est = popt
err_k, err_m0 = np.sqrt(np.diag(pcov))

print(f'k = {k_est} ± {err_k}')
print(f'Masa faltante = {m0_est} ± {err_m0}')

M_modelo = np.linspace(MASAS.min(), MASAS.max(),200)

plt.errorbar(MASAS, frecuencias, yerr=err_frecuencias, fmt='o')

plt.plot(
    M_modelo,
    modelo_f(M_modelo,*popt),
    color='red'
)

plt.xlabel("Masa (kg)")
plt.ylabel("Frecuencia (Hz)")
plt.grid(ls=":")
plt.show()

#%%
# Análisis de los residuos

# Función de una gaussiana
def gaussiana(x,mu,sigma):
    """
    Devuelve el valor de una gausiana de valor medio mu
    con desviacion estandar sigma para cada valor de x
    """

    # Este paso es sólo para facilitar el cálculo como vector
    x = array(x)

    return exp( -(x-mu)**2/(2*sigma**2) ) / (sigma * sqrt(2*pi))


# %% Histrograma
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# Crear figura con 2 filas y 3 columnas
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()  # Convertir a lista unidimensional

# Iterar sobre los elementos del diccionario
for i, (señal, residuos) in enumerate(residuos_dict.items()):
    ax = axes[i]
    # Histograma normalizado (densidad)
    # ax.hist(residuos, bins='scott', edgecolor='black', alpha=0.7, density=True)
    ax.hist(residuos,bins='rice',edgecolor='black',alpha=0.7,density=True,
        # color='blue'
    )
    # Curva normal ajustada a los residuos
    mu, sigma = np.mean(residuos), np.std(residuos)
    x_norm = np.linspace(min(residuos), max(residuos), 200)
    y_norm = norm.pdf(x_norm, mu, sigma)
    # ax.plot(x_norm, y_norm, 'r-', label='Normal ajustada')
    ax.plot(x_norm, y_norm, 'r-', label=f'Normal\nμ={mu:.2f}\nσ={sigma:.2f}')
    ax.set_title(f'{señal}', color='black', fontsize=16)
    
    # Etiquetas y título
    # ax.set_xlabel('Residuos (N)', fontsize=14)
    # ax.set_ylabel('Densidad', fontsize=14)
    ax.grid(True, linestyle=':',
            # color='lightgray'
        )
    ax.legend(fontsize=12)

fig.tight_layout()
fig.supxlabel("Residuos (N)", fontsize=20)
fig.supylabel("Densidad", fontsize=20)

# Ocultar el sexto subplot si hay menos de 6 datasets
if len(residuos_dict) < len(axes):
    axes[-1].axis('off')

plt.tight_layout()
plt.show()
#%%  

#%% Segunda parte: graficar todos los ajustes superpuestos

# Diccionario de parámetros iniciales (ya definido antes, pero lo repito para claridad)
parametros_iniciales_dict = {
    '40g':  [1, 1, 1.5, 1],
    '80g':  [2, 2, 2, 2],
    '100g': [2, 1.6, 2, 0.15],
    '150g': [2, 1.6, 1, 0.15],
    '200g': [3, 1.6, 1, 0],
}

eje_x = []          # tiempos de cada dataset (para graficar)
eje_y_opt = []      # parámetros ajustados
nombres = []        # nombres para la leyenda

for señal in KEYS_ORD:
    a, b = 200, 300
    print(f"\n~~~~~~~~~~~~Procesando {señal}...")
    x_datos = datos[señal][:, 0][a:b]
    y_datos = datos[señal][:, 1][a:b]
    p0 = parametros_iniciales_dict[señal]

    # Ajuste con curve_fit
    popt, pcov = curve_fit(modelo, x_datos, y_datos, p0=p0)
    
    # Guardamos resultados
    eje_x.append(x_datos)
    eje_y_opt.append(popt)      # parámetros óptimos
    nombres.append(señal)

    est = estadistica(x_datos,y_datos,modelo,pcov,popt,nombres=['A', 'y0', 'f', 'fase'])
    k = k_porfrecang(popt[2], int(señal[:-1])/1000, est['SE'][2], ERR_M) # NOTE: cómo saco la M es dudoso
    print(f'\n{señal} ====> k = ({k[0]:.4f} ± {k[1]:.4f}) N/kg')

# Graficar todas las curvas juntas
plt.figure(figsize=(14, 6))
colores = ['purple', 'red', 'blue', 'green', 'orange']

for i, (x, params, nombre) in enumerate(zip(eje_x, eje_y_opt, nombres)):
    y_ajustado = modelo(x, *params)
    plt.plot(x, y_ajustado, color=colores[i], linewidth=2, label=f'm = {nombre}')

plt.ylabel('Fuerza (N)', fontsize=16)
plt.xlabel('Tiempo (s)', fontsize=16)
plt.legend(loc='upper right', fontsize=14)
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()
plt.show()
#%% w = raiz (k/m) quiero hallar k 

m = masaFrecuencia['Masa(g) '] / 1000
w = masaFrecuencia[' w ']
error = np.ones(len(masaFrecuencia))*ERR_M

#x = w**(-2)
#y = m

x = w**(-1)
y = sqrt(m)

def funcion(x, k):
    return k*x 

plt.errorbar(x, y, yerr=ERR_L, fmt='o')
plt.xlabel('w**(-2)')
plt.ylabel( r'$\sqrt{m}$')

#%% 

popt, pcov = curve_fit(funcion, x, y, sigma=error, absolute_sigma=True)
k_fit = popt[0]
dk = np.sqrt(np.diag(pcov))[0]

k_squared = k_fit**2
k_squared_error = dk **2

print(f"sqrt(k) = {k_fit:.4f} ± {dk:.4f} (sqrt(m) = sqrt(k)/w)")
print(f"k = {k_squared:.4f} ± {k_squared_error:.4f} (w = sqrt(k/m))")

y_fit = recta(x, k_fit,0)
residuos = y - y_fit

#%% CASO 1

fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, 
                                gridspec_kw={'height_ratios': [3, 1]})

ax[0].errorbar(x, y, yerr=error, fmt='o', capsize=5, label="Datos")
# _x = np.linspace(0, 300, 100)
_x = np.linspace(np.min(x), np.max(x), 100)
y_fit = funcion(_x, k_fit)  
ax[0].plot(_x, y_fit, '-', label='Ajuste Curve Fit')  
# ax[0].set_ylim(0,0.25)
# ax[0].set_xlim(0,0.6)

for i, masa in enumerate(x):
    y_obs = y[i]
    y_model = funcion(masa, k_fit)  
    ax[0].plot([masa, masa], [y_obs, y_model], color='red', linewidth=1.5)

ax[0].grid(True)
ax[0].legend()
ax[0].set_ylabel("") 

residuos = y - funcion(x, k_fit)
dk = error  
residuos_error = np.array([0.5]) 

ax[1].errorbar(x, residuos, yerr=dk, fmt='o', capsize=5) 
ax[1].axhline(0, color='gray', linestyle='--')

ax[1].fill_between(x, -residuos_error[0], residuos_error[0], 
                 color='red', alpha=0.2)

ax[1].set_xlabel("")
ax[1].set_ylabel("")
ax[1].grid(True)

plt.tight_layout()
plt.show()

#%% CASO 2

fig, ax = plt.subplots(2, 1, figsize=(8, 8), sharex=True, 
                                gridspec_kw={'height_ratios': [3, 1]})

ax[0].errorbar(x, y, yerr=error, fmt='o', capsize=5, label="Datos")
_x = np.linspace(0, 300, 100)
# _x = np.linspace(np.min(x), np.max(x), 100)
y_fit = funcion(_x, k_fit)  
ax[0].plot(_x, y_fit, '-', label='Ajuste Curve Fit') 
ax[0].set_ylim(0,0.6)
ax[0].set_xlim(0,1)

for i, masa in enumerate(x):
    y_obs = y[i]
    y_model = funcion(masa, k_fit)  
    ax[0].plot([masa, masa], [y_obs, y_model], color='red', linewidth=1.5)

ax[0].grid(True)
ax[0].legend()
ax[0].set_ylabel("") 

residuos = y - funcion(x, k_fit)
dk = error 
residuos_error = np.array([0.5])  

ax[1].errorbar(x, residuos, yerr=dk, fmt='o', capsize=5)  
ax[1].axhline(0, color='gray', linestyle='--')

ax[1].fill_between(x, -residuos_error[0], residuos_error[0], 
                 color='red', alpha=0.2)

ax[1].set_xlabel("")
ax[1].set_ylabel("")
ax[1].grid(True)

plt.tight_layout()
plt.show()

# %%Cambia estadistica para mostrar resultados (sin modificar código)
# %%

def formato_valor_error(valor, error):

    import builtins

    valor = float(valor)
    error = float(error)

    if error == 0 or np.isnan(error):
        return f"{valor}", f"{error}"

    orden = int(np.floor(np.log10(abs(error))))

    decimales = builtins.max(0, -(orden) + 1)

    valor_r = round(valor, decimales)
    error_r = round(error, decimales)

    formato = f"{{:.{decimales}f}}"

    return formato.format(valor_r), formato.format(error_r)

def estadistica_resultados(datos_x, datos_y, modelo, pcov, parametros, nombres=None, modelo_x_arr=None, alpha=0.05):

    import numpy as np
    from numpy import diag, mean, sqrt, corrcoef
    from scipy.stats import t, chi2

    if nombres is None:
        nombres = [ f'{j}' for j in range(len(parametros)) ]

    P = len(parametros)
    N = len(datos_x)
    dof = N - P - 1

    modelo_x = datos_x if modelo_x_arr is None else modelo_x_arr
    prediccion_modelo = modelo(datos_x, *parametros)

    residuos = datos_y - prediccion_modelo

    SSE = np.sum(residuos**2)
    SST = np.sum((datos_y - mean(datos_y))**2)

    Rsq = 1 - SSE/SST
    Rsq_adj = 1 - (1-Rsq)*(N-1)/(N-P-1)
    r_pearson = corrcoef(datos_y, prediccion_modelo)[0,1]

    chi2_test = np.sum(residuos**2 / np.abs(prediccion_modelo))
    p_val = chi2(dof).cdf(chi2_test)

    SE = sqrt(diag(pcov))
    sT = t.ppf(1.0 - alpha/2.0, N - P)
    CI = sT * SE

    parametros_str = []
    
    for i, nom in enumerate(nombres):

        valor, error = formato_valor_error(parametros[i], SE[i])
        parametros_str.append(f'{nom}={valor}±{error}')

    print(f"({', '.join(parametros_str)}):")
    print(f"* R² = {Rsq:.2f}")
    print(f"* R²_adj = {Rsq_adj:.2f}")
    print(f"* Chi² = {chi2_test:.2f}")
    print(f"* r-pearson = {r_pearson:.2f}")
    print(f"* p-value = {p_val:.2e}")

    return dict(R2=Rsq,R2_adj=Rsq_adj,chi2=chi2_test,r=r_pearson,pvalue=p_val,
                SE=SE,CI=CI)

#%%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. Datos experimentales
masas_gr = np.array([40, 80, 100, 150, 200])
frecuencias = np.array([1.9565, 1.7777, 1.7036, 1.5557, 1.4420])
m_porta = 19.53 / 1000.0   # kg
m_resorte = 64.7 / 1000.0 # kg

# 2. Variables del modelo linealizado
# M_total = k * (1/omega^2) + b
M_ext = (masas_gr / 1000.0) + m_porta  # Eje Y
omega = 2 * np.pi * frecuencias
x_data = 1 / (omega**2)                # Eje X

# 3. Función lineal para el ajuste
def modelo_lineal(x, k, b):
    return k * x + b

# Realizamos el ajuste (puedes restringir x_data[2:] para masas >= 100g)
popt, pcov = curve_fit(modelo_lineal, x_data, M_ext)
k_din, b_din = popt
k_err = np.sqrt(pcov[0,0])

# 4. Cálculo de la masa del resorte experimental a partir de la ordenada
m_r_exp = -3 * b_din

# Reporte de resultados
print(f"--- RESULTADOS DEL AJUSTE LINEALIZADO ---")
print(f"Constante elástica k: {k_din:.2f} ± {k_err:.2f} N/m")
print(f"Ordenada al origen (b): {b_din:.4f} kg")
print(f"Masa del resorte inferida (-3*b): {m_r_exp*1000:.2f} g (Real: {m_resorte*1000} g)")

# 5. Gráfico
plt.figure(figsize=(8, 5))
plt.plot(x_data, M_ext, 'ro', label='Datos Experimentales')
plt.plot(x_data, modelo_lineal(x_data, *popt), 'b-', label=f'Ajuste Lineal (k={k_din:.2f})')
plt.xlabel('$1/\omega^2$ [$s^2/rad^2$]')
plt.ylabel('$M_{ext}$ [kg]')
plt.title('Linealización del Modelo de Arrieta')
plt.legend()
plt.grid(True)
plt.show()
