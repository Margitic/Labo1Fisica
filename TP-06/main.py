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

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Largo de todo el sistema (resorte + casita)
L_BASE = 46.8
G_REF = 9.8
PESO_RESORTE =  64.70
PESO_CASITA = 19.53 
PESO_SISTEMA = 84.23 # Sin las pesitas

# Errores
ERR_L = 0.001

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ CARGA DE DATASETS                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

largoporpeso = pd.read_csv('./datasets/largoporpeso.csv')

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
lista_datasets.remove('preeliminal_200g')
lista_datasets.remove('largoporpeso.csv')
lista_datasets.remove('pesitos.csv')
datos = {}

# Cargar todos los datasets
for archivo in lista_datasets:
    peso = archivo.split('_')[1]
    datos[f'{peso}'] = importarDatos(archivo)


# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ VISUALIZACIONES                                                             ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# plt.plot(largoporpeso['Masa (g)']+ PESO_CASITA + PESO_RESORTE, largoporpeso['Largo (cm)'])
plt.errorbar(largoporpeso['Masa (g)']+ PESO_CASITA + PESO_RESORTE, largoporpeso['Largo (cm)'], yerr=ERR_L, fmt='o')
plt.xlabel('F')
plt.ylabel('Largo')

# El equilibrio surge como resultado de la dinámica del sistema:
# la fuerza provocada por el peso de la pesita,
# provoca una contra fuerza igual en el resorte,
# cuyo largo varía según la fuerza que debe contrarestar
# Podemos observar que según la alineación de los pares (P,l)
# dicha relación es lineal
# A partir de los 400 gramos de carga, el sistema cambia su comportamiento:
# es incapáz de estabilizarse, y inicia a comportarse como un MAS.
# Esto se debe a que la propiedad de plasticidad en el material del resorte
# alcanza un punto crítico en el cual, a partir de una carga máxima,
# es incrapáz de seguir estirándose

# k = ?
# plt.plot(k*(L_BASE-largoporpeso['Largo (cm)']),largoporpeso['Masa (g)']*G_REF)

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ MODELADO                                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# TODO: Cambiar nombres y estilo
# %%
# Mientras defino cosas redundantes para que funcione:
masas = largoporpeso['Masa (g)']
elongaciones = largoporpeso['Largo (cm)']
error = np.ones(len(largoporpeso))*ERR_L

# Definimos modelo lineal
def recta(masa, a, b):
    return a * masa + b

# %%

# Ajuste analítico por mínimos cuadrados ponderado

w = 1 / error**2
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
print(f"Pendiente: a = {pendiente_ana:.4f} ± {error_pendiente:.4f} cm/g")
print(f"Ordenada al origen: b = {ordenada_ana:.4f} ± {error_ordenada:.4f} cm\n")

# Preparar residuos y banda de error
residuos = elongaciones - recta(masas, pendiente_ana, ordenada_ana)
residuos_error = error
residuos_modelo = recta(masas, pendiente_ana, ordenada_ana)

# %%
from scipy.optimize import curve_fit

# Ajuste con curve_fit, lo que vamos a hacer en geneal
# Lo que me llevo del método: popt: array con parametros optimos, pcov: matriz de covarianza para esos valores
# Los inputs de las funciones: el modelo, el x (masas), el y(x), sigma es el error y absolute_sigma es para que los tenga en cuenta
popt, pcov = curve_fit(recta, masas, elongaciones, sigma=error, absolute_sigma=True)
a_fit, b_fit = popt
da, db = np.sqrt(np.diag(pcov))

print(f"\n \n Ajuste con curve_fit:")
print(f"Pendiente: a = {a_fit:.4f} ± {da:.4f} cm/g")
print(f"Ordenada al origen: b = {b_fit:.4f} ± {db:.4f} cm")


# %% Ploting utilizando curve_fit

# Figura con subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# Plot superior: datos + ajuste
ax1.errorbar(masas, elongaciones, yerr=error, fmt='o', capsize=5, label="Datos")
_x = np.linspace(0, 300, 100)
y_fit = recta(_x, a_fit, b_fit)
ax1.plot(_x, y_fit, '-', label='Ajuste Curve Fit')

# Residuos visualmente
for i, masa in enumerate(masas):
    y_obs = elongaciones[i]
    y_model = recta(masa, pendiente_ana, ordenada_ana)
    ax1.plot([masa, masa], [y_obs, y_model], color='red', linewidth=1.5)

ax1.set_ylabel("$\\Delta x$/cm")
ax1.grid(True)
ax1.legend()

# Plot inferior: residuos
ax2.errorbar(masas, residuos, yerr=residuos_error, fmt='o', capsize=5)
ax2.axhline(0, color='gray', linestyle='--')
residuos_shade = np.ones_like(_x)*residuos_error[0]
ax2.fill_between(_x, -residuos_shade, residuos_shade, color='gray', alpha=0.2, label='Banda de error')
ax2.set_xlabel("$m$/g")
ax2.set_ylabel("Res/cm")

ax2.grid(True)
ax2.legend(loc='upper left',fontsize=11)

# Calcular chi^2 reducido
chi2 = np.sum(((residuos) / error)**2)
ndof = len(masas) - 2  # 2 parámetros ajustados
chi2_red = chi2 / ndof

# Poner e; chi^2 reducido
ax1.annotate(fr"$\chi^2_{{\nu}} = {chi2_red:.2f}$",
              xy=(0.98, 0.02), xycoords='axes fraction', ha='right', va='bottom', fontsize=20)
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

def modelo(t, A,y0,f,fase):
    return A*cos(fase+2*pi*f*t)+y0



def ajusteParámetros(x_datos, y_datos,parametros, señal):
    # Hacemos el ajuste con curve_fit
    parametros, pcov = curve_fit(modelo, x_datos, y_datos, p0=parametros_iniciales)



    residuos =  modelo(x_datos, *parametros) - y_datos
    # curve_fit devuelve dos resultados. El primero (popt) son los
    # parámetros óptimos hallados. El segundo (pcov) es la matriz de
    # covarianza de los parámetros hallados.

    x_modelo  = x_datos.copy()

    fig, (ax1,ax2) = plt.subplots(2,1, figsize=(12,8),  constrained_layout=True,
                                gridspec_kw={'height_ratios': [1,0.3]},
                                sharex=True)
    # fig.set_constrained_layout_pads(w_pad=2/72, h_pad=2/72, hspace=0, wspace=0.2)


    ax1.plot(x_datos, y_datos, label='datos')
    ax1.plot(x_modelo, modelo(x_modelo, *parametros), color='purple', label='modelo ajustado')
    ax1.set_ylabel('señal [V]')
    ax1.legend(loc='best')

    ax2.plot( x_datos, residuos, '.',ms=2)
    ax2.axhline( 0 , color='red')
    ax2.set_ylabel('residuos [V]')
    ax2.set_xlabel('tiempo [s]')

    for ax in (ax1,ax2):
        ax.grid(ls=':')

    plt.title(señal)


    print("Impresion cruda de los parametros:")
    print(parametros)

    # De la matriz de covarinza podemos obtener
    # el error estandar de los parámetros hallados
    param_errores = sqrt(diag(pcov))

    nombres_de_param = ['A', 'y0', 'f', 'fase']
    print('-'*30+'\n')
    rta=estadistica(x_datos,y_datos,modelo,pcov,parametros,nombres=nombres_de_param)

    parametros_minimo_global = parametros.copy()

    return parametros[2], param_errores[2]


w = {}
err_w = {}
parametros = {
    '200g': [3, 1.6, 1, 0],
    '150g': [2, 1.6, 1, 0.15],
    '80g': [2, 2, 2, 2],
    '40g': [1, 1, 1.5, 1],
    '100g': [2, 1.6, 2, 0.15],
    }



for señal in datos.keys():
    a,b = (200,300)
    print(señal)
    x_datos = datos[señal][:,0][a:b]
    y_datos = datos[señal][:,1][a:b]
    # Parámetros iniciales con los que vamos a iniciar el proceso de fiteo
    parametros_iniciales=parametros[señal]
    frec, err = ajusteParámetros(x_datos, y_datos, parametros_iniciales, señal)
    w[señal] = frec
    err_w[señal] = err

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

plt.figure()
valores,limites,_ = plt.hist(residuos,13 , density=True)

xx = linspace(limites.min()*1.5,limites.max()*1.5,200)
plt.plot( xx,  gaussiana(xx,residuos.mean(), residuos.std() ))
plt.title('Analisis de los residuos')
plt.ylabel('frecuencia')
plt.xlabel('valores [V]')




# Análisis de la matriz de correlación y de covarianza

def corrMat(data):
    rows, cols = data.shape

    corr_mat = data * 0
    for i in range(rows):
        for j in range(cols):
            x_dev = sqrt(data[i,i])
            y_dev = sqrt(data[j,j])
            corr_mat[i][j] = data[i,j] / ( x_dev * y_dev )
    return corr_mat


fig, (ax1,ax2) = plt.subplots(1,2, figsize=(9,4),  constrained_layout=True)
fig.set_constrained_layout_pads(w_pad=2/72, h_pad=2/72, hspace=0, wspace=0.2)


cov_matrix = pcov
cor_matrix = corrMat(cov_matrix)


img = ax1.imshow(cor_matrix, cmap='bwr')
img.set_clim(-1,1)
ax1.xaxis.tick_top()
ax1.set_xticks( arange(len(nombres_de_param)) )
ax1.set_xticklabels( nombres_de_param   )
ax1.set_yticks( arange(len(nombres_de_param)) )
ax1.set_yticklabels( nombres_de_param   )
fig.colorbar(img,ax=ax1,shrink=0.7,aspect=30)
ax1.set_title('Matriz de correlación')

img = ax2.imshow(cov_matrix, cmap='bwr')
img.set_clim(-abs(cov_matrix).max(),abs(cov_matrix).max())
ax2.xaxis.tick_top()
ax2.set_xticks( arange(len(nombres_de_param)) )
ax2.set_xticklabels( nombres_de_param   )
ax2.set_yticks( arange(len(nombres_de_param)) )
ax2.set_yticklabels( nombres_de_param   )
fig.colorbar(img,ax=ax2,shrink=0.7,aspect=30)
ax2.set_title('Matriz de covarianza')



# %%
# añadir barra de error de los parámetors
masa = [int(k[:-1]) for k in w.keys()]
w_2 = [w[k]**(-2) for k in w]

plt.scatter(masa, w_2, '.')
plt.errorbar(masa, w_2, yerr=[err_w[k] for k in err_w], fmt='')
