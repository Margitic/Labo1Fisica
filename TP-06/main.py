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
