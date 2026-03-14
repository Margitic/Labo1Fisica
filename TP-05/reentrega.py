# %%
# NOTE: ESTE CÓDIGO SE ADAPTÓ DE main.py PARA FUNCIONAR CON SOLO 2 PUNTOS
# , POR CUESTIONES DE ERRORES EN LA MEDICIÓN
# (JUAN -yo- NO DEBÍ HABER LLEVADO ESA REGLLA)

#      Objeto      --->         Señal
#  -------------       ----   -   -   -   ---- 
# | | | | | | | |          | | | | | | | |
#  -------------   --->    | | | | | | | | 
# | | | | | | | |          | | | | | | | |
#  -------------            -   -   -   - 
# Tiene 13 muescas + 14 espacios + 1 = 28 flancos de activación
# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import norm

# NOTE: Si añaden una función a .funciones.py, hay que cargarla por acá!
# Funciones varias
from funciones import lector, importarDatos, _derivada, indices_flancos, autoRango, digitalización, intercalar, estimadores_ajuste
# Funciones gráficas
from funciones import mostrar_señal, mostrar_señales_y_flancos_por_sensor
# %% Constantes
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ DEFINICIÓN DE CONSTANTES                                                    ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Longitud de total de la cebra
L_PTP = np.array([0.009, 0.01, 0.011, 0.0105, 0.01, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.01]) 
L_TOTAL = 0.1318

SERIES = ['a','b','c','d']
ANGULOS = {'a': np.deg2rad(1), 'b': np.deg2rad(2), 'c':np.deg2rad(3), 'd':np.deg2rad(4)}

ERR_L = 0.0005
ERR_ANGULO = np.deg2rad(1)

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
    
    datos[serie][tasa_muestreo] = importarDatos(archivo)[:, [0,2,1]]

# %% Filtrado de datasets
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ FILTRADO DE DATASETS                                                        ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# Solo utilizamos los datasets a 300hz (c) y a 500hz (a,b,d)
# (en main se prueba que detectan todos los flancos)

for serie in SERIES:
    if serie == 'c':
        datos[serie] = datos[serie]['300hz']
    else:
        datos[serie] = datos[serie]['500hz']

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ GRAFICAR SEÑALES                                                            ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ FUNCIONES                                                                   ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

def calcTiemposFlancos(señal, usar_promedio=False):
    tiempo = señal[:,0]
    # Tiempo promedio entre muestras
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2

    # Detectar flancos 
    # (me quedo con el primero y último)
    I_flancos = indices_flancos(señal, separados=False)[[0,-1]]

    # Elegir si usar tiempo o tiempo promedio
    if usar_promedio:
        # Tiempo medio entre flancos consecutivos
        tiempo_flancos = tiempo_promedio[I_flancos]
    else:
        tiempo_flancos = tiempo[I_flancos]

    # Intervalos entre flancos
    intervalos = np.diff(tiempo_flancos)
    tiempo_medio = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2

    # Correcto: sigma= delta_t/sqrt(12)
    ERR_TIEMPO = tiempo[1] - tiempo[0] #delta_t

    return tiempo_medio, intervalos, ERR_TIEMPO

def calcVelocidadMedia(señales):
    """
        Velocidad Media.
        REQUIERE flancos de activación NO se superponen en sensores.
    """
    n_sensores = [i for i in range(1, señales.shape[1], 1)]

    tiempos = []
    velocidades = []
    ERRORES_TIEMPO = []
    errores_velocidad = []

    for i in n_sensores:
        señal = señales[:,[0,i]]
        tiempo, intervalos, ERR_TIEMPO = calcTiemposFlancos(señal, usar_promedio=True)

        # distancia = np.mean(L_MUESCAS)+np.mean(L_ESPACIOS)
        distancia = L_TOTAL

        # Calcular velocidad
        # velocidad = L_PTP / intervalos
        velocidad = distancia / intervalos

        # tiempo_medio_flancos = tiempo_flancos[:-1]

        # Error de la velocidad
        err_velocidad = np.sqrt((ERR_L/intervalos)**2+(distancia*ERR_TIEMPO/intervalos**2)**2)

        tiempos.append(tiempo)
        velocidades.append(velocidad)
        ERRORES_TIEMPO.append([ERR_TIEMPO])
        errores_velocidad.append(err_velocidad)
        
    tiempo = np.concatenate(tiempos)
    velocidad = np.concatenate(velocidades)
    ERR_TIEMPO = np.concatenate(ERRORES_TIEMPO)
    err_velocidad = np.concatenate(errores_velocidad)

    return tiempo, velocidad, ERR_TIEMPO, err_velocidad


def mostrar_velocidad(tiempo, velocidad, err_velocidad):
    plt.figure()
    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo, velocidad,yerr=err_velocidad, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7)

    plt.xlabel('Tiempo (s)', fontsize=14)
    plt.ylabel('Velocidad (m/s)', fontsize=14)

    plt.show()
    plt.close()


def ajustar_mod_velocidad(tiempo, velocidad, err_tiempo, err_velocidad):
    # Puntos
    t1, t2 = tiempo
    v1, v2 = velocidad

    # Errores
    dt1 = float(err_tiempo[0])
    dt2 = float(err_tiempo[0])
    dv1, dv2 = err_velocidad

    dt = t2 - t1

    # Pendiente (aceleración)
    m = (v2 - v1) / dt

    dm = np.sqrt(
        (dv1/dt)**2 +
        (dv2/dt)**2 +
        ((v2 - v1)/(dt**2) * dt1)**2 +
        ((v2 - v1)/(dt**2) * dt2)**2
    )

    # Ordenada al origen
    b = v1 - m*t1

    db = np.sqrt(
        dv1**2 +
        (t1*dm)**2 +
        (m*dt1)**2
    )

    print("=== Resultados ===")
    print(f"Pendiente m = {m:.4f} ± {dm:.4f} m/s²")
    print(f"Ordenada b = {b:.4f} ± {db:.4f} m/s")
    # print(f"Matriz de covarianza:\n{cov}")

    # Llamada a la función de estimadores
    # est = estimadores_ajuste(parametros, tiempo, Y, cov, alpha=0.05, print_rta=True)
    Y = velocidad
    dY = err_velocidad

    MARGEN = err_tiempo[0]* 10
    X_modelo = np.linspace(np.min(tiempo)-MARGEN, np.max(tiempo)+MARGEN, 200)
    Y_modelo = m * X_modelo + b

    # Gráfico
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(hspace=0.05)
    
    ax.errorbar(tiempo, Y, yerr=dY, fmt='o', capsize=4, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='datos')
    
    ax.plot(X_modelo, Y_modelo, 'r-', lw=2, label=f'Modelo')
        
    ax.set_xlabel('Tiempo (s)', fontsize=14)
    ax.set_ylabel('Velocidad (m/s)', fontsize=14)
   
    ax.grid(True, linestyle=':')
    # ax.grid(True, linestyle=':', color='lightgray')
    ax.legend(fontsize=12)

    fig.tight_layout()
    # plt.savefig('histograma_residuos_velocidad.png', dpi=150)
    plt.show()
    plt.close()
    return m, dm

def calcGravedad(a, theta, err_a, err_theta):
    g = a/np.sin(theta)
    err_g = np.sqrt((err_a / np.sin(theta))**2 + (a * np.cos(theta) * err_theta / np.sin(theta)**2)**2)
    # err_g = np.sqrt((err_a**2/np.cos(theta)**2) + (a**2*err_theta**2*np.sin(theta)**2)/np.cos(theta)**4)
    # Con la que está comentada el error dá otra cosa
    return g, err_g
# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ ANÁLISIS INICIAL: SEÑALES (a, 500hz)                                        ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""
print('--------- SEÑALES (a, 500gz) ---------')
señales = datos['a']

tiempo_v, velocidad, err_t_v, err_v = calcVelocidadMedia(señales)

mostrar_velocidad(tiempo_v, velocidad, err_v)

a, err_a = ajustar_mod_velocidad(tiempo_v, velocidad, err_t_v, err_v)
g, err_g = calcGravedad(a,ANGULOS['a'],err_a,ERR_ANGULO)
print(f"Gravedad (mod. lin.): {g:.4f} ± {err_g:.4f} m/s²")

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ ANÁLISIS GENERAL: SEÑALES (a, f)                                            ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""


# Obtenermos las aceleraciones de los datos utilizando el ajuste del modelo
angulos = []
aceleraciones = []
err_aceleraciones = []
gravedades = []
FRECUENCIAS = {'a': 500, 'b': 500, 'c': 300, 'd': 500}

for sensor in SERIES:
    print(f'{sensor}, {FRECUENCIAS[sensor]}')
    señales = datos[sensor]
    
    tiempo, velocidad, err_t, err_v = calcVelocidadMedia(señales)
    
    # mostrar_velocidad(tiempo, velocidad, err_v)
    a, err_a = ajustar_mod_velocidad(tiempo, velocidad, err_t, err_v)

    angulos.append(ANGULOS[sensor])
    aceleraciones.append(a)
    err_aceleraciones.append(err_a)
    
    gravedades.append(calcGravedad(a,ANGULOS[sensor],err_a,ERR_ANGULO))
    print('-------------------------------------')

# %%
def modelo_aceleracion(theta, g, a0):
    return g * theta + a0
def modelo_angulo(a, g, theta0):
    return a/g + theta0
    # esto no es lineal, pero si observo que sin(theta) ~ theta para áng. pequeños

def ajustar_mod_gravedad(x_datos, y_datos, err_y, modelo):
    """"Ajuste ponderado (con pesos) para un modelo linel"""

    pesos = 1 / err_y
    parametros, cov = np.polyfit(x_datos, y_datos, 1, w=pesos, cov=True)
    
    residuos = y_datos - modelo(x_datos, *parametros)

    err_parametros = np.sqrt(np.diag(cov))

    # Estimadores estadísticos (solo para mostrar los est. de bondad de ajuste)
    est = estimadores_ajuste(parametros, x_datos, y_datos, cov, alpha=0.05, print_rta=True)

    return parametros, err_parametros, residuos

def mostrar_AxAcc(x_datos, y_datos, y_error, modelo, parametros, err_parametros, residuos):
    fig, ax = plt.subplots(2,1, figsize=(10,8),  constrained_layout=True,
                                gridspec_kw={'height_ratios': [1,0.3]},
                                sharex=True)

    x_modelo = np.linspace(x_datos.min(), x_datos.max(),1000)
    y_modelo = modelo(x_modelo, *parametros)
    x_modelo = np.rad2deg(x_modelo)
    x_datos = np.rad2deg(x_datos)
    # ax[0].plot(x_datos, y_datos, 'o', label='datos')
    ax[0].errorbar(x_datos,y_datos,yerr=y_error,fmt='o',capsize=4,label='datos')

    ax[0].plot(x_modelo, y_modelo, color='red', label='modelo')

    ax[0].set_ylabel('Aceleración (m/s²)',fontsize=16)
    ax[0].legend(loc='upper right', fontsize=12)

    # ax[1].plot( x_datos, residuos, 'o')
    ax[1].errorbar(x_datos,residuos,yerr=y_error,fmt='o')
    ax[1].axhline( 0 , color='red')
    ax[1].set_xlabel('Ángulo (grados)',fontsize=16)
    ax[1].set_ylabel('Residuos (m/s²)',fontsize=16)
    # margen = 0.004
    # ymin = np.round(np.min(residuos), 3) - margen
    # ymax = np.round(np.max(residuos), 3) + margen
    # ax[1].set_ylim((ymin,ymax))
    # sigma = y_error if np.isscalar(y_error) else np.mean(y_error)
    # ax[1].fill_between(X_modelo,-sigma,sigma,color='red',alpha=0.2)
    
    for axx in ax:
        axx.grid(ls=':')

    fig.align_ylabels()
    fig.legend()
    return

def mostrar_AccxA(x_datos, y_datos, y_error, modelo, parametros, err_parametros, residuos):
    fig, ax = plt.subplots(2,1, figsize=(10,8),  constrained_layout=True,
                                gridspec_kw={'height_ratios': [1,0.3]},
                                sharex=True)

    x_modelo = np.linspace(x_datos.min(), x_datos.max(),1000)


    y_modelo = modelo(x_modelo, *parametros)
    y_modelo = y_modelo
    y_datos = np.rad2deg(y_datos)
    y_error = np.rad2deg(y_error)
    # residuos = np.rad2deg(residuos)

    # ax[0].plot(x_datos, y_datos, 'o', label='datos')
    ax[0].errorbar(x_datos,y_datos,yerr=y_error,fmt='o',capsize=4,label='datos')

    ax[0].plot(x_modelo, y_modelo, color='red', label='modelo')

    ax[0].set_ylabel('Ángulo (grados)',fontsize=16)
    ax[0].legend(loc='upper right', fontsize=12)

    # ax[1].plot( x_datos, residuos, 'o')
    ax[1].errorbar(x_datos,residuos,yerr=y_error,fmt='o')
    ax[1].axhline( 0 , color='red')
    ax[1].set_xlabel('Aceleración (m/s²)',fontsize=16)
    ax[1].set_ylabel('Residuos (grados)',fontsize=16)
    # margen = 0.004
    # ymin = np.round(np.min(residuos), 3) - margen
    # ymax = np.round(np.max(residuos), 3) + margen
    # ax[1].set_ylim((ymin,ymax))
    # sigma = y_error if np.isscalar(y_error) else np.mean(y_error)
    # ax[1].fill_between(x_modelo,-sigma,sigma,color='red',alpha=0.2)
    
    for axx in ax:
        axx.grid(ls=':')

    fig.align_ylabels()
    fig.legend()
    return

# def hist_residuosAxAcc(residuos):

# %% Mostrar modelo ángulo X aceleración

x_datos = np.array(angulos)
y_datos = np.array(aceleraciones)
err_y = np.array(err_aceleraciones)
parametros, err_parametros, residuos = ajustar_mod_gravedad(x_datos, y_datos, err_y, modelo_aceleracion)

mostrar_AxAcc(x_datos, y_datos, err_y, modelo_aceleracion, parametros, err_parametros, residuos)
g = parametros[0]
err_g = err_parametros[0]
print(f"Gravedad (mod. lin.): {g:.4f} ± {err_g:.4f} m/s²")
# %% Mostrar modelo aceleración X ángulo

x_datos = np.array(aceleraciones)
y_datos = np.array(angulos) # La unidad de los ángulos condiciona el ajuste del modelo
err_y = ERR_ANGULO*np.ones(len(y_datos))

parametros, err_parametros, residuos = ajustar_mod_gravedad(x_datos, y_datos, err_y, modelo_angulo)
mostrar_AccxA(x_datos, y_datos, err_y, modelo_angulo, parametros, err_parametros, residuos)

print("=== Resultados del ajuste ===")
print(f"Pendiente m = {parametros[0]:.4f} ± {err_parametros[0]:.4f} m/s²")
print(f"Ordenada b = {parametros[1]:.4f} ± {err_parametros[1]:.4f} m/s")
# print(f"Matriz de covarianza:\n{cov}")

g = 1/parametros[0]
err_g = err_parametros[0]/(parametros[0]**2)
print(f"Gravedad (mod. lin.): {g:.4f} ± {err_g:.4f} m/s²")

# %%
