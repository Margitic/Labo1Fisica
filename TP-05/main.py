# %%
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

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
# Longitud de muescas de la rejilla (en orden de aparición siguiendo ->)
L_MUESCAS = np.array([0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
L_ESPACIOS = np.ones(len(L_MUESCAS)+1)*0.006
L_TODOS = intercalar(L_ESPACIOS,L_MUESCAS)
L_PTP = np.array([0.009, 0.01, 0.011, 0.0105, 0.01, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.011, 0.01]) 

SERIES = ['a','b','c','d']
ANGULOS = {'a': np.pi/180, 'b': (np.pi*2)/180, 'c':(np.pi*3)/180, 'd':(np.pi*4)/180}

ERR_L = 0.001
ERR_ANGULO = (np.pi*0.1)/180
# ERR_ = 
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
    
    datos[serie][tasa_muestreo] = importarDatos(archivo)[:, [0,2,1]]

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
def calcVelocidad(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2
    # tiempo_promedio = tiempo

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=True)
    I_flancos = I_flancos[1]

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    test = (np.mean(L_MUESCAS)+np.mean(L_ESPACIOS))

    # Calcular velocidad
    velocidad = test / intervalos

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2
    # tiempo_medio_flancos = tiempo_flancos[:-1]

    # Errores errores y más horrores
    # ERRREL_L = ERR_L / L_PTP
    ERR_TIEMPO = tiempo[1] - tiempo[0]
    # ERRREL_TIEMPO = ERR_TIEMPO/intervalos
    # Calcular error de la velocidad
    err_velocidad = np.array([np.sqrt((ERR_L / intervalo)**2 +(ancho * ERR_TIEMPO / intervalo**2)**2) for ancho, intervalo in zip(L_PTP, intervalos)])
    print(ERR_TIEMPO)
    print(err_velocidad)
    return tiempo_medio_flancos, velocidad, ERR_TIEMPO, err_velocidad

def graficarVelocidad(tiempo, velocidad, err_velocidad):

    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo, velocidad,yerr=err_velocidad, fmt='.')

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    # margen = 0.004
    # ymin = np.round(np.min(velocidad), 3) - margen
    # ymax = np.round(np.max(velocidad), 3) + margen
    # plt.ylim(ymin, ymax)
    plt.xlabel(r"Tiempo (s)")
    plt.ylabel(r"Velocidad $(V/\mathrm{m\,s^{-1}}$)")



def calcAceleracion(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=True)
    I_flancos = I_flancos[1]

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2

    tiempo_medio, velocidad, err_velocidad = calcVelocidad(señal)

    # Calcular aceleracion
    aceleracion = np.diff(velocidad) / intervalos[:-1]

    # Errores errores y más horrores
    ERR_TIEMPO = tiempo[1] - tiempo[0]
    # ERRREL_TIEMPO = ERR_TIEMPO/intervalos
    # Calcular error de la velocidad
    ERR_ACELERACION = [np.sqrt((err_v / intervalo)**2 +(velocidad * ERR_TIEMPO / intervalo**2)**2) for velocidad, intervalo, err_v in zip(velocidad[:-1], intervalos[:-1], err_velocidad[:-1])]
    # Nuevamente asumimos la velocidad instantánea está medida en el medio de los dos picos
    plt.errorbar(tiempo_medio_flancos[:-1], aceleracion,yerr=ERR_ACELERACION, fmt='.')

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    # margen = 0.004
    # ymin = np.round(np.min(velocidad), 3) - margen
    # ymax = np.round(np.max(velocidad), 3) + margen
    # plt.ylim(ymin, ymax)
    plt.xlabel(r"Tiempo (s)")
    plt.ylabel(r"Aceleración $(m/\mathrm{m\,s^{-2}}$)")

def graficarAceleracion(tiempo, aceleracion, err_aceleracion):

    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo, aceleracion,yerr=err_aceleracion, fmt='.')

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    # margen = 0.004
    # ymin = np.round(np.min(velocidad), 3) - margen
    # ymax = np.round(np.max(velocidad), 3) + margen
    # plt.ylim(ymin, ymax)
    plt.xlabel(r"Tiempo (s)")
    plt.ylabel(r"Aceleración $(V/\mathrm{m\,s^{-2}}$)")
    
def graficarAceleracion(velocidad):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2
    # tiempo_promedio = tiempo

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=True)
    I_flancos = I_flancos[1]

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    test = (np.mean(L_MUESCAS)+np.mean(L_ESPACIOS))

    tiempo, velocidad, err_t, err_v = calcVelocidad(señal[:,[0,1]])
    # Calcular velocidad
    aceleracion = test / intervalos

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2
    # tiempo_medio_flancos = tiempo_flancos[:-1]

    # Errores errores y más horrores
    # ERRREL_L = ERR_L / L_PTP
    ERR_TIEMPO = tiempo[1] - tiempo[0]
    # ERRREL_TIEMPO = ERR_TIEMPO/intervalos
    # Calcular error de la velocidad
    err_aceleracion = np.array([np.sqrt((errv / intervalo)**2 +(v * ERR_TIEMPO / intervalo**2)**2) for v, intervalo, errv in zip(velocidad, intervalos,err_v)])
    print(ERR_TIEMPO)
    print(err_aceleracion)

    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo, aceleracion,yerr=err_aceleracion, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='residuos')

    # Con valores, el autorango de Y se rompe. Es necesario fijarlo alrededor en una escala de ord. mayor
    # margen = 0.004
    # ymin = np.round(np.min(velocidad), 3) - margen
    # ymax = np.round(np.max(velocidad), 3) + margen
    # plt.ylim(ymin, ymax)
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Aceleración (m/s²)")

    return tiempo_medio_flancos, aceleracion, ERR_TIEMPO, err_aceleracion

señal = datos['a']['150hz'][:,[0,1]]
tiempo = señal[:,0]
a, b = autoRango(datos['a']['150hz'][:,[0,1]])

# ------------GRAFICO SEÑAL VELOCIDAD ACELERACION

# %%
"""
╔═════════════════════════════════════════════════════════════════════════════╗
║ AJUSTAR UN MODELO                                                           ║
╚═════════════════════════════════════════════════════════════════════════════╝
"""

# Si la velocidad es lineal: v = v₀ + a·t
# Y sabemos que: L = ∫ v dt ≈ v_media · Δt
# Para el intervalo i: L_i ≈ (v₀ + a·t_media_i) · Δt_i
def posicion_mruv(parametros, t):
    x_inicial, v_inicial, a = parametros
    return x_inicial + v_inicial*t + a*(t**2)/2
def velocidad_mruv(parametros, t, dt):
    v_inicial, a = parametros
    v_media = v_inicial + a*t
    return v_media * dt

def ajustar_mod_velocidad(tiempo, velocidad, err_tiempo, err_velocidad):
    # ------------------------------------------------------------
    # Ajuste ponderado
    # ------------------------------------------------------------

    Y = velocidad
    dY = err_velocidad
    pesos = 1 / dY
    parametros, cov = np.polyfit(tiempo, Y, 1, w=pesos, cov=True)
    m, b = parametros
    dm, db = np.sqrt(np.diag(cov))

    print("=== Resultados del ajuste (básico) ===")
    print(f"Pendiente m = {m:.4f} ± {dm:.4f} s²/m")
    print(f"Ordenada b = {b:.4f} ± {db:.4f} s²")
    print(f"Matriz de covarianza:\n{cov}")

    # Llamada a la función de estimadores
    est = estimadores_ajuste(parametros, tiempo, Y, cov, alpha=0.05, print_rta=False)

    MARGEN = err_tiempo* 10
    X_modelo = np.linspace(np.min(tiempo)- MARGEN, np.max(tiempo) + MARGEN, 500)
    Y_modelo = m * X_modelo + b

    # plt.errorbar(tiempo, velocidad,yerr=err_velocidad, fmt='.', color='black', label='datos')
    # plt.plot(tiempo, velocidad, '.', color='black', label='datos')
    # plt.plot(X_modelo, Y_modelo, color='red', label='modelo')
    
    # plt.legend()
    # plt.grid(True, linestyle=':', color='lightgray')

    # ------------------------------------------------------------
    # Gráficos
    # ------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 6),
                                    sharex=True,
                                    gridspec_kw={'height_ratios': [0.75, 0.25]})
    fig.subplots_adjust(hspace=0.05)
    
    ax0.errorbar(tiempo, Y, yerr=dY, fmt='o', capsize=4, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='datos')
    
    ax0.plot(X_modelo, Y_modelo, 'r-', lw=2, label='modelo')
    
    
    # Banda de incerteza del modelo (1σ)
    # var_modelo = cov[0,0] * X_modelo + cov[1,1] + 2 * X_modelo * cov[0,1]
    # sigma_modelo = np.sqrt(var_modelo)
    # ax0.fill_between(X_modelo, Y_modelo - sigma_modelo, Y_modelo + sigma_modelo,
                    #  color='red', alpha=0.2, label='Banda de incerteza (1σ)')
    
    ax0.set_ylabel(R'Velocidad (m/s)', fontsize=14)
    ax0.legend()
    ax0.grid(True, linestyle=':', color='lightgray')
    
    # Guardar límites del eje X
    xlim = ax0.get_xlim()
    
    # ---- Gráfico inferior: residuos ----
    residuos = est['residuos']
    ax1.errorbar(tiempo, residuos, yerr=dY, fmt='o', capsize=3, capthick=1, 
                ecolor='blue', markersize=4, linewidth=1, alpha=0.7, label='residuos')
    ax1.axhline(0, color='red', linestyle='-', lw=1)
    ax1.set_xlabel('Tiempo (s)', fontsize=14)
    ax1.set_ylabel('Residuos (m/s)', fontsize=14)
    ax1.grid(True, linestyle=':', color='lightgray')
    ax1.set_xlim(xlim)


    # plt.axhline(med_a, color='red', ls='--', label=f'Prom. acceleración {med_a}')

    return m, dm

# def ()

# %%
# Obtenermos las aceleraciones de los datos utilizando el ajuste del modelo
aceleraciones = {}
gravedades = {}

def calcGravedad(a, theta, er_a, err_theta):
    g = a/np.sin(theta)
    err_g = np.sqrt((a**2/np.cos(theta)**2) + (a**2*err_theta**2*np.sin(theta)**2)/np.cos(theta)**4)
    return g, err_g

for sensor in SERIES:
    for frecuencia in datos[sensor].keys():

        # print(f'{sensor}, {frecuencia}')
        señal = datos[sensor][frecuencia]
        # tiempo_s1, velocidad_s1, err_t_s1, err_v_s1 = calcVelocidad(señal[:,[0,1]])
        # tiempo_s2, velocidad_s2, err_t_s2, err_v_s2 = calcVelocidad(señal[:,[0,2]])
        
        # tiempo = np.concat([tiempo_s1, tiempo_s2])
        # velocidad = np.concat([velocidad_s1, velocidad_s2])
        # err_t = err_t_s1
        # err_v = np.concat([err_v_s1, err_v_s2])

        tiempo, velocidad, err_t, err_v = calcVelocidad(señal[:,[0,1]])
        
        graficarVelocidad(tiempo, velocidad, err_v)
        a, a_err = ajustar_mod_velocidad(tiempo, velocidad, err_t, err_v)

        aceleraciones[f'({sensor},{frecuencia})'] = (a, a_err)


        gravedades[f'({sensor},{frecuencia})'] = calcGravedad(a,ANGULOS[sensor],a_err,ERR_ANGULO)

g_med = np.mean([gravedades[k][0] for k in gravedades])
err_g_med = np.sqrt(np.sum([gravedades[k][1]**2 for k in gravedades]))/len(gravedades)

print(f'Gravedad promediada: {g_med:.4f} ± {err_g_med:.4f}')
# %%