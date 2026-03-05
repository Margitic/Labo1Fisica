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
L_MUESCAS = np.array([0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005])
L_ESPACIOS = np.ones(len(L_MUESCAS)+1)*0.006
L_TODOS = intercalar(L_ESPACIOS,L_MUESCAS)

# Obt. optimizando los parámetros
L_OPT = np.array([0.0008001 , 0.00049389, 0.00046608, 0.00047047, 0.00049756,
    0.00045716, 0.00051333, 0.00044755, 0.00050053, 0.00043668,
    0.00046814, 0.00047265, 0.00045539, 0.00048029, 0.00044936,
    0.0004811 , 0.00044935, 0.00042532, 0.00047709, 0.00044228,
    0.00047227, 0.00044544, 0.00043329, 0.00046381, 0.00045539,
    0.00043267, 0.00041626])
SERIES = ['a','b','c','d']

ERR_L = 0.001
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
def calcVelocidad(señal):
    tiempo = señal[:,0]
    #La derivada la calculamos en el medio
    #Se calcula la velocidad instantánea (-> paper en la entrada de la clase de la web de la materia)
    tiempo_promedio = (tiempo[:-1] + tiempo[1:]) / 2

    # Detectar cambios abruptos en la señal.
    I_flancos = indices_flancos(señal, separados=False)

    # Usar tiempo promedio entre puntos donde ocurre el salto
    tiempo_flancos = tiempo_promedio[I_flancos]
    # Calcular intervalos entre flancos consecutivos
    intervalos = np.diff(tiempo_flancos)

    # Calcular velocidad
    velocidad = L_TODOS / intervalos

    tiempo_medio_flancos = (tiempo_flancos[:-1] + tiempo_flancos[1:]) / 2

    # Errores errores y más horrores
    # ERRREL_L = ERR_L / L_TODOS
    ERR_TIEMPO = tiempo[1] - tiempo[0]
    # ERRREL_TIEMPO = ERR_TIEMPO/intervalos
    # Calcular error de la velocidad
    err_velocidad = [np.sqrt((ERR_L / intervalo)**2 +(ancho * ERR_TIEMPO / intervalo**2)**2) for ancho, intervalo in zip(L_TODOS, intervalos)]
    return tiempo_medio_flancos, velocidad, err_velocidad

def graficarVelocidad(tiempo_medio, velocidad, err_velocidad):

    # Asumimos que vel_med está medida en el medio de los dos picos
    plt.errorbar(tiempo_medio, velocidad,yerr=err_velocidad, fmt='.')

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
    I_flancos = indices_flancos(señal, separados=False)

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

def graficarAceleracion(señal):
    # ERR_ACELERACION = 
    plt.plot


señal = datos['a']['150hz'][:,[0,1]]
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

def ajustar_movimiento_acelerado(señal, L_nominal):
    """
    Ajusta un movimiento uniformemente acelerado (v = v₀ + a·t)
    a los datos de flancos, considerando que las longitudes de las muescas
    pueden tener errores sistemáticos.
    """
    tiempo = señal[:,0]
    voltaje = señal[:,1]
    
    # Detectar flancos
    idx_flancos = indices_flancos(señal, separados=False)
    t_flancos = tiempo[idx_flancos]
    
    # Número de intervalos entre flancos
    n_intervalos = len(t_flancos) - 1
    
    # Intervalos de tiempo entre flancos consecutivos
    dt = np.diff(t_flancos)
    
    # Tiempo medio de cada intervalo (asociado a la velocidad media en ese intervalo)
    t_medio = (t_flancos[:-1] + t_flancos[1:]) / 2
    
    # ---------------------------------------------------------------------
    # MÉTODO 1: Ajuste directo de velocidad vs tiempo (más simple)
    # ---------------------------------------------------------------------

    # Función de error
    def error(params, t_medio, dt, L_obs):
        L_pred = velocidad_mruv(params, t_medio, dt)
        return L_pred - L_obs
    
    # Ajuste por mínimos cuadrados
    from scipy.optimize import least_squares
    
    # Estimación inicial (v0 y a aproximados)
    v_estimada_inicial = np.mean(L_nominal / dt)
    a_estimada_inicial = 0.0
    
    result = least_squares(error, [v_estimada_inicial, a_estimada_inicial], 
                          args=(t_medio, dt, L_nominal))
    
    v0_opt, a_opt = result.x
    
    # Velocidades ajustadas en cada intervalo
    v_intervalos = v0_opt + a_opt * t_medio
    
    print(f"v0 = {v0_opt:.4f} m/s")
    print(f"a = {a_opt:.4f} m/s²")
    
    # ---------------------------------------------------------------------
    # MÉTODO 2: Ajuste de posición vs tiempo (más robusto)
    # ---------------------------------------------------------------------
    # Si x = x0 + v0·t + ½·a·t², entonces los flancos ocurren en posiciones
    # que son sumas acumuladas de las longitudes
    
    # Posiciones acumuladas (con las longitudes nominales)
    x_acum = np.cumsum(np.insert(L_nominal, 0, 0))[:len(t_flancos)]
    
    # Ajuste cuadrático: x = c0 + c1·t + c2·t²
    coef = np.polyfit(t_flancos, x_acum, 2)
    c2, c1, c0 = coef  # polyfit devuelve de mayor a menor grado
    
    # Relación con parámetros físicos
    a_fit = 2 * c2      # a = 2·c2
    v0_fit = c1         # v0 = c1
    x0_fit = c0         # x0 = c0
    
    print(f"\nAjuste cuadrático:")
    print(f"x0 = {x0_fit:.4f} m")
    print(f"v0 = {v0_fit:.4f} m/s")
    print(f"a = {a_fit:.4f} m/s²")
    
    # Velocidad instantánea: v = v0 + a·t
    v_instantanea = v0_fit + a_fit * t_flancos
    
    # ---------------------------------------------------------------------
    # Calibrar longitudes reales de las muescas
    # ---------------------------------------------------------------------
    # Una vez que tenemos v0 y a, podemos estimar la longitud real de cada intervalo
    L_reales = np.zeros_like(L_nominal)
    
    for i in range(n_intervalos):
        # La integral de v dt en el intervalo [t_i, t_{i+1}]
        # Para movimiento uniformemente acelerado:
        # L = v0·(t_{i+1}-t_i) + ½·a·(t_{i+1}² - t_i²)
        t_inicio = t_flancos[i]
        t_fin = t_flancos[i+1]
        
        L_reales[i] = v0_fit * (t_fin - t_inicio) + 0.5 * a_fit * (t_fin*2 - t_inicio*2)
    
    # Agrupar por posición en el patrón para ver el error sistemático
    n_patron = len(L_nominal)
    L_calibradas = np.zeros(n_patron)
    L_std = np.zeros(n_patron)
    
    for i in range(n_patron):
        indices = np.arange(i, len(L_reales), n_patron)
        L_calibradas[i] = np.mean(L_reales[indices])
        L_std[i] = np.std(L_reales[indices])
    
    print(f"\nLongitudes calibradas del patrón:")
    for i, (nom, cal, std) in enumerate(zip(L_nominal, L_calibradas, L_std)):
        print(f"  {i:2d}: nominal={nom*1000:.1f} mm, calibrada={cal*1000:.1f} ± {std*1000:.1f} mm")
    
    return {
        'v0': v0_fit,
        'a': a_fit,
        't_flancos': t_flancos,
        'x_flancos': x_acum,
        't_intervalos': t_medio,
        'v_intervalos': v_intervalos,
        'L_reales': L_reales,
        'L_nominal': L_nominal,
        'L_calibradas': L_calibradas,
        'L_std': L_std
    }


# Graficar resultados
def graficar_resultados(resultados, serie, frecuencia, sensor):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Gráfico 1: Posición vs Tiempo
    ax = axes[0, 0]
    ax.plot(resultados['t_flancos'], resultados['x_flancos'], 'bo-', markersize=3)
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Posición (m)')
    ax.set_title('Posición en los flancos')
    ax.grid(True)
    
    # Gráfico 2: Velocidad vs Tiempo
    ax = axes[0, 1]
    # Velocidad en intervalos
    ax.plot(resultados['t_intervalos'], resultados['v_intervalos'], 'ro', markersize=4, label='Intervalos')
    # Velocidad instantánea (modelo)
    t_cont = np.linspace(resultados['t_flancos'][0], resultados['t_flancos'][-1], 100)
    v_cont = resultados['v0'] + resultados['a'] * t_cont
    ax.plot(t_cont, v_cont, 'b-', label=f'v = {resultados["v0"]:.3f} + {resultados["a"]:.3f}·t')
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Velocidad (m/s)')
    ax.set_title('Velocidad vs Tiempo')
    ax.legend()
    ax.grid(True)
    
    # Gráfico 3: Longitudes reales vs nominales
    ax = axes[1, 0]
    indices = np.arange(len(resultados['L_reales']))
    ax.plot(indices % len(resultados['L_calibradas']), 
            resultados['L_reales']*1000, 'o', markersize=2, alpha=0.5)
    ax.plot(np.arange(len(resultados['L_calibradas'])), 
            resultados['L_calibradas']*1000, 'r', markersize=10)
    ax.set_xlabel('Posición en el patrón')
    ax.set_ylabel('Longitud (mm)')
    ax.set_title('Longitudes de intervalos: reales vs calibradas')
    ax.grid(True)
    
    # Gráfico 4: Residuos
    ax = axes[1, 1]
    residuos = resultados['L_reales'] - np.tile(resultados['L_calibradas'], 
                                                len(resultados['L_reales'])//len(resultados['L_calibradas'])+1)[:len(resultados['L_reales'])]
    ax.plot(resultados['t_intervalos'], residuos*1000, 'g.')
    ax.axhline(y=0, color='r', linestyle='-', alpha=0.3)
    ax.set_xlabel('Tiempo (s)')
    ax.set_ylabel('Residuo de longitud (mm)')
    ax.set_title('Residuos del ajuste')
    ax.grid(True)
    
    plt.suptitle(f'Serie {serie}, {frecuencia}, Sensor {sensor}')
    plt.tight_layout()
    return fig


# Procesar todos los datos
for serie in SERIES:
    for frecuencia in datos[serie].keys():
        for sensor in [1, 2]:
            señal = datos[serie][frecuencia][:, [0, sensor]]
            
            resultados = ajustar_movimiento_acelerado(señal, L_TODOS)

            fig = graficar_resultados(resultados, serie, frecuencia, sensor)
            fig.savefig(f'img/acelerado_{serie}_{frecuencia}_sensor{sensor}.png')
            plt.show()


# %%
