# Laboratorio de Física I: análisis de datos experimentales en Python

Trabajos prácticos de **Laboratorio de Física I** (verano 2026), Licenciatura en Ciencias de Datos, FCEN – UBA. Son trabajos grupales: el repositorio original es [Juan-IB/flab1](https://github.com/Juan-IB/flab1).

En cada TP se miden datos en el laboratorio (con cronómetro, fotogate o sensor de fuerza) y se procesan en Python:
- limpieza y filtrado de valores atípicos;
- estadística descriptiva e histogramas;
- ajustes lineales y no lineales con propagación de incertezas;
- bondad de ajuste (R², χ², p-valor) y análisis de residuos.

| TP | Experimento | Técnicas de análisis | Resultado |
|---|---|---|---|
| [TP2](TP-02/tp2.ipynb) | Período de un péndulo medido con cronómetro por distintos observadores | Filtrado de outliers, histogramas (Sturges y Rice), media, moda y FWHM | T = 1,17 ± 0,10 s |
| [TP3](TP-03/tp3.ipynb) | 100 mediciones del período de un péndulo de 1 m | Convergencia de estimadores, ajuste gaussiano, fracción dentro de μ ± σ | T = 2,026 ± 0,007 s; el 68 % de los datos cae en μ ± σ |
| [TP4](TP-04/informe4.ipynb) | Período en función de la longitud del péndulo | Linealización T² = (4π²/g)·L, ajuste lineal ponderado, residuos | g = 9,62 ± 0,13 m/s² (R² = 0,9986) |
| [TP5](TP-05/) | Carrito en plano inclinado con rejilla y fotogate | Procesamiento de señales: digitalización, detección de flancos por derivada, velocidades y aceleración | g = 8,3 ± 1,4 m/s²; solo dos ángulos resultaron válidos |
| [TP6](TP-06/) | Sistema masa-resorte con sensor de fuerza | Ley de Hooke (ajuste lineal) y ajuste sinusoidal del movimiento armónico simple | k ≈ 28,6 N/m |

## Estructura

```
Labo1Fisica/
├── TP-02/  tp2.ipynb + datasets/ (registros de cronómetro por observador)
├── TP-03/  tp3.ipynb + datasets/ + periodos.npy
├── TP-04/  informe4.ipynb + periodos.csv
├── TP-05/  reentrega.py (versión final), main.py (primera entrega), funciones.py + datasets/ (señales del fotogate)
├── TP-06/  main.py + datasets/ (sensor de fuerza, masa vs. largo y frecuencia)
└── requirements.txt
```

Los notebooks de los TP2 a TP4 incluyen los gráficos y resultados guardados, así que se pueden leer directamente en GitHub.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
cd TP-05        # o TP-06
python reentrega.py   # en TP-06: python main.py
```

Los notebooks se armaron en Google Colab y descargan los datos con `gdown`. Para correrlos localmente, salteá esa celda: los mismos archivos están en la carpeta `datasets/` de cada TP.
