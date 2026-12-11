# Prueba T: SNN de 4 canales con distintos pasos temporales

Prueba en la rama `prueba-T`. No cambia nada de los experimentos 01-05.

## Qué se ha hecho

Es la SNN del experimento 03 (SpikingJelly, 4 canales, cross-subject) con el mismo protocolo: mismo split (test 1-3, val 4-5, train 6-15), z-score por sujeto, `EmotionSNN` 20 → 128 → 64 → 3, mismos hiperparámetros y mejor época por val_acc. Lo único que cambia es T, el número de pasos del rate coding: 1, 2, 5, 10, 25, 35 y 50, con las semillas 0-4.

- Script de una ejecución: [scripts/prueba_T_snn.py](../../scripts/prueba_T_snn.py)
- Lanzador: [scripts/prueba_T_run.py](../../scripts/prueba_T_run.py)
- Tabla y figura: [scripts/prueba_T_resumen.py](../../scripts/prueba_T_resumen.py)

Con T=50 sale exactamente lo mismo que en el experimento 03 en las 5 semillas ([verificacion_T50.json](verificacion_T50.json)).

## Resultados

![accuracy frente a T](accuracy_vs_T.png)

| T | Val accuracy (mejor época) | Test accuracy | Test F1 macro | Spikes por neurona y muestra, capa 1 |
|---|---|---|---|---|
| 1 | 0.4922 ± 0.0012 | 0.4570 ± 0.0024 | 0.4471 ± 0.0024 | 0.1 |
| 2 | 0.5422 ± 0.0025 | 0.4949 ± 0.0010 | 0.4906 ± 0.0012 | 0.3 |
| 5 | 0.6084 ± 0.0010 | 0.5405 ± 0.0020 | 0.5378 ± 0.0028 | 0.7 |
| 10 | 0.6511 ± 0.0026 | 0.5678 ± 0.0021 | 0.5660 ± 0.0024 | 1.3 |
| 25 | 0.6850 ± 0.0017 | 0.5939 ± 0.0014 | 0.5924 ± 0.0011 | 2.7 |
| 35 | 0.6948 ± 0.0021 | 0.6016 ± 0.0033 | 0.5993 ± 0.0028 | 3.2 |
| 50 | 0.7018 ± 0.0016 | 0.6026 ± 0.0041 | 0.6018 ± 0.0043 | 4.7 |

Media ± desviación de 5 semillas. La val accuracy es `best_val_acc` de cada `metrics.json`. El resto de columnas (tiempos, tasas por paso, mejor época) está en [tabla_resumen.md](tabla_resumen.md) y [resumen.csv](resumen.csv).

## Conclusión

- La accuracy sube con T, cada vez menos.
- En validación sigue subiendo hasta T=50: de 35 a 50 gana 0,7 puntos, más que la variación entre semillas.
- En test, T=35 y T=50 dan lo mismo (0.6016 y 0.6026).
- Los spikes por neurona y muestra crecen casi en proporción a T.
- T se elige con validación, no con test. Con ese criterio, de los T probados el mejor es T=50, el del experimento 03.
