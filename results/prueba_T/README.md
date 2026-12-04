# Prueba T: SNN de 4 canales con distintos pasos temporales

Prueba en la rama `prueba-T`. No cambia nada de los experimentos 01-05.

## Qué se ha hecho

Es la SNN del experimento 03 (SpikingJelly, 4 canales, cross-subject) con el mismo protocolo: mismo split (test 1-3, val 4-5, train 6-15), z-score por sujeto, `EmotionSNN` 20 → 128 → 64 → 3, mismos hiperparámetros y mejor época por val_acc. Lo único que cambia es T, el número de pasos del rate coding. Se usan las semillas 0-4 y 3 hilos de torch por proceso, como en el 03.

- Script de una ejecución: [scripts/prueba_T_snn.py](../../scripts/prueba_T_snn.py)
- Lanzador: [scripts/prueba_T_run.py](../../scripts/prueba_T_run.py)
- Tabla y figura: [scripts/prueba_T_resumen.py](../../scripts/prueba_T_resumen.py)

## Verificación con T=50

Con T=50 sale **exactamente lo mismo que el experimento 03** en las 5 semillas: accuracy, F1, matriz de confusión, pérdida de test, mejor época e historial completo. El detalle está en [verificacion_T50.json](verificacion_T50.json).

## Resultados

![accuracy frente a T](accuracy_vs_T.png)

| T | Accuracy test | F1 macro | Entrenamiento (s/época) * | Inferencia (ms/muestra) * | Tasa por paso, capa 1 | Spikes por neurona y muestra, capa 1 | Tasa por paso, capa 2 |
|---|---|---|---|---|---|---|---|
| 1 | 0.4570 ± 0.0024 | 0.4471 ± 0.0024 | 12.1 | 0.071 | 0.092 | 0.1 | 0.227 |
| 2 | 0.4949 ± 0.0010 | 0.4906 ± 0.0012 | 15.4 | 0.071 | 0.150 | 0.3 | 0.197 |
| 5 | 0.5405 ± 0.0020 | 0.5378 ± 0.0028 | 21.2 | 0.085 | 0.143 | 0.7 | 0.196 |
| 10 | 0.5678 ± 0.0021 | 0.5660 ± 0.0024 | 36.5 | 0.106 | 0.127 | 1.3 | 0.189 |
| 25 | 0.5939 ± 0.0014 | 0.5924 ± 0.0011 | ~81 ** | 0.162 | 0.109 | 2.7 | 0.193 |
| 50 | 0.6026 ± 0.0041 | 0.6018 ± 0.0043 | 144.6 | 0.317 | 0.093 | 4.7 | 0.208 |

Media ± desviación de 5 semillas. La tabla completa, con la desviación de todas las columnas, está en [tabla_resumen.md](tabla_resumen.md) y [resumen.csv](resumen.csv). La ANN equivalente (02, 4 canales) da 0.6236.

\* Los tiempos se midieron en CPU con 5 entrenamientos a la vez (3 hilos cada uno). Sirven para comparar unas T con otras, pero no son tiempos absolutos: una ejecución sola va unas 2,3 veces más rápida.
\*\* La semilla 2 de T=25 se repitió sola (~29 s por época). La media de las otras cuatro, medidas en paralelo, es 80.7 s.

## Ejecuciones que no terminaron (T=100 y T=200)

Las 10 ejecuciones se pararon por falta de memoria del sistema. Cada proceso usa menos de 0,6 GB incluso con T=200, y las 5 de cada tanda cayeron en el mismo segundo: el sistema se quedó sin memoria por otros programas abiertos (OneDrive, Chrome, Ollama). Antes de caer llegaron a 4-10 épocas (T=100) y 6 épocas (T=200). En esas épocas la mejor val_acc fue de ~0.71 con T=100 y ~0.715 con T=200, frente a ~0.70 con T=50. No hay resultados de test.

## Conclusión provisional

- **La accuracy sube con T, pero cada vez menos.** Pasar de 1 a 10 añade 11 puntos, de 10 a 25 añade 2,6 y de 25 a 50 solo 0,9. En cambio, el coste en tiempo y en número de spikes por muestra se duplica cada vez que se duplica T. En validación, T=100 y T=200 apuntan a menos de 1 punto más por cada duplicación.
- **La tasa de disparo por paso baja al crecer T** en la capa 1 (0,15 con T=2 y 0,09 con T=50). Aun así, los spikes por muestra crecen casi en proporción a T, y en hardware neuromórfico la energía va con el número de spikes.
- **T=25** consigue el 98,5 % de la accuracy de T=50 con la mitad de pasos, de spikes y de tiempo. Es el mejor compromiso si importan la latencia y la energía. Si solo importa la accuracy, T=50.
- Ningún T alcanza a la ANN equivalente (0.6236).
