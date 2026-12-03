# Medida en la placa BrainChip AKD1000 (experimento 05e)

Los experimentos 05a-05d (Keras → entrada de 4 bits → QuantizeML + QAT → Akida v1 en el simulador) están en `scripts/` y sus resultados en `results/05*/`; ver el README principal.

Esta carpeta explica el último paso: medir los `.fbz` en el laboratorio, en la Raspberry Pi 5 con la placa AKD1000. Los comandos exactos, en orden, están en [CHECKLIST.md](CHECKLIST.md).

## 1. Paquete para el USB (en el PC)

```bat
.venv-akida\Scripts\python scripts/05e_preparar_paquete.py
```

Crea `paquete_placa/` (14.4 MB), que funciona sin el resto del repositorio. No está en git porque los `.npy` son datos de SEED, que no se pueden redistribuir.

| Contenido | Qué es |
|---|---|
| `05e_akida_hardware.py` | El script de medida. Solo necesita `akida` y `numpy` |
| `CHECKLIST.md` | Copia de [CHECKLIST.md](CHECKLIST.md) |
| `requirements.txt` | `akida==2.19.1` y `numpy` |
| `manifest.json` | Modelos, datos y resultados del simulador (05d) |
| `SHA256SUMS` | sha256 de cada `.fbz` y `.npy`; se comprueba con `sha256sum -c SHA256SUMS` |
| `modelos/<4ch_cuantiles\|62ch_uniforme3>_seed<N>/` | `model.fbz` y `sim_logits.npy` (salida del simulador), semillas 0-4 |
| `datos/<4ch_cuantiles\|62ch_uniforme3>/` | `test_inputs_uint8.npy` (sujetos 1-3, uint8 0..15) y `test_labels.npy` |

Las entradas de test son las mismas en las 5 semillas, así que van una vez por configuración.

Antes de escribir nada, el script comprueba tres cosas:

- Cada `.fbz` es el que generó 05d (sha256 de su `config.json`).
- Las entradas son uint8 en 0..15.
- En el simulador, cada `.fbz` reproduce exactamente sus `sim_logits.npy` y su accuracy.

## 2. Qué hace `05e_akida_hardware.py` (en la Raspberry)

**0. Comprobaciones.** Si alguna falla, para con un mensaje y código de salida 2, sin medir nada:

- Integridad de los ficheros (SHA256SUMS).
- Que `akida.devices()` encuentra la placa. Si no, indica qué revisar: `lspci`, el driver y `/dev/akd*`.
- Que el governor de la CPU queda en `performance`. Hace falta `sudo -E`; `--no-governor` lo salta y lo deja anotado.

**1. Precisión en placa.** Los 10 modelos (4 y 62 canales × semillas 0-4), mapeados con `hw_only=True`, sobre las 30 546 ventanas de test. Compara con el simulador:

- Porcentaje de predicciones que coinciden.
- Porcentaje de logits idénticos.
- Diferencia máxima de los logits.

**2. Barrido**, solo con la semilla 0 (un modelo de 4 canales y otro de 62): 3 ClockMode (Performance, Economy, LowPower) × 3 MapMode (AllNps, HwPr, Minimal) × 5 repeticiones. Es la medida de Álvaro Poveda ([akida-model-deployment-pipeline](https://github.com/AlvaroPRuiiz/akida-model-deployment-pipeline)). En cada repetición:

1. Cargar el `.fbz`.
2. Fijar el reloj.
3. Activar la medida de potencia.
4. Mapear con `hw_only=True`.
5. 5 muestras de calentamiento.
6. Latencia de `predict` muestra a muestra.
7. Una pasada en lote para la potencia.

La energía estimada (µJ) es potencia media (mW) × latencia media (ms). Se anota también la temperatura de la Raspberry en cada repetición.

**Resultados.** Se guardan en `resultados/<AAAAMMDD_HHMMSS>/`, dentro del paquete:

| Fichero | Contenido |
|---|---|
| `entorno.json` | Versiones, placa, governor antes y después, reloj, temperatura y `get_throttled` de la Raspberry al principio y al final |
| `precision_placa.csv` | Fase 1: una fila por modelo |
| `barrido_repeticiones.csv` | Fase 2: una fila por repetición, con los avisos (reloj, potencia) y los errores |
| `barrido_9modos.csv` | Fase 2: media y desviación por modelo y modo |
| `resumen.json` | Estado, precisión media por número de canales, modo de menor energía, matrices de confusión y avisos |
| `latencias_ms_<modelo>.npy` | Latencia de cada muestra (no se sube a git) |

Opciones útiles:

- `--max-samples 1000 --repeats 1`: prueba rápida.
- `--fases precision` o `--fases barrido`: solo una fase.
- `--prueba-en-seco`: sin placa. Mapea en el AKD1000 virtual del SDK y ejecuta en el simulador.

## Prueba en seco en el PC

| Caso | Resultado |
|---|---|
| Sin placa | Para con el mensaje de placa no detectada (código 2) y no crea resultados |
| Un `.npy` modificado | Para por SHA256SUMS (código 2) |
| Governor sin permisos (simulado con ficheros falsos, porque Windows no tiene `/sys`) | Para (código 2) |
| Governor con permisos | Lo deja en `performance` |
| `--prueba-en-seco` completo (todas las muestras, 5 repeticiones) | Los 10 modelos se mapean con `hw_only=True` en una sola secuencia de hardware (2 376 B de programa con 4 canales, 9 288 B con 62), igual en los 3 MapMode |
| | Precisión igual a 05d en los 10 (0.6037 ± 0.0135 y 0.6736 ± 0.0220), con el 100 % de logits idénticos |
| | Las 90 repeticiones del barrido terminan y se escriben todos los CSV y JSON |

Sin chip no se pueden probar dos cosas:

- El reloj y la potencia: el AKD1000 virtual no tiene `soc`, y el script lo anota como aviso.
- La ejecución en el chip.

## Notas

- La latencia es la observada desde el host alrededor de `model.predict`, no la interna del chip.
- La potencia es la que da la API de Akida, no la del sistema completo.

## Resultados

La medida del 2 de diciembre de 2026 está en `results/05e_akida_hardware/` (importada con `scripts/05e_importar_resultados.py`). La tabla del barrido y las conclusiones están en el README principal.
