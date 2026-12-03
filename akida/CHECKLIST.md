# CHECKLIST: experimento 05e en la Raspberry Pi 5 + AKD1000

Comandos en orden. Ejecútalos en un terminal de la Raspberry (o por SSH, dentro de `tmux`). Si un paso no da lo esperado, para y apunta qué salió.

Qué se mide:

1. **Precisión en placa** de los 10 modelos (4 y 62 canales × semillas 0-4) y comparación con el simulador.
2. **Barrido** de 9 modos (3 ClockMode × 3 MapMode) × 5 repeticiones, solo con la semilla 0 (un modelo de 4 canales y otro de 62).

Duración: menos de 1 min la prueba rápida y unos 55 min la medida completa (54 min en la medida del 2 de diciembre de 2026).

## 0. Antes de ir al laboratorio (en el PC)

Ya hecho si tienes `paquete_placa/` en el USB. Para rehacerlo:

```bat
.venv-akida\Scripts\python scripts/05e_preparar_paquete.py --force
```

Copia la carpeta `paquete_placa/` entera al USB.

## 1. Copiar el paquete a la Raspberry

```bash
lsblk -o NAME,SIZE,MOUNTPOINT          # busca el USB, p. ej. /media/<usuario>/<USB>
USB=/media/$USER/<nombre del USB>      # cámbialo por el punto de montaje real
cp -r "$USB/paquete_placa" ~/
cd ~/paquete_placa
sha256sum -c SHA256SUMS                # todas las líneas deben acabar en OK
```

Se trabaja en `~/paquete_placa` y no en el USB, porque el USB puede ser lento y no dejar escribir con permisos de Linux.

## 2. Entorno de Python

Se usa el entorno de [akd1000-bringup](https://github.com/AlvaroPRuiiz/akd1000-bringup):

```bash
PY=~/akd1000-bringup/.venv/bin/python  # ajusta la ruta si el entorno está en otro sitio
$PY -c "import akida, numpy; print('akida', akida.__version__, '| numpy', numpy.__version__)"
```

Esperado: `akida 2.19.1`. Si es otra versión, el script avisa y sigue, y lo deja anotado.

Si no existe ese entorno y hay internet, crea uno nuevo:

```bash
python3 -m venv ~/venv-05e && ~/venv-05e/bin/pip install -r requirements.txt
PY=~/venv-05e/bin/python
```

## 3. Comprobar la placa

```bash
lspci | grep -i brainchip              # la placa aparece en el PCIe
$PY -c "import akida; print(akida.devices())"   # debe listar un dispositivo, no []
```

Si `akida.devices()` da `[]`, sigue el manual de akd1000-bringup (driver y `examples/01_hardware_smoke.py`) antes de continuar. El script 05e también para con un mensaje si no hay placa.

## 4. Estado de la Raspberry antes de medir

```bash
vcgencmd measure_temp                  # anota la temperatura
vcgencmd get_throttled                 # esperado: throttled=0x0
```

- Fuente de alimentación oficial.
- Sin otros programas pesados abiertos.
- Ventilador puesto si lo hay.

## 5. Prueba rápida (1000 muestras, 1 repetición)

```bash
cd ~/paquete_placa
sudo -E $PY 05e_akida_hardware.py --max-samples 1000 --repeats 1
```

`sudo` hace falta para poner el governor de la CPU en `performance`. Esperado:

- `Integridad: 24 ficheros OK`, `Placa: [...]` y `Governor: {... 'performance' ...}`.
- Fase 1: 10 líneas `acc=... coincide ...%`. Lo normal es que coincida el 100 % con el simulador.
- Fase 2: 18 líneas (2 modelos × 9 modos) sin `FALLO` y con `P=... mW` (no `None`).
- Al final, `ESTADO: todo completado`.

Si sale `AVISO` sobre el reloj o la potencia, apúntalo: la medida sigue, pero sin ese dato.

## 6. Medida completa

```bash
cd ~/paquete_placa
sudo -E $PY 05e_akida_hardware.py 2>&1 | tee resultados_log_$(date +%Y%m%d_%H%M%S).txt
```

Tarda unos 55 min. No uses la Raspberry mientras tanto. Si se corta, vuelve a lanzar el mismo comando: crea otra carpeta con fecha nueva y no borra nada.

## 7. Revisar

```bash
ls resultados/                          # una carpeta por ejecución, con fecha
R=resultados/$(ls resultados | grep -v prueba | tail -1)
cat "$R/resumen.json" | head -60
column -s, -t < "$R/precision_placa.csv" | cut -c1-200
vcgencmd measure_temp; vcgencmd get_throttled
```

En `resumen.json` comprueba:

- `"status": "completed"`.
- `avisos`.
- La precisión de cada número de canales y la coincidencia con el simulador.

## 8. Copiar los resultados al USB

```bash
cd ~/paquete_placa
sudo chown -R "$USER:$USER" resultados resultados_log_*.txt   # se crearon con sudo
cp -r resultados resultados_log_*.txt "$USB/paquete_placa/"
sync && echo "copiado"
```

Expulsa el USB antes de sacarlo.

## 9. De vuelta en el PC

1. Copia `paquete_placa/resultados/<fecha>/` a `results/05e_akida_hardware/<fecha>/` del repositorio.
2. Copia los `.csv` y `.json`. Los `latencias_ms_*.npy` se quedan fuera de git.
3. Junto con el log, pásaselo a Claude para añadirlo al README.

## Si algo falla

| Mensaje | Qué hacer |
|---|---|
| `FICHEROS DANADOS O INCOMPLETOS` | Vuelve a copiar `paquete_placa/` desde el USB (paso 1) |
| `No se puede importar akida` | `$PY` no es el entorno correcto (paso 2) |
| `NO SE DETECTA LA PLACA AKD1000` | Paso 3 y manual de akd1000-bringup |
| `NO SE PUDO PONER EL GOVERNOR` | Falta `sudo -E`. Solo si no hay otra opción: `--no-governor`, que queda anotado |
| `FALLO` en una fila | La medida sigue con las demás. El error completo está en las columnas `error`/`traceback` del CSV |
| `get_throttled` distinto de `0x0` | La Raspberry ha bajado el reloj por temperatura o alimentación: apúntalo |
