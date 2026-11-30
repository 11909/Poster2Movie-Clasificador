# Techo humano en los géneros débiles

Mide qué tan bien clasifica **una persona** los 17 géneros viendo **solo el cartel**, igual que el
modelo, con la muestra enriquecida en los cuatro débiles (Misterio, Crimen, Fantasía, Historia). Sirve para saber cuánto
margen real le queda al clasificador.

No necesita API keys: los carteles salen del dataset compacto (`base-*.parquet` y
`equipos.parquet`, columna `imagen`).

## 1. Preparar el paquete (quien coordina)

**Sin tener el dataset descargado:** usa el notebook `notebooks/techo_humano_paquete.ipynb` (Colab) o
`techo_humano_paquete_kaggle.ipynb` (Kaggle). Lee el dataset del Drive compartido, guarda el paquete en
`poster2movie_clasificador/techo_humano/<VERSION>/` y también tiene la celda de evaluación.

A mano, en un lugar con acceso al dataset (la carpeta de `P2M_DATOS`):

```bash
pip install pyarrow pillow
python preparar_paquete.py --datos /ruta/poster2movie_datos --salida techo_humano_v1
```

Opciones: `--positivos 40` (películas por género débil), `--negativos 80` (películas sin ningún
débil), `--semilla 2026`. Con los valores por defecto salen unos 220 carteles, unos 20 minutos por persona.

Produce:

| Archivo | Para quién |
| --- | --- |
| `techo_humano_v1/paquete_etiquetado.zip` | Se entrega a los anotadores. Carteles con código anónimo, `muestra.csv` sin géneros, `etiquetar.py` y `LEEME.txt`. |
| `techo_humano_v1/clave.csv` | **No se entrega.** Las etiquetas reales de cada código. |

La muestra toma primero películas de test, luego de val y al final de train (columna `split` de la clave).

## 2. Etiquetar (cada anotador)

### Opción A — en Colab, sin instalar ni descargar nada (recomendada)

1. Quien coordina comparte con cada anotador, como **Editor**, la carpeta
   `techo_humano/<VERSION>/techo_humano_<VERSION>_compartida/` (trae el zip; **no** trae la clave).
2. Cada anotador abre `notebooks/techo_humano_etiquetar.ipynb` en Colab, escribe su `NOMBRE` y *Ejecutar todas*.
   El notebook se conecta solo a la carpeta (enlace en `CARPETA_DRIVE`, ya puesto el de `v1`) con la API de Drive:
   no hace falta acceso directo. Etiqueta con botones dentro del notebook (`etiquetar_colab.py`) y sus respuestas se
   suben solas a la carpeta después de cada cartel.
3. Si se arma otra versión, hay que cambiar `CARPETA_DRIVE` en ese notebook.

Hay versión Kaggle (`techo_humano_etiquetar_kaggle.ipynb`): baja los carteles con el enlace de la carpeta (que debe
estar compartida con *Cualquier persona con el enlace*) y al final hay que descargar el CSV.

### Opción B — ventana de escritorio

Descargan el zip, lo descomprimen y abren el lanzador; la primera vez instala Pillow solo:

| Sistema | Cómo abrirlo |
| --- | --- |
| Windows | doble clic en `jugar.bat` |
| macOS | doble clic en `jugar.command` (si lo bloquea: clic derecho → Abrir) |
| Linux | `bash jugar.sh` |

O a mano: `pip install pillow` y `python etiquetar.py`. Al terminar suben su `respuestas_<nombre>.csv` a la
carpeta compartida.

Las dos opciones escriben el mismo CSV con el mismo orden de carteles por persona: se puede empezar en una y
terminar en la otra.

Escriben su nombre, leen las instrucciones y marcan por cartel **todos los géneros** que crean (de los 17, al menos
uno) y aparte **Reconozco la película**. Atajos (solo escritorio): `Enter`, `←`, `Ctrl+R`.

- Cada persona ve los carteles en un orden distinto.
- El avance se guarda después de cada cartel en `respuestas_<nombre>.csv`: pueden cerrar y continuar.
- Al terminar envían ese CSV.

## 3. Evaluar (quien coordina)

```bash
pip install pandas scikit-learn
python evaluar_humanos.py --clave techo_humano_v1/clave.csv respuestas_Ana.csv respuestas_Luis.csv
```

Escribe en `resultados_techo_humano/`:

- `f1_por_genero.csv`: precisión, recall, F1 e intervalo al 95 % (bootstrap) por anotador y género (17).
- `resumen.csv`: F1 macro (géneros con positivos en la muestra) y promedio de los 4 débiles por anotador.
- `kappa.csv`: kappa de Cohen y % de acuerdo entre cada par de anotadores, por género.

Además de cada persona reporta `consenso`: el género cuenta solo si **todos** lo marcaron.

Todo se mide sobre los carteles que respondieron todos y que **nadie reconoció**.

### Comparar con los modelos en los mismos carteles

Lo hace todo el notebook `E1_techo_modelos` (+ `_kaggle`). A mano:

```bash
python predicciones_modelo.py --clave clave.csv D3_l14_mapdeb_semillas_u D4_maestro --salida modelos
python evaluar_humanos.py --clave clave.csv respuestas_*.csv --predicciones modelos/modelo_*.csv
```

Con 3 o más anotadores agrega la `mayoria`; con modelos escribe además `por_acuerdo.csv`. Quien respondió
menos del 90 % de la muestra se deja fuera (`--min-cobertura`).

### Comparar con el modelo en los mismos carteles (formato del CSV)

La muestra está enriquecida con débiles: el F1 en ella **no es comparable** con el F1 del modelo en
test. Para comparar, se mide el modelo sobre los mismos carteles:

```bash
python evaluar_humanos.py --clave clave.csv respuestas_*.csv --predicciones modelo.csv
```

`modelo.csv` lleva `id` (o `codigo`) y una columna 0/1 por género con el nombre en inglés (como
`config.GENEROS`), ya con los umbrales aplicados; se evalúan los géneros que traiga. Usen predicciones que el modelo no haya
visto al entrenar: val/test, o las fuera de pliegue para las películas de train.

## Cómo leer el resultado

| Resultado | Interpretación |
| --- | --- |
| Humano ≈ modelo | El modelo está cerca del techo: el cartel no trae más información. |
| Humano ≫ modelo | Hay margen: el problema es la representación o el entrenamiento. |
| Kappa bajo (< 0.4) | La etiqueta es subjetiva: el ruido limita a cualquier modelo. |
| Humanos de acuerdo entre sí pero con F1 bajo | Probablemente hay etiquetas erróneas en el dataset. |
