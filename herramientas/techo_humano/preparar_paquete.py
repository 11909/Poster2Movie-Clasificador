"""
Arma el paquete de carteles para medir el techo humano en los géneros débiles.

Lo corre quien coordina (no los anotadores), en un lugar con acceso al dataset
compacto (la carpeta de P2M_DATOS: metadata.parquet + base-*.parquet + equipos.parquet).

Produce dos cosas:

    <salida>/paquete/            -> se entrega a los anotadores (zip incluido)
        carteles/<codigo>.jpg       carteles con nombre anónimo (no el id de TMDB)
        muestra.csv                 codigo, archivo   (SIN géneros)
        etiquetar.py                el programa de etiquetado (ventana de escritorio)
        etiquetar_colab.py          el mismo etiquetado dentro de un notebook (Colab/Kaggle)
        jugar.bat / jugar.sh / jugar.command   lanzadores (Windows / Linux / macOS)
        LEEME.txt                   instrucciones cortas
    <salida>/techo_humano_<salida>_compartida/  -> copia del zip + aquí llegan las respuestas
                                                   (se comparte con edición a quien etiquete en Colab)
    <salida>/clave.csv           -> NO se entrega: codigo, id, title, split, generos y los 4 débiles

Uso:
    python preparar_paquete.py --datos /ruta/a/poster2movie_datos --salida techo_humano_v1
    python preparar_paquete.py --positivos 40 --negativos 80 --semilla 7

Cómo se elige la muestra:
- Por cada género débil se toman `--positivos` películas que lo tienen.
- Se agregan `--negativos` películas que no tienen NINGUNO de los 4 débiles
  (si no, cualquiera "acierta" marcando siempre algo).
- Se prefiere test, luego val y al final train (columna `split` en la clave), para
  poder comparar con predicciones del modelo que no vio esas películas
  (val/test, o las fuera de pliegue de train).
"""

import argparse
import csv
import os
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DEBILES = {"Mystery": "Misterio", "Crime": "Crimen", "Fantasy": "Fantasia", "History": "Historia"}
PRIORIDAD_SPLIT = ["test", "val", "train"]
AQUI = Path(__file__).resolve().parent

LEEME = """\
ETIQUETADO DE CARTELES - Poster2Movie

1. Necesitas Python 3.9 o mas nuevo (https://www.python.org/downloads/).
2. Descomprime el zip y abre el programa:
     Windows: doble clic en jugar.bat
     macOS:   doble clic en jugar.command (si macOS lo bloquea: clic derecho > Abrir)
     Linux:   bash jugar.sh
   La primera vez instala Pillow solo. Tambien puedes correr:  python etiquetar.py
3. Escribe tu nombre cuando lo pida y sigue las instrucciones de la pantalla.
4. Tu avance se guarda solo despues de cada cartel: puedes cerrar y seguir despues.
5. Al terminar, envia el archivo respuestas_<tu_nombre>.csv que queda en esta carpeta.

Sin instalar nada: tambien se puede etiquetar en Colab con el notebook
notebooks/techo_humano_etiquetar.ipynb del repo (pide a quien coordina que te comparta la carpeta).

Importante: no busques las peliculas en internet ni las comentes con la otra persona.
"""


def carpeta_compartida(salida: Path) -> str:
    """Carpeta que se comparte (con edición) con quien etiqueta en Colab: trae una copia del zip
    y ahí se guardan los respuestas_<nombre>.csv. Nombre único por versión, para que el acceso
    directo en el Drive de cada anotador no choque con otra carpeta. NO lleva la clave."""
    return f"techo_humano_{salida.resolve().name}_compartida"


def leer_metadata(datos: Path):
    columnas = ["id", "title", "generos", "split"]
    return pq.read_table(datos / "metadata.parquet", columns=columnas).to_pylist()


def elegir_muestra(filas, positivos: int, negativos: int, semilla: int):
    rng = random.Random(semilla)
    orden_split = {s: i for i, s in enumerate(PRIORIDAD_SPLIT)}

    def ordenar(candidatas):
        # barajar y luego ordenar (estable) por prioridad de split: test primero
        rng.shuffle(candidatas)
        return sorted(candidatas, key=lambda f: orden_split.get(f["split"], 99))

    elegidas: dict[int, dict] = {}
    for genero in DEBILES:
        ya = sum(genero in f["generos"] for f in elegidas.values())
        candidatas = ordenar([f for f in filas if genero in f["generos"] and f["id"] not in elegidas])
        faltan = max(0, positivos - ya)  # una peli de Crimen+Misterio cuenta para los dos
        if len(candidatas) < faltan:
            print(f"  aviso: solo hay {len(candidatas)} candidatas extra de {genero}")
        for f in candidatas[:faltan]:
            elegidas[f["id"]] = f

    sin_debiles = ordenar([f for f in filas if not set(f["generos"]) & DEBILES.keys() and f["id"] not in elegidas])
    for f in sin_debiles[:negativos]:
        elegidas[f["id"]] = f

    muestra = list(elegidas.values())
    rng.shuffle(muestra)
    return muestra


def extraer_carteles(datos: Path, ids: set[int]) -> dict[int, bytes]:
    imagenes = {}
    archivos = sorted(a for a in datos.glob("*.parquet") if a.name != "metadata.parquet")
    buscados = pa.array(list(ids), type=pa.int64())
    for archivo in archivos:
        # Primero solo la columna id (ligera); las imágenes se leen únicamente de los
        # grupos de filas que traen algún cartel de la muestra. Así, leyendo desde
        # Drive montado en Colab, no se baja el dataset completo (~3 GB).
        parquet = pq.ParquetFile(archivo)
        for grupo in range(parquet.num_row_groups):
            ids_grupo = parquet.read_row_group(grupo, columns=["id"])["id"]
            if not pc.any(pc.is_in(ids_grupo, value_set=buscados)).as_py():
                continue
            tabla = parquet.read_row_group(grupo, columns=["id", "imagen"])
            tabla = tabla.filter(pc.is_in(tabla["id"], value_set=buscados))
            for fila in tabla.to_pylist():
                if fila["imagen"]:
                    imagenes[fila["id"]] = fila["imagen"]
        print(f"  {archivo.name}: {len(imagenes)}/{len(ids)} carteles")
        if len(imagenes) == len(ids):
            break
    return imagenes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datos", default=os.environ.get("P2M_DATOS"), help="carpeta del dataset compacto (o P2M_DATOS)")
    p.add_argument("--salida", default="techo_humano", help="carpeta donde se arma todo")
    p.add_argument("--positivos", type=int, default=40, help="películas por cada género débil")
    p.add_argument("--negativos", type=int, default=80, help="películas sin ningún género débil")
    p.add_argument("--semilla", type=int, default=2026)
    args = p.parse_args()
    if not args.datos:
        p.error("indica --datos o define P2M_DATOS")

    datos, salida = Path(args.datos), Path(args.salida)
    paquete = salida / "paquete"
    if paquete.exists():
        p.error(f"'{paquete}' ya existe: bórralo o usa otra --salida (no se sobrescribe una muestra ya entregada)")

    print("Leyendo metadata...")
    filas = leer_metadata(datos)
    muestra = elegir_muestra(filas, args.positivos, args.negativos, args.semilla)
    print(f"Muestra: {len(muestra)} carteles. Extrayendo imágenes...")
    imagenes = extraer_carteles(datos, {f["id"] for f in muestra})
    muestra = [f for f in muestra if f["id"] in imagenes]

    (paquete / "carteles").mkdir(parents=True)
    with open(paquete / "muestra.csv", "w", newline="", encoding="utf-8") as fm, \
         open(salida / "clave.csv", "w", newline="", encoding="utf-8") as fc:
        wm, wc = csv.writer(fm), csv.writer(fc)
        wm.writerow(["codigo", "archivo"])
        wc.writerow(["codigo", "id", "title", "split", "generos", *DEBILES.values()])
        for n, f in enumerate(muestra, 1):
            codigo = f"C{n:04d}"
            archivo = f"carteles/{codigo}.jpg"
            (paquete / archivo).write_bytes(imagenes[f["id"]])
            wm.writerow([codigo, archivo])
            wc.writerow([codigo, f["id"], f["title"], f["split"], "|".join(f["generos"]),
                         *(int(g in f["generos"]) for g in DEBILES)])

    for archivo in ("etiquetar.py", "etiquetar_colab.py", "jugar.bat", "jugar.sh", "jugar.command"):
        shutil.copy(AQUI / archivo, paquete / archivo)
    (paquete / "LEEME.txt").write_text(LEEME, encoding="utf-8")
    zip_ruta = shutil.make_archive(str(salida / "paquete_etiquetado"), "zip", paquete)
    compartida = salida / carpeta_compartida(salida)
    compartida.mkdir(exist_ok=True)
    shutil.copy(zip_ruta, compartida / "paquete_etiquetado.zip")

    print("\nResumen de la muestra")
    for g, es in DEBILES.items():
        print(f"  {es:9s} {sum(g in f['generos'] for f in muestra):4d} positivos")
    sin = sum(not set(f["generos"]) & DEBILES.keys() for f in muestra)
    print(f"  {'ninguno':9s} {sin:4d}")
    for s in PRIORIDAD_SPLIT:
        print(f"  split {s:5s} {sum(f['split'] == s for f in muestra):4d}")
    print(f"\nEntrega a los anotadores: {zip_ruta}")
    print(f"Guarda (NO entregues):    {salida / 'clave.csv'}")
    print(f"Para etiquetar en Colab, comparte con edición: {compartida}  (zip + aquí llegan las respuestas)")


if __name__ == "__main__":
    main()
