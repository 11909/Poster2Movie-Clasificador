"""Predicciones de uno o varios modelos sobre los carteles de la muestra del techo humano.

Uso (con P2M_DATOS y P2M_SALIDAS definidos, como en los notebooks):
    python herramientas/techo_humano/predicciones_modelo.py --clave techo_humano/v1/clave.csv \
        D3_l14_mapdeb_semillas_u D4_alumno_semillas_u D4_maestro --salida techo_humano/v1/modelos

Por cada modelo escribe `<salida>/modelo_<nombre>.csv` con:
- `codigo`, `id`;
- una columna 0/1 por género (nombre en inglés, como config.GENEROS), con los umbrales del modelo
  (los mismos que en val: no se recalibra nada);
- `p_<género>`: la probabilidad, para análisis aparte.

Es el formato que lee `evaluar_humanos.py --predicciones`.

Usa los vectores ya calculados (contrato 1), así que no necesita GPU ni descargar CLIP. Sirve
para un .pt normal (contrato 2) y para uno combinado (contrato 4); también para un maestro de la
idea D4, que además usa los vectores de la sinopsis (`texto_*`).

OJO: la muestra v1 son películas de TEST. Esto NO es para elegir modelos (la regla: ninguna
decisión con test). Sirve para el reporte: comparar modelos ya publicados o ya descartados con los
humanos en los mismos carteles.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from clasificador import combinado, rutas  # noqa: E402
from clasificador.datos import GENEROS, aplicar_umbrales, cargar_vectores  # noqa: E402


def como_combinado(guardado: dict) -> dict:
    """Un .pt normal como combinado de un miembro (mismas probabilidades, mismos umbrales).
    Igual que `predictor.como_combinado`, sin importar los codificadores."""
    if combinado.es_combinado(guardado):
        return guardado
    return combinado.armar([guardado], guardado["umbrales"], experimento=guardado.get("experimento"))


def vectores_de(nombres: list[str], ids: list[int]) -> tuple[dict[str, np.ndarray], list[int]]:
    """({archivo: matriz alineada con los ids que están en TODOS los archivos}, esos ids)."""
    tablas = {}
    for nombre in dict.fromkeys(nombres):
        ids_archivo, x = cargar_vectores(nombre)
        tablas[nombre] = ({int(i): n for n, i in enumerate(ids_archivo)}, x)
    presentes = [i for i in ids if all(i in fila_de for fila_de, _ in tablas.values())]
    return {n: x[[fila_de[i] for i in presentes]] for n, (fila_de, x) in tablas.items()}, presentes


def predecir(nombre_o_ruta: str, ids: list[int]) -> tuple[pd.DataFrame, str]:
    """(tabla con id, 17 columnas 0/1 y 17 `p_<género>`, nombre del modelo)."""
    guardado = torch.load(rutas.ruta_modelo(nombre_o_ruta), map_location="cpu", weights_only=False)
    nombre = (guardado.get("experimento") or {}).get("nombre") or Path(str(nombre_o_ruta)).stem
    guardado = como_combinado(guardado)
    xs, presentes = vectores_de(guardado["vectores"], ids)
    if not presentes:
        raise SystemExit(f"{nombre}: ninguno de los carteles de la clave está en sus vectores {guardado['vectores']}.")
    dims = {v: x.shape[1] for v, x in xs.items()}
    prob = combinado.probabilidades(guardado, combinado.cargar_cabezas(guardado, dims),
                                    combinado.cargar_etapa2(guardado), xs,
                                    combinado.cargar_especialistas(guardado, dims))
    marcas = aplicar_umbrales(prob, np.asarray(guardado["umbrales"]))
    tabla = pd.DataFrame(marcas, columns=GENEROS)
    tabla.insert(0, "id", presentes)
    for g, columna in zip(GENEROS, prob.T):
        tabla[f"p_{g}"] = columna.round(4)
    return tabla, nombre


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("modelos", nargs="+", help="experimentos o ensambles ya entrenados (o rutas a .pt)")
    a.add_argument("--clave", required=True, help="clave.csv de preparar_paquete.py")
    a.add_argument("--salida", default="modelos_techo_humano")
    args = a.parse_args()

    clave = pd.read_csv(args.clave)
    ids = [int(i) for i in clave["id"]]
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    for modelo in args.modelos:
        tabla, nombre = predecir(modelo, ids)
        tabla = clave[["codigo", "id"]].merge(tabla, on="id")
        if len(tabla) < len(clave):
            print(f"Aviso: {nombre} no tiene vectores para {len(clave) - len(tabla)} carteles de la clave.")
        ruta = salida / f"modelo_{nombre}.csv"
        tabla.to_csv(ruta, index=False)
        print(f"{nombre}: {len(tabla)} carteles -> {ruta}")


if __name__ == "__main__":
    main()
