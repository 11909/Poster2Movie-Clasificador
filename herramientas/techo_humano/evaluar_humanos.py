"""
Calcula el techo humano a partir de las respuestas de los anotadores.

Uso:
    python evaluar_humanos.py --clave techo_humano/clave.csv respuestas_Ana.csv respuestas_Luis.csv
    python evaluar_humanos.py --clave clave.csv respuestas_*.csv --predicciones modelo.csv

Qué reporta (en pantalla y en --salida):
- F1, precisión y recall por género débil de cada anotador, con intervalo al 95 % (bootstrap).
- "consenso": un género cuenta solo si TODOS los anotadores lo marcaron.
- Kappa de Cohen por género entre cada par de anotadores (qué tan subjetiva es la etiqueta).
- Opcional, el modelo sobre LOS MISMOS carteles (--predicciones: CSV con `id` o `codigo`
  y una columna 0/1 por género débil, con nombre en inglés o en español).

Todo se calcula sobre el subconjunto común: carteles que todos respondieron y que
NADIE reconoció. Así humanos y modelo se comparan en exactamente las mismas películas
(y con la misma proporción de positivos, que cambia el F1).
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

DEBILES = {"Misterio": "Mystery", "Crimen": "Crime", "Fantasia": "Fantasy", "Historia": "History"}


def metricas(y: np.ndarray, p: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    f1 = f1_score(y, p, zero_division=0)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        boot.append(f1_score(y[k], p[k], zero_division=0))
    inf, sup = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return {"positivos": int(y.sum()), "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0), "F1": f1, "ic95_inf": inf, "ic95_sup": sup}


def leer_predicciones(ruta: Path, clave: pd.DataFrame) -> pd.DataFrame:
    pred = pd.read_csv(ruta)
    renombrar = {en: es for es, en in DEBILES.items()} | {"Fantasía": "Fantasia"}
    pred = pred.rename(columns=renombrar)
    faltan = [g for g in DEBILES if g not in pred.columns]
    if faltan:
        raise SystemExit(f"--predicciones no tiene columnas para: {faltan}")
    llave = "codigo" if "codigo" in pred.columns else "id"
    pred = clave[["codigo", "id"]].merge(pred[[llave, *DEBILES]], on=llave)
    return pred.set_index("codigo")[list(DEBILES)].astype(int)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("respuestas", nargs="+", help="archivos respuestas_<nombre>.csv")
    a.add_argument("--clave", required=True, help="clave.csv de preparar_paquete.py")
    a.add_argument("--predicciones", help="CSV opcional del modelo (id o codigo + 4 columnas 0/1)")
    a.add_argument("--bootstrap", type=int, default=2000)
    a.add_argument("--salida", default="resultados_techo_humano")
    args = a.parse_args()

    clave = pd.read_csv(args.clave)
    anot = {}
    for ruta in args.respuestas:
        r = pd.read_csv(ruta)
        anot[str(r["anotador"].iloc[0])] = r.set_index("codigo")
    if len(anot) < 2:
        print("Aviso: con un solo anotador no hay kappa ni consenso.")

    comunes = set(clave["codigo"])
    reconocidos = set()
    for r in anot.values():
        comunes &= set(r.index)
        reconocidos |= set(r.index[r["reconozco"] == 1])
    usados = sorted(comunes - reconocidos)
    print(f"Carteles en la muestra: {len(clave)}  ·  respondidos por todos: {len(comunes)}  ·  "
          f"reconocidos por alguien (se excluyen): {len(comunes & reconocidos)}  ·  usados: {len(usados)}")

    verdad = clave.set_index("codigo").loc[usados, list(DEBILES)].astype(int)
    fuentes = {n: r.loc[usados, list(DEBILES)].astype(int) for n, r in anot.items()}
    if len(anot) >= 2:
        fuentes["consenso"] = np.minimum.reduce([f.values for f in fuentes.values()])
        fuentes["consenso"] = pd.DataFrame(fuentes["consenso"], index=usados, columns=list(DEBILES))
    if args.predicciones:
        pred = leer_predicciones(Path(args.predicciones), clave)
        sin_pred = set(usados) - set(pred.index)
        if sin_pred:
            print(f"Aviso: el modelo no tiene predicción para {len(sin_pred)} carteles; se comparan sin ellos.")
        fuentes["modelo"] = pred.reindex(usados)

    rng = np.random.default_rng(0)
    filas = []
    for nombre, f in fuentes.items():
        ok = f.notna().all(axis=1).values
        for g in DEBILES:
            m = metricas(verdad[g].values[ok], f[g].values[ok].astype(int), rng, args.bootstrap)
            filas.append({"fuente": nombre, "genero": g, **m})
    tabla = pd.DataFrame(filas)
    promedio = tabla.groupby("fuente", sort=False)["F1"].mean().rename("F1_promedio_debiles")

    kappas = []
    nombres = list(anot)
    for x, y in itertools.combinations(nombres, 2):
        for g in DEBILES:
            kappas.append({"par": f"{x} vs {y}", "genero": g,
                           "kappa": cohen_kappa_score(fuentes[x][g], fuentes[y][g]),
                           "acuerdo": float((fuentes[x][g] == fuentes[y][g]).mean())})
    kappas = pd.DataFrame(kappas)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    tabla.round(4).to_csv(salida / "f1_por_genero.csv", index=False)
    promedio.round(4).to_csv(salida / "f1_promedio.csv")
    if len(kappas):
        kappas.round(4).to_csv(salida / "kappa.csv", index=False)

    pd.set_option("display.width", 140)
    print("\nF1 por género (subconjunto común)\n")
    vista = tabla.pivot(index="genero", columns="fuente", values="F1").loc[list(DEBILES)]
    print(vista.round(3).to_string())
    print("\nPromedio de los 4 débiles\n")
    print(promedio.round(3).to_string())
    print("\nDetalle con intervalos en", salida / "f1_por_genero.csv")
    if len(kappas):
        print("\nKappa de Cohen (≈0.2 débil · ≈0.4 moderado · ≈0.6 bueno · >0.8 casi perfecto)\n")
        print(kappas.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
