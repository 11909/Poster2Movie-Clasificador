"""
Calcula el techo humano a partir de las respuestas de los anotadores (17 géneros).

Uso:
    python evaluar_humanos.py --clave techo_humano/clave.csv respuestas_Ana.csv respuestas_Luis.csv
    python evaluar_humanos.py --clave clave.csv respuestas_*.csv --predicciones modelo_v040.csv modelo_maestro.csv

Qué reporta (en pantalla y en --salida):
- F1, precisión y recall por género de cada anotador, con intervalo al 95 % (bootstrap).
- F1 macro de los 17 (solo géneros con positivos en la muestra) y promedio de los 4 débiles.
- "consenso": un género cuenta solo si TODOS los anotadores lo marcaron.
- "mayoria" (con 3 o más anotadores): cuenta si lo marcó más de la mitad.
- Kappa de Cohen por género entre cada par de anotadores (qué tan subjetiva es la etiqueta).
- Opcional, uno o varios modelos sobre LOS MISMOS carteles (--predicciones: CSV con `id` o `codigo`
  y una columna 0/1 por género, con el nombre en inglés como en config.GENEROS; se evalúan los
  géneros que traiga). Cada modelo se llama como su archivo sin `modelo_` ni `.csv`. Los arma
  `predicciones_modelo.py`.
- Con modelos: `por_acuerdo.csv`, en los 4 débiles, qué fracción marca cada fuente según cuántos
  humanos marcaron el género (0, 1, ..., todos), aparte para positivos y negativos de TMDB. Responde
  "¿el modelo acierta donde los humanos se dividen?" (p. ej. un maestro que leyó la sinopsis).
- `--min-cobertura` (0.9 por defecto): un anotador que respondió menos de esa fracción de la
  muestra se deja fuera (si no, el subconjunto común se encoge a sus pocos carteles).

Todo se calcula sobre el subconjunto común: carteles que todos respondieron y que NADIE
reconoció. Así humanos y modelo se comparan en exactamente las mismas películas.

Ojo: la muestra está enriquecida con los 4 débiles (para medirlos con más carteles). Los otros
13 géneros aparecen con la frecuencia que les toque, y algunos pueden tener muy pocos positivos:
miren la columna `positivos` y el intervalo antes de sacar conclusiones de esos.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

GENEROS = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary", "Drama",
    "Family", "Fantasy", "History", "Horror", "Mystery", "Romance",
    "Science Fiction", "Thriller", "War", "Western",
]
DEBILES = ["Mystery", "Crime", "Fantasy", "History"]
ES = {"Action": "Acción", "Adventure": "Aventura", "Animation": "Animación", "Comedy": "Comedia",
      "Crime": "Crimen", "Documentary": "Documental", "Drama": "Drama", "Family": "Familia",
      "Fantasy": "Fantasía", "History": "Historia", "Horror": "Terror", "Mystery": "Misterio",
      "Romance": "Romance", "Science Fiction": "Ciencia ficción", "Thriller": "Thriller",
      "War": "Guerra", "Western": "Western"}


def metricas(y: np.ndarray, p: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(y), len(y))
        boot.append(f1_score(y[k], p[k], zero_division=0))
    inf, sup = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
    return {"positivos": int(y.sum()), "marcados": int(p.sum()),
            "precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
            "F1": f1_score(y, p, zero_division=0), "ic95_inf": inf, "ic95_sup": sup}


def verdad_desde_clave(clave: pd.DataFrame) -> pd.DataFrame:
    generos = clave.set_index("codigo")["generos"].fillna("").str.split("|")
    return pd.DataFrame({g: generos.apply(lambda lista, g=g: int(g in lista)) for g in GENEROS})


def nombre_modelo(ruta: Path) -> str:
    """`modelo_D4_maestro.csv` -> `D4_maestro`."""
    nombre = Path(ruta).stem
    return nombre[len("modelo_"):] if nombre.startswith("modelo_") else nombre


def por_acuerdo(verdad: pd.DataFrame, humanos: dict, fuentes: dict) -> pd.DataFrame:
    """En cada débil: carteles agrupados por (etiqueta de TMDB, cuántos humanos lo marcaron), y la
    fracción que marca cada fuente que no es humana (modelos, consenso, mayoría)."""
    votos = sum(f for f in humanos.values())
    filas = []
    for g in DEBILES:
        for real in (1, 0):
            for k in range(len(humanos) + 1):
                elegidos = (verdad[g] == real) & (votos[g] == k)
                if not elegidos.any():
                    continue
                fila = {"genero": g, "genero_es": ES[g], "tmdb": real, "humanos_que_lo_marcan": k,
                        "carteles": int(elegidos.sum())}
                for nombre, f in fuentes.items():
                    if nombre in humanos or g not in f.columns:
                        continue
                    fila[nombre] = float(f.loc[elegidos, g].mean())
                filas.append(fila)
    return pd.DataFrame(filas)


def leer_predicciones(ruta: Path, clave: pd.DataFrame) -> pd.DataFrame:
    pred = pd.read_csv(ruta)
    pred = pred.rename(columns={es: en for en, es in ES.items()})
    columnas = [g for g in GENEROS if g in pred.columns]
    if not columnas:
        raise SystemExit("--predicciones no tiene ninguna columna de género (nombres en inglés, como config.GENEROS).")
    llave = "codigo" if "codigo" in pred.columns else "id"
    pred = clave[["codigo", "id"]].merge(pred[[llave, *columnas]], on=llave)
    return pred.set_index("codigo")[columnas].astype(int)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("respuestas", nargs="+", help="archivos respuestas_<nombre>.csv")
    a.add_argument("--clave", required=True, help="clave.csv de preparar_paquete.py")
    a.add_argument("--predicciones", nargs="+", default=[],
                   help="CSV opcionales de modelos (id o codigo + columnas 0/1 por género)")
    a.add_argument("--min-cobertura", type=float, default=0.9,
                   help="deja fuera a quien respondió menos de esta fracción de la muestra")
    a.add_argument("--bootstrap", type=int, default=2000)
    a.add_argument("--salida", default="resultados_techo_humano")
    args = a.parse_args()

    clave = pd.read_csv(args.clave)
    anot = {}
    for ruta in args.respuestas:
        r = pd.read_csv(ruta)
        cobertura = r["codigo"].nunique() / len(clave)
        if cobertura < args.min_cobertura:
            print(f"Se deja fuera {ruta}: respondió {r['codigo'].nunique()} de {len(clave)} carteles "
                  f"({cobertura:.0%} < --min-cobertura {args.min_cobertura:.0%}).")
            continue
        faltan = [g for g in GENEROS if g not in r.columns]
        if faltan:
            raise SystemExit(f"{ruta} no trae los 17 géneros (¿versión vieja del etiquetado?). Faltan: {faltan}")
        anot[str(r["anotador"].iloc[0])] = r.set_index("codigo")
    if not anot:
        raise SystemExit("Ningún anotador cubre la muestra: baja --min-cobertura.")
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

    verdad = verdad_desde_clave(clave).loc[usados]
    fuentes = {n: r.loc[usados, GENEROS].astype(int) for n, r in anot.items()}
    humanos = dict(fuentes)
    if len(anot) >= 2:
        fuentes["consenso"] = pd.DataFrame(np.minimum.reduce([f.values for f in humanos.values()]),
                                           index=usados, columns=GENEROS)
    if len(anot) >= 3:
        votos = sum(f.values for f in humanos.values())
        fuentes["mayoria"] = pd.DataFrame((votos * 2 > len(anot)).astype(int), index=usados, columns=GENEROS)
    for ruta in args.predicciones:
        pred = leer_predicciones(Path(ruta), clave)
        nombre = nombre_modelo(ruta)
        sin_pred = set(usados) - set(pred.index)
        if sin_pred:
            print(f"Aviso: {nombre} no tiene predicción para {len(sin_pred)} carteles; se comparan sin ellos.")
        fuentes[nombre] = pred.reindex(usados)

    rng = np.random.default_rng(0)
    filas = []
    for nombre, f in fuentes.items():
        for g in GENEROS:
            if g not in f.columns:
                continue
            ok = f[g].notna().values
            m = metricas(verdad[g].values[ok], f[g].values[ok].astype(int), rng, args.bootstrap)
            filas.append({"fuente": nombre, "genero": g, "genero_es": ES[g], "debil": g in DEBILES, **m})
    tabla = pd.DataFrame(filas)

    con_pos = tabla[tabla["positivos"] > 0]
    resumen = pd.DataFrame({
        "F1_macro": con_pos.groupby("fuente", sort=False)["F1"].mean(),
        "generos_en_macro": con_pos.groupby("fuente", sort=False)["F1"].size(),
        "F1_promedio_debiles": tabla[tabla["debil"]].groupby("fuente", sort=False)["F1"].mean(),
    })

    kappas = []
    for x, y in itertools.combinations(list(anot), 2):
        for g in GENEROS:
            kappas.append({"par": f"{x} vs {y}", "genero": g, "genero_es": ES[g], "debil": g in DEBILES,
                           "kappa": cohen_kappa_score(fuentes[x][g], fuentes[y][g]),
                           "acuerdo": float((fuentes[x][g] == fuentes[y][g]).mean())})
    kappas = pd.DataFrame(kappas)

    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)
    tabla.round(4).to_csv(salida / "f1_por_genero.csv", index=False)
    resumen.round(4).to_csv(salida / "resumen.csv")
    if len(kappas):
        kappas.round(4).to_csv(salida / "kappa.csv", index=False)
    acuerdo = por_acuerdo(verdad, humanos, fuentes) if args.predicciones and len(anot) >= 2 else None
    if acuerdo is not None:
        acuerdo.round(4).to_csv(salida / "por_acuerdo.csv", index=False)

    pd.set_option("display.width", 160)
    vista = tabla.pivot(index="genero", columns="fuente", values="F1")
    vista.insert(0, "positivos", verdad.sum().reindex(vista.index))
    orden = DEBILES + [g for g in GENEROS if g not in DEBILES]
    vista = vista.loc[[g for g in orden if g in vista.index]]
    vista.index = [f"{ES[g]}{' *' if g in DEBILES else ''}" for g in vista.index]
    print("\nF1 por género (subconjunto común; * = débil)\n")
    print(vista.round(3).to_string())
    print("\nResumen\n")
    print(resumen.round(3).to_string())
    print("\nDetalle con intervalos en", salida / "f1_por_genero.csv")
    if len(kappas):
        print("\nKappa de Cohen (≈0.2 débil · ≈0.4 moderado · ≈0.6 bueno · >0.8 casi perfecto)\n")
        k = kappas.pivot(index="genero_es", columns="par", values="kappa")
        print(k.round(3).to_string())
    if acuerdo is not None:
        print("\n¿Qué marca cada fuente según cuántos humanos marcaron el género? (débiles; tmdb 1 = sí lo es)\n")
        print(acuerdo.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
