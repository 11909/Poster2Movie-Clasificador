"""Piloto del OCR (paso 3 del plan después del techo humano): ¿vale la pena leer TODOS los carteles?

El techo humano y D4 dicen que lo que falta para los géneros débiles es TEXTO, no imagen. La única
forma de sacar texto del cartel es leerlo (OCR). Leer los ~60 mil carteles cuesta 1–2 noches de T4,
así que antes se prueba con una muestra (~2 mil, solo de train y val; test no se toca):

1. `elegir`   muestra fija: la mitad con algún género débil y la mitad sin ninguno.
2. `leer`     EasyOCR sobre esos carteles -> `<P2M_SALIDAS>/ocr_piloto/textos.csv` (id, texto).
              Guarda cada lote: si Colab se corta, continúa donde se quedó.
3. `resumen`  ¿cuántos carteles traen texto ADEMÁS del título? (el título no aporta: es casi
              único por película). Por género débil.
4. `senal`    ¿el texto ayuda a predecir los débiles más allá de la imagen? Regresión logística
              con validación cruzada POR FRANQUICIA, en la misma muestra:
                  A = imagen (clip_l14__centro)
                  B = imagen + texto del OCR (codificador de texto de CLIP L/14; ceros si no hay)
              Diferencia de AP (área bajo precisión-recall) por débil, B - A.

Veredicto (`veredicto`): se recomienda la corrida completa (2b) si hay texto extra en al menos
`MIN_CON_TEXTO` de los carteles Y el AP promedio de los débiles sube al menos `MIN_DELTA_AP`, con
al menos 3 de los 4 débiles hacia arriba. Es una señal barata, no una medición de release: la
corrida completa se mide igual que todo (receta, umbrales oof+val, `--comparar --intervalos`).

    python -m clasificador.ocr_piloto todo --muestra 2000
    python -m clasificador.ocr_piloto resumen          # solo con los textos ya leídos
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from clasificador import rutas
from clasificador.datos import GENEROS_DEBILES, cargar_vectores
from p2m import config, datos

MIN_PALABRAS_EXTRA = 3     # menos que esto (fuera del título) cuenta como "sin texto útil"
MIN_CON_TEXTO = 0.30       # fracción mínima de carteles con texto extra
MIN_DELTA_AP = 0.010       # subida mínima del AP promedio de los débiles
VECTORES_IMAGEN = "clip_l14__centro"
COLUMNAS = ["id", "texto"]


def carpeta() -> Path:
    return rutas.salidas() / "ocr_piloto"


# --------------------------------------------------------------------------- 1. muestra

def elegir(meta: pd.DataFrame, n: int, semilla: int = 2026) -> pd.DataFrame:
    """`n` películas de train y val (nunca test): la mitad con algún débil, la mitad sin ninguno
    (si una mitad no alcanza, se completa con la otra). Misma semilla -> misma muestra."""
    meta = meta[meta["split"].isin(["train", "val"])].copy()
    con_debil = meta["generos"].apply(lambda g: any(d in list(g) for d in GENEROS_DEBILES))
    rng = np.random.default_rng(semilla)
    orden = {m: rng.permutation(np.flatnonzero(mascara)) for m, mascara in (("con", con_debil.to_numpy()),
                                                                             ("sin", ~con_debil.to_numpy()))}
    sin = min(n - n // 2, len(orden["sin"]))
    con = min(n - sin, len(orden["con"]))       # si faltan sin débil, se completa con débiles
    sin = min(n - con, len(orden["sin"]))
    partes = [meta.iloc[np.sort(orden["con"][:con])], meta.iloc[np.sort(orden["sin"][:sin])]]
    return pd.concat(partes).sort_values("id").reset_index(drop=True)


# --------------------------------------------------------------------------- 2. leer

def leer(ids: list[int], lector=None, lote: int = 32, destino: Path | None = None) -> pd.DataFrame:
    """Texto de cada cartel con EasyOCR. Continúa un `textos.csv` a medias (no relee lo que ya está).
    `lector`: algo con `.readtext(np.ndarray, detail=0) -> list[str]` (las pruebas pasan uno falso)."""
    destino = destino or carpeta() / "textos.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    hechos = pd.read_csv(destino, keep_default_na=False) if destino.exists() else pd.DataFrame(columns=COLUMNAS)
    faltan = set(int(i) for i in ids) - set(int(i) for i in hechos["id"])
    if faltan:
        if lector is None:
            from clasificador.codificadores import cargar_ocr

            lector = cargar_ocr()
        print(f"OCR: {len(hechos)} ya leídos, faltan {len(faltan)}", flush=True)
        for archivo in datos.archivos():
            tabla = pq.read_table(archivo, columns=["id", "imagen"], filters=[("id", "in", sorted(faltan))])
            filas = tabla.to_pylist()
            for i in range(0, len(filas), lote):
                nuevos = [{"id": int(f["id"]),
                           "texto": " ".join(lector.readtext(np.array(datos.abrir_cartel(f["imagen"])), detail=0)).strip()}
                          for f in filas[i:i + lote]]
                pd.DataFrame(nuevos, columns=COLUMNAS).to_csv(destino, mode="a", index=False,
                                                              header=not destino.exists() or destino.stat().st_size == 0)
                faltan -= {f["id"] for f in nuevos}
            if filas:
                print(f"  {archivo.name}: {len(filas)} carteles; faltan {len(faltan)}", flush=True)
        if faltan:
            print(f"Aviso: {len(faltan)} ids no aparecen en el dataset (sin cartel).")
        hechos = pd.read_csv(destino, keep_default_na=False)
    hechos = hechos.drop_duplicates("id", keep="last")
    return hechos[hechos["id"].isin([int(i) for i in ids])].reset_index(drop=True)


# --------------------------------------------------------------------------- 3. resumen

def palabras(texto: str) -> list[str]:
    """Minúsculas, sin acentos, solo letras y números; palabras de 3 o más caracteres."""
    texto = unicodedata.normalize("NFKD", str(texto or "")).encode("ascii", "ignore").decode()
    return [p for p in re.findall(r"[a-z0-9]+", texto.lower()) if len(p) >= 3]


def texto_extra(titulo: str, texto: str) -> list[str]:
    """Las palabras del OCR que NO están en el título (lo que el cartel dice además de su nombre)."""
    del_titulo = set(palabras(titulo))
    return [p for p in palabras(texto) if p not in del_titulo]


def anotar(muestra: pd.DataFrame, textos: pd.DataFrame) -> pd.DataFrame:
    """Muestra + texto + palabras_extra + con_texto_extra (bool)."""
    t = muestra.merge(textos, on="id", how="inner")
    titulos = t["title"] if "title" in t else pd.Series("", index=t.index)
    t["palabras_extra"] = [len(texto_extra(a, b)) for a, b in zip(titulos, t["texto"])]
    t["con_texto"] = t["texto"].astype(str).str.strip().str.len() > 0
    t["con_texto_extra"] = t["palabras_extra"] >= MIN_PALABRAS_EXTRA
    return t


def resumen(t: pd.DataFrame) -> pd.DataFrame:
    """Fracción con algún texto y con texto extra, en toda la muestra y por género débil."""
    filas = [{"grupo": "todos", "carteles": len(t), "con_texto": t["con_texto"].mean(),
              "con_texto_extra": t["con_texto_extra"].mean(), "palabras_extra_mediana": t["palabras_extra"].median()}]
    for g in GENEROS_DEBILES:
        s = t[t["generos"].apply(lambda l, g=g: g in list(l))]
        if len(s):
            filas.append({"grupo": config.GENEROS_ES[g], "carteles": len(s), "con_texto": s["con_texto"].mean(),
                          "con_texto_extra": s["con_texto_extra"].mean(),
                          "palabras_extra_mediana": s["palabras_extra"].median()})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------- 4. señal

def vectores_texto(textos: list[str], codificar=None) -> np.ndarray:
    """Vector de texto de CLIP L/14 de cada texto; ceros si está vacío (como la variante `ocr`).
    `codificar`: función list[str] -> np.ndarray (las pruebas pasan una falsa)."""
    if codificar is None:
        from clasificador.codificadores import CodificadorCLIP

        codificar = CodificadorCLIP("clip_l14", "centro").codificar_texto
    textos = [str(x or "").strip() for x in textos]
    llenos = [i for i, x in enumerate(textos) if x]
    if not llenos:
        raise ValueError("Ningún cartel tiene texto: no hay nada que medir.")
    salida = None
    for i in range(0, len(llenos), 64):
        bloque = llenos[i:i + 64]
        v = codificar([textos[j] for j in bloque])
        if salida is None:
            salida = np.zeros((len(textos), v.shape[1]), dtype=np.float32)
        salida[bloque] = v
    return salida


def grupos(t: pd.DataFrame) -> np.ndarray:
    coleccion = t["coleccion"].fillna("").astype(str) if "coleccion" in t else pd.Series("", index=t.index)
    return np.array([config.grupo(int(i), c) for i, c in zip(t["id"], coleccion)])


def senal(t: pd.DataFrame, x_imagen: np.ndarray, x_texto: np.ndarray, pliegues: int = 5) -> pd.DataFrame:
    """AP por débil de A (imagen) y B (imagen + texto), con predicciones fuera de pliegue por franquicia."""
    x_a = x_imagen
    x_b = np.concatenate([x_imagen, x_texto], axis=1)
    g = grupos(t)
    filas = []
    for genero in GENEROS_DEBILES:
        y = t["generos"].apply(lambda l, genero=genero: int(genero in list(l))).to_numpy()
        if y.sum() < pliegues or y.sum() == len(y):
            continue
        pa, pb = np.zeros(len(y)), np.zeros(len(y))
        for entrenar, probar in GroupKFold(n_splits=pliegues).split(x_a, y, g):
            for x, p in ((x_a, pa), (x_b, pb)):
                modelo = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
                modelo.fit(x[entrenar], y[entrenar])
                p[probar] = modelo.predict_proba(x[probar])[:, 1]
        con_extra = t["con_texto_extra"].to_numpy()
        fila = {"genero": config.GENEROS_ES[genero], "positivos": int(y.sum()),
                "AP_imagen": average_precision_score(y, pa), "AP_imagen_texto": average_precision_score(y, pb)}
        fila["delta"] = fila["AP_imagen_texto"] - fila["AP_imagen"]
        if y[con_extra].sum() and not y[con_extra].all():   # solo en los carteles con texto extra
            fila["delta_con_texto_extra"] = (average_precision_score(y[con_extra], pb[con_extra])
                                             - average_precision_score(y[con_extra], pa[con_extra]))
        filas.append(fila)
    return pd.DataFrame(filas)


def veredicto(tabla_resumen: pd.DataFrame, tabla_senal: pd.DataFrame) -> dict:
    con_extra = float(tabla_resumen.loc[tabla_resumen["grupo"] == "todos", "con_texto_extra"].iloc[0])
    delta = float(tabla_senal["delta"].mean()) if len(tabla_senal) else 0.0
    suben = int((tabla_senal["delta"] > 0).sum()) if len(tabla_senal) else 0
    correr = con_extra >= MIN_CON_TEXTO and delta >= MIN_DELTA_AP and suben >= 3
    razones = []
    if con_extra < MIN_CON_TEXTO:
        razones.append(f"solo {con_extra:.0%} de los carteles trae texto además del título (mínimo {MIN_CON_TEXTO:.0%})")
    if delta < MIN_DELTA_AP:
        razones.append(f"el AP promedio de los débiles cambia {delta:+.3f} (mínimo {MIN_DELTA_AP:+.3f})")
    if suben < 3:
        razones.append(f"solo {suben} de 4 débiles sube")
    return {"correr_2b": bool(correr), "con_texto_extra": con_extra, "delta_ap_debiles": delta,
            "debiles_que_suben": suben, "razones": razones}


# --------------------------------------------------------------------------- todo junto

def correr(muestra: int, semilla: int = 2026, lector=None, codificar=None) -> dict:
    meta = datos.metadata()
    elegida = elegir(meta, muestra, semilla)
    textos = leer(elegida["id"].tolist(), lector=lector)
    t = anotar(elegida, textos)

    ids_img, x_img = cargar_vectores(VECTORES_IMAGEN)
    fila = {int(i): n for n, i in enumerate(ids_img)}
    t = t[t["id"].isin(fila.keys())].reset_index(drop=True)
    x_imagen = x_img[[fila[int(i)] for i in t["id"]]]
    x_texto = vectores_texto(t["texto"].tolist(), codificar)

    tabla_resumen, tabla_senal = resumen(t), senal(t, x_imagen, x_texto)
    decision = veredicto(tabla_resumen, tabla_senal)

    salida = rutas.RESULTADOS / "ocr_piloto"
    salida.mkdir(parents=True, exist_ok=True)
    tabla_resumen.round(4).to_csv(salida / "resumen.csv", index=False)
    tabla_senal.round(4).to_csv(salida / "senal.csv", index=False)
    t[["id", "split", "palabras_extra", "con_texto_extra"]].to_csv(salida / "muestra.csv", index=False)
    (salida / "veredicto.json").write_text(json.dumps({**decision, "muestra": len(t), "semilla": semilla},
                                                      indent=2, ensure_ascii=False))
    print("\nTexto en los carteles\n", tabla_resumen.round(3).to_string(index=False))
    print("\n¿El texto ayuda más allá de la imagen? (AP fuera de pliegue por franquicia)\n",
          tabla_senal.round(3).to_string(index=False))
    print("\nVeredicto:", "CORRER el OCR completo (2b)" if decision["correr_2b"] else "NO vale la pena el OCR completo")
    for r in decision["razones"]:
        print("  -", r)
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paso", choices=["todo", "resumen"])
    parser.add_argument("--muestra", type=int, default=2000)
    parser.add_argument("--semilla", type=int, default=2026)
    args = parser.parse_args()
    if args.paso == "todo":
        correr(args.muestra, args.semilla)
    else:
        elegida = elegir(datos.metadata(), args.muestra, args.semilla)
        print(resumen(anotar(elegida, leer(elegida["id"].tolist()))).round(3).to_string(index=False))
