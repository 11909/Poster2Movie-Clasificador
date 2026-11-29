"""Diagnóstico de los géneros débiles — pasos 0b y 0c del plan pesimista (sin entrenar nada).

Todo sale de predicciones que ya existen: val del modelo entrenado con todo train y train fuera de
pliegue (la caché de `umbrales`). Los umbrales se calibran SOLO con train fuera de pliegue
(`--fuente oof`), así ninguna película de val se predice con un umbral que la vio.

    python -m clasificador.diagnostico confusiones D3_l14_mapdeb_semillas_u
    python -m clasificador.diagnostico cambios B_l14_semillas_u D3_l14_mapdeb_semillas_u --genero Fantasía
    python -m clasificador.diagnostico auditoria D3_l14_mapdeb_semillas_u --por-genero 30

1. `confusiones` (0b): por cada género débil, con qué géneros REALES vienen sus falsos positivos
   (¿los "misterios" que no lo son, son thrillers?) y qué géneros PREDICE el modelo en sus falsos
   negativos. → `resultados/diagnostico/<modelo>/confusiones.csv` y `resumen.csv`.
2. `cambios` (0b): entre dos modelos, las películas de val de un género que uno acierta y el otro
   no (p. ej. la Fantasía que pierde v0.4.0 contra v0.3.0) y con qué géneros vienen.
   → `resultados/diagnostico/<nuevo>/cambios_<género>.csv` y `cambios_<género>_resumen.csv`.
3. `auditoria` (0c): en TRAIN fuera de pliegue, las películas donde el modelo está más seguro de
   que la etiqueta está mal (probabilidad muy alta sin la etiqueta, o muy baja con ella), para
   revisarlas a mano. Nunca usa val ni test. → `resultados/diagnostico/<modelo>/auditoria.csv`.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clasificador import rutas
from clasificador.datos import GENEROS, GENEROS_DEBILES, aplicar_umbrales
from clasificador.umbrales import cargar_modelo, oof_modelo, predicciones_val, umbrales_de
from p2m import config, datos

ES = config.GENEROS_ES


def nombre_genero(texto: str) -> str:
    """'Misterio', 'misterio' o 'Mystery' -> 'Mystery'."""
    for g in GENEROS:
        if texto.lower() in (g.lower(), ES[g].lower()):
            return g
    raise ValueError(f"Género desconocido: {texto!r}.")


def carpeta(modelo: str) -> Path:
    c = rutas.RESULTADOS / "diagnostico" / modelo
    c.mkdir(parents=True, exist_ok=True)
    return c


def prediccion_val(modelo: str, fuente: str = "oof", ventana: int = 5, k: int = 5):
    """(ids, y, prob, pred, umbrales) de val, con umbrales calibrados en train fuera de pliegue."""
    guardado = cargar_modelo(modelo)
    ids, y, prob = predicciones_val(guardado)
    y_oof = p_oof = None
    if fuente != "val":
        _, y_oof, p_oof = oof_modelo(guardado, k)
    if fuente != "oof":
        print(f"AVISO: con la fuente '{fuente}' los umbrales vieron val: las cuentas de val salen optimistas.")
    u = umbrales_de(fuente, ventana, y, prob, y_oof, p_oof)
    return ids, y, prob, aplicar_umbrales(prob, u), u


def metadata(split: str, ids: np.ndarray) -> pd.DataFrame:
    meta = datos.metadata(split).set_index("id").loc[ids]
    titulo = meta["title"] if "title" in meta else pd.Series("", index=meta.index)
    return pd.DataFrame({"id": ids, "titulo": titulo.to_numpy(),
                         "generos": ["|".join(g) for g in meta["generos"]]})


# --------------------------------------------------------------------------- 0b: confusiones

def tabla_confusiones(y: np.ndarray, pred: np.ndarray, generos=GENEROS_DEBILES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(confusiones, resumen). confusiones: por género, tipo (FP: géneros reales de sus falsos
    positivos; FN: géneros que el modelo predijo en sus falsos negativos), otro género, películas
    y porcentaje del total de FP o FN. resumen: positivos, predichos, precisión, recall, F1."""
    filas, resumen = [], []
    for g in generos:
        i = GENEROS.index(g)
        fp = (pred[:, i] == 1) & (y[:, i] == 0)
        fn = (pred[:, i] == 0) & (y[:, i] == 1)
        vp = int(((pred[:, i] == 1) & (y[:, i] == 1)).sum())
        precision = vp / max(vp + int(fp.sum()), 1)
        recall = vp / max(int(y[:, i].sum()), 1)
        resumen.append({"genero": ES[g], "positivos": int(y[:, i].sum()), "predichos": int(pred[:, i].sum()),
                        "aciertos": vp, "falsos_positivos": int(fp.sum()), "falsos_negativos": int(fn.sum()),
                        "precision": precision, "recall": recall,
                        "F1": 2 * precision * recall / max(precision + recall, 1e-12)})
        for tipo, cuales, matriz in (("FP", fp, y), ("FN", fn, pred)):
            total = int(cuales.sum())
            sin_otro = int((matriz[cuales][:, [j for j in range(len(GENEROS)) if j != i]].sum(axis=1) == 0).sum())
            for j, h in enumerate(GENEROS):
                if j == i:
                    continue
                n = int(matriz[cuales, j].sum())
                if n:
                    filas.append({"genero": ES[g], "tipo": tipo, "otro_genero": ES[h], "peliculas": n,
                                  "porcentaje": n / total})
            if sin_otro:
                filas.append({"genero": ES[g], "tipo": tipo, "otro_genero": "(ningún otro)", "peliculas": sin_otro,
                              "porcentaje": sin_otro / max(total, 1)})
    confusiones = pd.DataFrame(filas)
    if len(confusiones):
        confusiones = confusiones.sort_values(["genero", "tipo", "peliculas"], ascending=[True, True, False])
    return confusiones, pd.DataFrame(resumen)


def confusiones(modelo: str, fuente: str = "oof", ventana: int = 5, k: int = 5, top: int = 5) -> Path:
    _, y, _, pred, u = prediccion_val(modelo, fuente, ventana, k)
    tabla, resumen = tabla_confusiones(y, pred)
    resumen["umbral"] = [u[GENEROS.index(g)] for g in GENEROS_DEBILES]
    c = carpeta(modelo)
    tabla.to_csv(c / "confusiones.csv", index=False, float_format="%.4f")
    resumen.to_csv(c / "resumen.csv", index=False, float_format="%.4f")
    print(f"\n{modelo} en val (umbrales de '{fuente}', ventana {ventana}):")
    print(resumen.to_string(index=False, float_format="{:.3f}".format))
    for g in GENEROS_DEBILES:
        for tipo, texto in (("FP", "sus falsos positivos en realidad son"), ("FN", "en sus falsos negativos predijo")):
            t = tabla[(tabla["genero"] == ES[g]) & (tabla["tipo"] == tipo)].head(top)
            lista = ", ".join(f"{r.otro_genero} {r.porcentaje:.0%}" for r in t.itertuples())
            print(f"  {ES[g]:<9} {texto}: {lista}")
    print(f"→ {c / 'confusiones.csv'}")
    return c / "confusiones.csv"


# --------------------------------------------------------------------------- 0b: cambios entre modelos

def tabla_cambios(ids, y, pred_ref, pred_nuevo, prob_ref, prob_nuevo, genero: str, meta: pd.DataFrame):
    """Películas de val donde los dos modelos difieren en `genero`: perdidas/ganadas (positivos que
    uno acierta y el otro no) y falsos positivos nuevos/quitados."""
    i = GENEROS.index(genero)
    yi, a, b = y[:, i] == 1, pred_ref[:, i] == 1, pred_nuevo[:, i] == 1
    tipos = {"perdida": yi & a & ~b, "ganada": yi & ~a & b,
             "falso_positivo_nuevo": ~yi & ~a & b, "falso_positivo_quitado": ~yi & a & ~b}
    filas = []
    for tipo, cuales in tipos.items():
        for n in np.flatnonzero(cuales):
            filas.append({"tipo": tipo, **meta.iloc[n].to_dict(),
                          "p_ref": float(prob_ref[n, i]), "p_nuevo": float(prob_nuevo[n, i])})
    detalle = pd.DataFrame(filas, columns=["tipo", "id", "titulo", "generos", "p_ref", "p_nuevo"])
    # con qué otros géneros vienen las perdidas y las ganadas (la pregunta de Fantasía)
    resumen = []
    for tipo in ("perdida", "ganada"):
        cuales = tipos[tipo]
        for j, h in enumerate(GENEROS):
            if j != i and int(y[cuales, j].sum()):
                resumen.append({"tipo": tipo, "otro_genero": ES[h], "peliculas": int(y[cuales, j].sum()),
                                "porcentaje": float(y[cuales, j].mean())})
    resumen = pd.DataFrame(resumen, columns=["tipo", "otro_genero", "peliculas", "porcentaje"])
    resumen = resumen.sort_values(["tipo", "peliculas"], ascending=[False, False])
    cuentas = {t: int(c.sum()) for t, c in tipos.items()}
    return detalle, resumen, cuentas


def cambios(ref: str, nuevo: str, genero: str = "Fantasía", fuente: str = "oof", ventana: int = 5, k: int = 5) -> Path:
    g = nombre_genero(genero)
    ids_r, y_r, prob_r, pred_r, _ = prediccion_val(ref, fuente, ventana, k)
    ids_n, y_n, prob_n, pred_n, _ = prediccion_val(nuevo, fuente, ventana, k)
    comunes = np.intersect1d(ids_r, ids_n)
    fr = {int(v): n for n, v in enumerate(ids_r)}
    fn = {int(v): n for n, v in enumerate(ids_n)}
    a = [fr[int(v)] for v in comunes]
    b = [fn[int(v)] for v in comunes]
    detalle, resumen, cuentas = tabla_cambios(comunes, y_r[a], pred_r[a], pred_n[b], prob_r[a], prob_n[b], g,
                                              metadata("val", comunes))
    c = carpeta(nuevo)
    sufijo = ES[g].lower().replace("í", "i").replace("á", "a").replace(" ", "_")
    detalle.to_csv(c / f"cambios_{sufijo}.csv", index=False, float_format="%.4f")
    resumen.to_csv(c / f"cambios_{sufijo}_resumen.csv", index=False, float_format="%.4f")
    print(f"\n{ES[g]} en val, {ref} → {nuevo}: " + " · ".join(f"{t.replace('_', ' ')} {n}" for t, n in cuentas.items()))
    for tipo in ("perdida", "ganada"):
        t = resumen[resumen["tipo"] == tipo].head(5)
        print(f"  {tipo}s vienen con: " + ", ".join(f"{r.otro_genero} {r.porcentaje:.0%}" for r in t.itertuples()))
    print(f"→ {c / f'cambios_{sufijo}.csv'}")
    return c / f"cambios_{sufijo}.csv"


# --------------------------------------------------------------------------- 0c: auditoría de etiquetas

def tabla_auditoria(ids, y, prob, meta: pd.DataFrame, por_genero: int = 30, generos=GENEROS_DEBILES) -> pd.DataFrame:
    """Por género: las `por_genero` películas sin la etiqueta con la probabilidad más ALTA
    ("¿le falta la etiqueta?") y las que la tienen con la probabilidad más BAJA ("¿le sobra?")."""
    filas = []
    for g in generos:
        i = GENEROS.index(g)
        for tipo, mascara, orden in (("le_falta?", y[:, i] == 0, -1), ("le_sobra?", y[:, i] == 1, 1)):
            candidatos = np.flatnonzero(mascara)
            elegidos = candidatos[np.argsort(orden * prob[candidatos, i], kind="stable")[:por_genero]]
            for n in elegidos:
                filas.append({"genero": ES[g], "tipo": tipo, **meta.iloc[n].to_dict(),
                              "probabilidad": float(prob[n, i]), "revision": ""})
    return pd.DataFrame(filas)


def auditoria(modelo: str, por_genero: int = 30, k: int = 5) -> Path:
    ids, y, prob = oof_modelo(cargar_modelo(modelo), k)
    tabla = tabla_auditoria(ids, y, prob, metadata("train", ids), por_genero)
    c = carpeta(modelo)
    tabla.to_csv(c / "auditoria.csv", index=False, float_format="%.4f")
    print(f"\n{len(tabla)} películas de train para revisar a mano (columna 'revision': ok / etiqueta mal / dudosa)")
    print(f"→ {c / 'auditoria.csv'}")
    return c / "auditoria.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="accion", required=True)
    p = sub.add_parser("confusiones", help="0b: con qué se confunde cada género débil en val")
    p.add_argument("modelo")
    p = sub.add_parser("cambios", help="0b: qué películas de un género gana o pierde un modelo contra otro")
    p.add_argument("ref")
    p.add_argument("nuevo")
    p.add_argument("--genero", default="Fantasía")
    p = sub.add_parser("auditoria", help="0c: posibles etiquetas mal puestas en train (fuera de pliegue)")
    p.add_argument("modelo")
    p.add_argument("--por-genero", type=int, default=30)
    for nombre, s in sub.choices.items():
        if nombre != "auditoria":
            s.add_argument("--fuente", choices=["oof", "oof+val", "val"], default="oof",
                           help="de dónde salen los umbrales (oof: no ven val)")
            s.add_argument("--ventana", type=int, default=5)
        s.add_argument("--pliegues", type=int, default=5)
    args = parser.parse_args()
    if args.accion == "confusiones":
        confusiones(args.modelo, args.fuente, args.ventana, args.pliegues)
    elif args.accion == "cambios":
        cambios(args.ref, args.nuevo, args.genero, args.fuente, args.ventana, args.pliegues)
    else:
        auditoria(args.modelo, args.por_genero, args.pliegues)
