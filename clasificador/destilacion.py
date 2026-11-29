"""Idea D4 — Destilación: un alumno que solo ve el cartel aprende de un maestro que además leyó
la sinopsis.

Misterio e Historia casi no se distinguen en el cartel, pero sí en la sinopsis ("un detective
investiga un asesinato" contra "huye de un asesino"). El maestro ve las dos cosas; el alumno
solo el cartel (la demo solo tiene el cartel), y aprende a imitar las probabilidades del maestro
además de las etiquetas. Las probabilidades del maestro dicen cosas que las etiquetas 0/1 no:
"esta película es un poco de misterio aunque TMDB no lo diga", y eso suaviza el ruido de las
etiquetas en los géneros ambiguos.

Pasos:
    python -m clasificador.sinopsis                              # vectores texto_mpnet__sinopsis (GPU recomendada)
    python -m clasificador.entrenar experimentos/D4_maestro.yaml # maestro: cartel + sinopsis
    python -m clasificador.destilacion D4_maestro                # sus probabilidades fuera de pliegue en train
    python -m clasificador.entrenar experimentos/D4_alumno.yaml  # alumno: solo cartel, pérdida "destilacion"

El alumno aprende de las probabilidades del maestro FUERA DE PLIEGUE (cada película de train la
predice un maestro que no la vio): si no, el maestro solo repetiría las etiquetas que memorizó.
Se guardan en `<P2M_SALIDAS>/predicciones/<maestro>__oof5.npz` (mismo archivo y formato que usa
`clasificador.umbrales`). El maestro nunca entra a un .pt de la demo.
"""

import argparse

import numpy as np

from clasificador import rutas
from clasificador.datos import GENEROS, GENEROS_DEBILES

PLIEGUES = 5
SEMILLA = 42


def ruta_maestro(maestro: str, k: int = PLIEGUES):
    return rutas.carpeta_predicciones() / f"{maestro}__oof{k}.npz"


def objetivos(experimento: dict, ids: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Lo que la pérdida recibe como objetivo para esas películas de train.

    Sin destilación: las etiquetas `y` tal cual. Con destilación: las etiquetas y, pegadas a la
    derecha, las probabilidades fuera de pliegue del maestro (n × 34), en el mismo orden que `ids`."""
    perdida = experimento.get("perdida") or {}
    if perdida.get("tipo") != "destilacion":
        return y
    maestro = perdida["maestro"]
    ruta = ruta_maestro(maestro)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encuentro las probabilidades fuera de pliegue del maestro ({ruta}). Corre antes "
            f"`python -m clasificador.destilacion {maestro}` (y antes, entrena el maestro).")
    guardado = np.load(ruta)
    fila = {int(i): n for n, i in enumerate(guardado["ids_train"])}
    faltan = [int(i) for i in ids if int(i) not in fila]
    if faltan:
        raise ValueError(f"El maestro '{maestro}' no tiene probabilidades de {len(faltan)} películas de train "
                         f"(p. ej. {faltan[:3]}): ¿le faltan vectores de sinopsis?")
    q = guardado["prob_train"][[fila[int(i)] for i in ids]].astype(np.float32)
    return np.concatenate([np.asarray(y, dtype=np.float32), q], axis=1)


def preparar_maestro(maestro: str, k: int = PLIEGUES) -> dict:
    """Calcula (o reutiliza) las probabilidades fuera de pliegue del maestro y dice qué tan bueno es,
    con métricas sobre ESAS probabilidades (no las vio ningún maestro que las predijo)."""
    import pandas as pd
    from sklearn.metrics import average_precision_score, f1_score

    from clasificador.datos import aplicar_umbrales
    from clasificador.umbrales import calibrar, oof_miembro
    from p2m import config, datos

    ids, q = oof_miembro(maestro, k, SEMILLA)
    meta = datos.metadata("train").set_index("id")
    y = np.array([datos.vector_generos(list(meta.at[int(i), "generos"])) for i in ids])
    ap = [average_precision_score(y[:, g], q[:, g]) if y[:, g].any() else np.nan for g in range(len(GENEROS))]
    f1 = f1_score(y, aplicar_umbrales(q, calibrar(y, q)), average=None, zero_division=0)
    tabla = pd.DataFrame({"genero": GENEROS, "genero_es": [config.GENEROS_ES[g] for g in GENEROS],
                          "AP": ap, "F1": f1})
    carpeta = rutas.RESULTADOS / maestro
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(carpeta / f"maestro_oof{k}.csv", index=False, float_format="%.4f")
    resumen = {"mAP": float(np.nanmean(ap)), "F1_macro": float(f1.mean()),
               **{g: float(f1[GENEROS.index(g)]) for g in GENEROS_DEBILES}}
    print(f"\nMaestro {maestro} sobre train fuera de pliegue ({len(ids)} películas): "
          f"mAP {resumen['mAP']:.3f} | F1 macro {resumen['F1_macro']:.3f}")
    print("  " + " | ".join(f"{config.GENEROS_ES[g]} {resumen[g]:.3f}" for g in GENEROS_DEBILES))
    return resumen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("maestro", help="experimento maestro ya entrenado, p. ej. D4_maestro")
    parser.add_argument("--pliegues", type=int, default=PLIEGUES)
    args = parser.parse_args()
    preparar_maestro(args.maestro, args.pliegues)
