"""Umbrales más estables para los géneros débiles.

Hoy cada modelo calibra sus 17 umbrales en val y se mide en esas MISMAS películas de val. Con
pocas películas (Historia: 233, Misterio: 380) el umbral se ajusta al ruido de val: en v0.2.0
Misterio pasó de 0.383 (val) a 0.306 (test) e Historia de 0.460 a 0.359. Este módulo da dos
remedios y una forma honesta de medirlos:

1. Más películas para calibrar: predicciones FUERA DE PLIEGUE de train (cada película la predice
   un modelo que no la vio, reentrenado con la misma receta; pliegues por franquicia, como en el
   apilamiento). Son ~5 veces más que val. `fuente`: "val" (como hoy), "oof" o "oof+val".
2. Umbral suavizado: en vez del pico exacto de la curva F1(umbral), el máximo de la curva
   promediada en una ventana (`ventana` pasos de 0.01). Un pico angosto suele ser ruido.

Medir así es justo: `estimar` parte val en dos mitades POR FRANQUICIA, calibra con una mitad
(más train fuera de pliegue, si la fuente lo usa), predice la otra, y repite con varias
particiones. Ninguna película se mide con un umbral que la vio. Compara todas las estrategias
con los mismos números.

    python -m clasificador.umbrales B_l14_semillas                       # solo compara estrategias
    python -m clasificador.umbrales B_l14_semillas --guardar B_l14_semillas_u --fuente oof+val --ventana 5
    python -m clasificador.evaluar B_l14_semillas_u
    python -m clasificador.umbrales --comparar B_l14_semillas_u D3_l14_map_semillas_u   # entre modelos

`modelo` puede ser un experimento normal o un ensamble (combinado sin etapa 2). Las predicciones
fuera de pliegue de cada miembro se guardan en `<P2M_SALIDAS>/predicciones/<miembro>__oof<k>.npz`
y se reutilizan: la segunda vez no se entrena nada.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from clasificador import combinado, rutas
from clasificador.datos import GENEROS, GENEROS_DEBILES, aplicar_umbrales
from clasificador.entrenar import commit_actual
from p2m import config, datos

CANDIDATOS = np.round(np.arange(0.05, 0.96, 0.01), 2)
FUENTES = ("val", "oof", "oof+val")


# --------------------------------------------------------------------------- calibrar

def curva_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """F1 de UN género (y, p de forma (n,)) en cada umbral de CANDIDATOS. Vectorizado."""
    y = np.asarray(y).astype(bool)
    si = p[:, None] >= CANDIDATOS[None, :]                       # n × umbrales
    vp = (si & y[:, None]).sum(axis=0)
    fp = (si & ~y[:, None]).sum(axis=0)
    fn = y.sum() - vp
    denominador = 2 * vp + fp + fn
    return np.where(denominador > 0, 2 * vp / np.maximum(denominador, 1), 0.0)


def suavizar(curva: np.ndarray, ventana: int) -> np.ndarray:
    """Promedio móvil centrado de `ventana` pasos (impar); en los bordes repite el extremo."""
    if ventana <= 1:
        return curva
    if ventana % 2 == 0:
        raise ValueError("La ventana debe ser impar (p. ej. 5 = ±0.02).")
    m = ventana // 2
    relleno = np.concatenate([np.full(m, curva[0]), curva, np.full(m, curva[-1])])
    return np.convolve(relleno, np.ones(ventana) / ventana, mode="valid")


def calibrar(y: np.ndarray, p: np.ndarray, ventana: int = 1) -> np.ndarray:
    """17 umbrales: el máximo de la curva F1 (suavizada si `ventana` > 1).
    Con ventana=1 da lo mismo que `datos.calibrar_umbrales`."""
    return np.array([CANDIDATOS[int(np.argmax(suavizar(curva_f1(y[:, g], p[:, g]), ventana)))]
                     for g in range(y.shape[1])])


# --------------------------------------------------------------------------- predicciones

def cargar_modelo(nombre: str) -> dict:
    ruta = rutas.ruta_modelo(nombre)
    if not ruta.exists():
        raise FileNotFoundError(f"No encuentro {ruta}: entrena (o ensambla) antes '{nombre}'.")
    guardado = torch.load(ruta, map_location="cpu", weights_only=False)
    if combinado.es_combinado(guardado) and guardado.get("apilamiento"):
        raise ValueError(f"'{nombre}' tiene etapa 2 (apilamiento): aquí solo entran experimentos "
                         "normales y ensambles. Sus umbrales ya salen de la etapa 2 en val.")
    return guardado


def miembros_y_pesos(guardado: dict) -> tuple[list[str], np.ndarray]:
    if combinado.es_combinado(guardado):
        return [m["nombre"] for m in guardado["miembros"]], np.asarray(guardado["pesos"], dtype=float)
    return [(guardado.get("experimento") or {}).get("nombre", "")], np.ones(1)


def huella_receta(experimento: dict) -> str:
    """Huella corta de la receta (sin el nombre): si cambia, la caché fuera de pliegue ya no sirve."""
    import hashlib
    import json

    receta = {k: v for k, v in experimento.items() if k not in ("nombre", "descripcion")}
    return hashlib.sha1(json.dumps(receta, sort_keys=True, default=str).encode()).hexdigest()[:12]


def oof_miembro(nombre: str, k: int = 5, semilla: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """(ids de train, probabilidades fuera de pliegue n × 17) de un experimento normal, con caché."""
    from clasificador.apilamiento import cargar_miembro, predicciones_train

    guardado = cargar_miembro(nombre)
    huella = huella_receta(guardado["experimento"])
    cache = rutas.carpeta_predicciones() / f"{nombre}__oof{k}.npz"
    if cache.exists():
        g = np.load(cache)
        # las cachés de antes no guardan la receta: se aceptan (eran de la misma receta)
        misma_receta = "receta" not in g.files or str(g["receta"]) == huella
        if int(g["semilla"]) == semilla and misma_receta:
            print(f"{nombre}: predicciones fuera de pliegue de {cache.name} (caché)")
            return g["ids_train"].astype(np.int64), g["prob_train"].astype(np.float32)
        print(f"{nombre}: la caché {cache.name} es de otra receta o semilla: se recalcula.")
    ids, _, pliegue, oof = predicciones_train({nombre: guardado}, k, semilla)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, ids_train=ids, pliegue=pliegue, prob_train=oof[nombre], semilla=semilla, receta=huella)
    return ids, oof[nombre]


def oof_modelo(guardado: dict, k: int = 5, semilla: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, y, prob) de train fuera de pliegue del modelo: el promedio con pesos de sus miembros."""
    from clasificador.ensamble import alinear

    nombres, pesos = miembros_y_pesos(guardado)
    ids, probs = alinear({n: oof_miembro(n, k, semilla) for n in nombres})
    prob = sum(p * w for p, w in zip(probs, pesos / pesos.sum()))
    if guardado.get("especialistas"):  # idea D2: sus probabilidades fuera de pliegue ya están en caché
        from clasificador.especialistas import mezclar_oof

        prob = mezclar_oof(guardado, ids, prob, k)
    meta = datos.metadata("train").set_index("id")
    y = np.array([datos.vector_generos(list(meta.at[int(i), "generos"])) for i in ids], dtype=np.int64)
    return ids, y, prob.astype(np.float32)


def predicciones_val(guardado: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ids, y, prob) de val del modelo entrenado con todo train (lo que ve la demo)."""
    from clasificador.datos import cargar_split_por_archivo
    from clasificador.evaluar import probabilidades_split

    prob, y = probabilidades_split(guardado, "val")
    vectores = guardado["vectores"] if combinado.es_combinado(guardado) else (guardado.get("vectores") or ["clip_b32__centro"])
    _, _, ids = cargar_split_por_archivo("val", vectores)
    return np.asarray(ids, dtype=np.int64), y, prob


# --------------------------------------------------------------------------- medir

def umbrales_de(fuente: str, ventana: int, y_val, p_val, y_oof=None, p_oof=None) -> np.ndarray:
    if fuente not in FUENTES:
        raise ValueError(f"fuente debe ser una de {FUENTES}, no {fuente!r}.")
    if fuente == "val":
        return calibrar(y_val, p_val, ventana)
    if y_oof is None:
        raise ValueError(f"La fuente '{fuente}' necesita predicciones fuera de pliegue de train.")
    if fuente == "oof":
        return calibrar(y_oof, p_oof, ventana)
    return calibrar(np.concatenate([y_oof, y_val]), np.concatenate([p_oof, p_val]), ventana)


def mitades_val(ids_val: np.ndarray, semilla: int) -> np.ndarray:
    """0/1 por película de val: dos mitades POR FRANQUICIA (una saga no se parte)."""
    from clasificador.apilamiento import pliegues

    meta = datos.metadata("val").set_index("id").loc[ids_val].reset_index()
    return pliegues(meta, 2, semilla).to_numpy()


def estimar(ids_val, y_val, p_val, estrategias: list[tuple[str, int]], y_oof=None, p_oof=None,
            repeticiones: int = 10) -> pd.DataFrame:
    """F1 en val de cada estrategia (fuente, ventana) SIN usar el umbral en las películas que mide.

    Por cada repetición: val se parte en dos mitades por franquicia; cada mitad se predice con
    umbrales calibrados con la otra mitad (+ train fuera de pliegue si la fuente lo usa).
    Regresa una tabla: filas = estrategias; columnas = F1 de cada género débil, su promedio,
    F1 macro, y la desviación entre repeticiones del promedio de los débiles."""
    filas = []
    debiles = [GENEROS.index(g) for g in GENEROS_DEBILES]
    for fuente, ventana in estrategias:
        f1s = []
        for r in range(repeticiones):
            mitad = mitades_val(ids_val, semilla=r)
            pred = np.zeros_like(y_val)
            for h in (0, 1):
                calib, mide = mitad != h, mitad == h
                u = umbrales_de(fuente, ventana, y_val[calib], p_val[calib], y_oof, p_oof)
                pred[mide] = aplicar_umbrales(p_val[mide], u)
            f1s.append(f1_score(y_val, pred, average=None, zero_division=0))
        f1s = np.array(f1s)                                        # repeticiones × 17
        fila = {"estrategia": f"{fuente}, ventana {ventana}"}
        fila.update({config.GENEROS_ES[GENEROS[g]]: f1s[:, g].mean() for g in debiles})
        fila["débiles"] = f1s[:, debiles].mean()
        fila["± débiles"] = f1s[:, debiles].mean(axis=1).std()
        fila["F1 macro"] = f1s.mean(axis=1).mean()
        filas.append(fila)
    return pd.DataFrame(filas).set_index("estrategia")


ESTRATEGIAS = [("val", 1), ("val", 5), ("oof", 1), ("oof", 5), ("oof+val", 1), ("oof+val", 5)]


def comparar(nombres: list[str], fuente: str = "oof+val", ventana: int = 5, k: int = 5,
             repeticiones: int = 10, guardar: bool = False) -> pd.DataFrame:
    """Tabla justa ENTRE MODELOS: a todos se les calculan los umbrales igual (`fuente`, `ventana`)
    y se miden en mitades de val que no se usaron para calcularlos. Los que no existen se saltan.
    Con `guardar`, la tabla queda en `resultados/comparacion_sin_trampa.csv`."""
    filas = []
    for nombre in nombres:
        if not rutas.ruta_modelo(nombre).exists():
            print(f"(no existe {nombre}: se salta)")
            continue
        guardado = cargar_modelo(nombre)
        ids_val, y_val, p_val = predicciones_val(guardado)
        y_oof = p_oof = None
        if fuente != "val":
            _, y_oof, p_oof = oof_modelo(guardado, k)
        fila = estimar(ids_val, y_val, p_val, [(fuente, ventana)], y_oof, p_oof, repeticiones)
        filas.append(fila.rename(index={fila.index[0]: nombre}))
    tabla = pd.concat(filas) if filas else pd.DataFrame()
    tabla.index.name = f"modelo (umbrales {fuente}, ventana {ventana})"
    if guardar and len(tabla):
        print(f"\nSin trampa ({repeticiones} particiones de val en mitades por franquicia):")
        print(tabla.to_string(float_format="{:.3f}".format))
        rutas.RESULTADOS.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(rutas.RESULTADOS / "comparacion_sin_trampa.csv", float_format="%.4f")
    return tabla


# --------------------------------------------------------------------------- guardar

def recalibrar(modelo: str, nuevo: str | None = None, fuente: str = "oof+val", ventana: int = 5,
               k: int = 5, semilla: int = 42, repeticiones: int = 10) -> tuple[pd.DataFrame, Path | None]:
    """Compara las estrategias y, si se da `nuevo`, guarda una copia del modelo con los umbrales
    de (`fuente`, `ventana`) calibrados con TODAS las películas de esa fuente."""
    if nuevo == modelo:
        raise ValueError("El modelo recalibrado no puede llamarse igual que el original.")
    guardado = cargar_modelo(modelo)
    ids_val, y_val, p_val = predicciones_val(guardado)
    usa_oof = any(f != "val" for f, _ in ESTRATEGIAS) or fuente != "val"
    y_oof = p_oof = None
    if usa_oof:
        _, y_oof, p_oof = oof_modelo(guardado, k, semilla)

    tabla = estimar(ids_val, y_val, p_val, ESTRATEGIAS, y_oof, p_oof, repeticiones)
    print(f"\n{modelo}: F1 en val sin medir con umbrales que vieron esas películas "
          f"({repeticiones} particiones de val en mitades por franquicia)")
    print(tabla.to_string(float_format="{:.3f}".format))
    carpeta = rutas.RESULTADOS / (nuevo or modelo)
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(carpeta / "umbrales_estrategias.csv", float_format="%.4f")

    if not nuevo:
        return tabla, None
    umbrales = umbrales_de(fuente, ventana, y_val, p_val, y_oof, p_oof)
    viejos = np.asarray(guardado["umbrales"], dtype=float)
    print(f"\nUmbrales nuevos ({fuente}, ventana {ventana}) de los débiles:")
    for g in GENEROS_DEBILES:
        i = GENEROS.index(g)
        print(f"  {config.GENEROS_ES[g]:<10} {viejos[i]:.2f} -> {umbrales[i]:.2f}")

    copia = dict(guardado)
    copia["umbrales"] = umbrales
    experimento = dict(guardado.get("experimento") or {})
    experimento.update({
        "nombre": nuevo, "pareja": "D",
        "descripcion": f"{modelo} con umbrales de '{fuente}' (ventana {ventana}).",
        "recalibrado_de": modelo, "umbrales": {"fuente": fuente, "ventana": ventana, "pliegues": k},
    })
    copia["experimento"], copia["commit"] = experimento, commit_actual()
    ruta = rutas.ruta_modelo(nuevo)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save(copia, ruta)
    # mismas probabilidades de val que el original: sirve como miembro de un ensamble
    np.savez(rutas.carpeta_predicciones() / f"{nuevo}.npz", ids_val=ids_val, prob_val=p_val.astype(np.float32))
    print(f"Guardado en {ruta}")
    return tabla, ruta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("modelo", nargs="?", help="experimento o ensamble, p. ej. B_l14_semillas")
    parser.add_argument("--guardar", metavar="NUEVO", default=None,
                        help="guarda una copia con los umbrales nuevos como modelos/NUEVO.pt")
    parser.add_argument("--comparar", nargs="+", metavar="MODELO", default=None,
                        help="en vez de comparar estrategias de un modelo, compara MODELOS con la misma estrategia")
    parser.add_argument("--fuente", choices=FUENTES, default="oof+val")
    parser.add_argument("--ventana", type=int, default=5, help="impar; 1 = sin suavizar")
    parser.add_argument("--pliegues", type=int, default=5)
    parser.add_argument("--repeticiones", type=int, default=10)
    args = parser.parse_args()
    if args.comparar:
        comparar(args.comparar, args.fuente, args.ventana, args.pliegues, args.repeticiones, guardar=True)
    elif args.modelo:
        recalibrar(args.modelo, args.guardar, args.fuente, args.ventana, args.pliegues, repeticiones=args.repeticiones)
    else:
        parser.error("Da un modelo, o --comparar MODELO MODELO ...")
