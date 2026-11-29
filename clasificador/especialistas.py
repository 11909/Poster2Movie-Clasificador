"""Idea D2 — Especialistas con negativos difíciles para los géneros débiles.

El modelo general se equivoca sobre todo por PRECISIÓN: en test (v0.2.0) Misterio tiene 0.25,
porque llama "misterio" a muchos thrillers. Un especialista es una cabeza binaria de UN género
(¿es Misterio, sí o no?) que entrena dando más peso a los negativos con los que se confunde:

    Misterio  contra  Thriller, Crimen, Terror        que NO son misterio
    Historia  contra  Drama, Guerra                   que NO son históricas
    Fantasía  contra  Aventura, Familia, Animación    que NO son fantasía
    Crimen    contra  Thriller, Acción, Drama         que NO son de crimen

Mismos vectores y misma cabeza que v0.2.0 (CLIP L/14, MLP 512×256), salida de 1, paro temprano con
el AP del género en val, 3 semillas. Su probabilidad se mezcla con la del modelo general:

    p[g] = (1 - alfa) · p_general[g] + alfa · p_especialista

`alfa` (0, 0.25, 0.5, 0.75 o 1) se elige con las predicciones FUERA DE PLIEGUE de train (val no se
toca), y luego todo se mide sin trampa con `clasificador.umbrales` (val en mitades por franquicia).

Dos pasos, separados a propósito:

1. `entrenar` (lo caro; NO depende del modelo general): entrena cada especialista y sus 5
   pliegues. Se puede correr en paralelo con D3 y D4. Queda en caché:
       <P2M_SALIDAS>/modelos/especialistas/ESP_<Género>_s<semilla>.pt
       <P2M_SALIDAS>/predicciones/ESP_<Género>_s<semilla>__oof5.npz   y   ESP_<Género>_s<semilla>.npz (val)
2. `armar` (minutos): mezcla los especialistas con un modelo general (o con el mejor de una lista
   de candidatos, `--base auto`) y guarda un combinado con la clave `especialistas` (contrato 4).

    python -m clasificador.especialistas entrenar                         # los 4 débiles, 3 semillas
    python -m clasificador.especialistas entrenar --generos Misterio Historia
    python -m clasificador.especialistas armar B_l14_semillas_u B_l14_semillas_esp
    python -m clasificador.especialistas armar auto D2_final --candidatos B_l14_semillas_u D3_l14_map_semillas_u
"""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from clasificador import combinado, rutas
from clasificador.cabezas import construir_cabeza
from clasificador.datos import GENEROS, GENEROS_DEBILES, cargar_split
from clasificador.entrenar import commit_actual
from p2m import config, datos

CONFUSIONES = {
    "Mystery": ["Thriller", "Crime", "Horror"],
    "History": ["Drama", "War"],
    "Fantasy": ["Adventure", "Family", "Animation"],
    "Crime": ["Thriller", "Action", "Drama"],
}
RECETA = {
    "vectores": ["clip_l14__centro"],
    "cabeza": {"tipo": "mlp", "ocultas": [512, 256], "activacion": "gelu", "layernorm": True, "dropout": 0.5},
    "tasa": 3e-4, "weight_decay": 1e-3, "lote": 256, "epocas": 200, "paciencia": 10,
    "peso_dificil": 3.0,     # cuánto pesa un negativo difícil (un negativo fácil pesa 1)
}
SEMILLAS = (42, 1, 2)
PLIEGUES = 5
SEMILLA_PLIEGUES = 42        # los mismos pliegues que `umbrales` y el apilamiento
ALFAS = (0.0, 0.25, 0.5, 0.75, 1.0)
REFERENCIA = "B_l14_semillas_u"   # v0.3.0


def genero_de(nombre: str) -> str:
    """'Misterio' o 'Mystery' -> 'Mystery'."""
    if nombre in GENEROS:
        return nombre
    inverso = {es.lower(): en for en, es in config.GENEROS_ES.items()}
    if nombre.lower() in inverso:
        return inverso[nombre.lower()]
    raise ValueError(f"Género desconocido: {nombre!r}")


def nombre_especialista(genero: str, semilla: int) -> str:
    return f"ESP_{genero}_s{semilla}"


def huella(genero: str, receta: dict) -> str:
    texto = json.dumps({"genero": genero, "confusiones": CONFUSIONES.get(genero), **receta}, sort_keys=True)
    return hashlib.sha1(texto.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- entrenar

def pesos_muestra(y: np.ndarray, g: int, peso_dificil: float, genero: str) -> np.ndarray:
    """1 para positivos y negativos fáciles; `peso_dificil` para los negativos que tienen algún
    género con el que `genero` se confunde."""
    confusos = [GENEROS.index(c) for c in CONFUSIONES.get(genero, [])]
    dificil = (y[:, g] == 0) & (y[:, confusos].any(axis=1) if confusos else False)
    return np.where(dificil, peso_dificil, 1.0).astype(np.float32)


def entrenar_binaria(receta: dict, genero: str, semilla: int, x_tr: np.ndarray, y_tr: np.ndarray,
                     x_val: np.ndarray, y_val: np.ndarray) -> tuple[torch.nn.Module, float, int]:
    """Una cabeza de un género. Paro temprano con el AP del género en val. (cabeza, AP, época)."""
    g = GENEROS.index(genero)
    torch.manual_seed(semilla)
    cabeza = construir_cabeza(receta["cabeza"], x_tr.shape[1], 1)
    optimizador = torch.optim.AdamW(cabeza.parameters(), lr=receta["tasa"], weight_decay=receta["weight_decay"])
    xt = torch.tensor(x_tr)
    yt = torch.tensor(y_tr[:, g:g + 1], dtype=torch.float32)
    wt = torch.tensor(pesos_muestra(y_tr, g, receta["peso_dificil"], genero))[:, None]
    xv = torch.tensor(x_val)
    mejor, sin_mejorar, mejor_estado, epoca = -1.0, 0, None, 0
    for epoca in range(1, receta["epocas"] + 1):
        cabeza.train()
        for i in torch.randperm(len(xt)).split(receta["lote"]):
            optimizador.zero_grad()
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(cabeza(xt[i]), yt[i], weight=wt[i])
            perdida.backward()
            optimizador.step()
        cabeza.eval()
        with torch.no_grad():
            p = torch.sigmoid(cabeza(xv))[:, 0].numpy()
        ap = average_precision_score(y_val[:, g], p) if y_val[:, g].any() else 0.0
        if ap > mejor:
            mejor, sin_mejorar = ap, 0
            mejor_estado = {k: v.clone() for k, v in cabeza.state_dict().items()}
        else:
            sin_mejorar += 1
            if sin_mejorar >= receta["paciencia"]:
                break
    cabeza.load_state_dict(mejor_estado)
    return cabeza.eval(), float(mejor), epoca


@torch.no_grad()
def _predecir(cabeza, x) -> np.ndarray:
    return torch.sigmoid(cabeza(torch.tensor(x)))[:, 0].numpy().astype(np.float32)


def rutas_especialista(genero: str, semilla: int, k: int = PLIEGUES) -> dict:
    nombre = nombre_especialista(genero, semilla)
    return {"modelo": rutas.carpeta_modelos() / "especialistas" / f"{nombre}.pt",
            "oof": rutas.carpeta_predicciones() / f"{nombre}__oof{k}.npz",
            "val": rutas.carpeta_predicciones() / f"{nombre}.npz"}


def listo(genero: str, semilla: int, receta: dict, k: int = PLIEGUES) -> bool:
    r = rutas_especialista(genero, semilla, k)
    if not all(p.exists() for p in r.values()):
        return False
    return torch.load(r["modelo"], map_location="cpu", weights_only=False).get("huella") == huella(genero, receta)


def entrenar(generos=GENEROS_DEBILES, semillas=SEMILLAS, receta: dict | None = None, k: int = PLIEGUES) -> pd.DataFrame:
    """Entrena (o reutiliza) cada especialista: el final con todo train y sus k pliegues."""
    from clasificador.apilamiento import pliegues

    receta = {**RECETA, **(receta or {})}
    x_tr, y_tr, ids_tr = cargar_split("train", receta["vectores"])
    x_val, y_val, ids_val = cargar_split("val", receta["vectores"])
    ids_tr = np.asarray(ids_tr, dtype=np.int64)
    meta = datos.metadata("train").set_index("id").loc[ids_tr].reset_index()
    pliegue = pliegues(meta, k, SEMILLA_PLIEGUES).to_numpy()
    filas = []
    for genero in [genero_de(g) for g in generos]:
        g = GENEROS.index(genero)
        n_dificiles = int((pesos_muestra(y_tr, g, receta["peso_dificil"], genero) > 1).sum())
        print(f"\n{config.GENEROS_ES[genero]}: {int(y_tr[:, g].sum())} positivos, {n_dificiles} negativos "
              f"difíciles ({', '.join(config.GENEROS_ES[c] for c in CONFUSIONES.get(genero, []))})")
        for semilla in semillas:
            nombre = nombre_especialista(genero, semilla)
            r = rutas_especialista(genero, semilla, k)
            if listo(genero, semilla, receta, k):
                guardado = torch.load(r["modelo"], map_location="cpu", weights_only=False)
                print(f"  {nombre}: ya entrenado (caché), AP val {guardado['ap_val']:.4f}")
                filas.append({"especialista": nombre, "genero": genero, "semilla": semilla,
                              "AP_val": guardado["ap_val"], "epoca": guardado["epoca"]})
                continue
            oof = np.full(len(x_tr), np.nan, dtype=np.float32)
            for p in range(k):
                fuera = pliegue == p
                cabeza, ap, epoca = entrenar_binaria(receta, genero, semilla, x_tr[~fuera], y_tr[~fuera], x_val, y_val)
                oof[fuera] = _predecir(cabeza, x_tr[fuera])
                print(f"  {nombre} pliegue {p}: época {epoca}, AP val {ap:.4f}", flush=True)
            cabeza, ap, epoca = entrenar_binaria(receta, genero, semilla, x_tr, y_tr, x_val, y_val)
            for ruta in r.values():
                ruta.parent.mkdir(parents=True, exist_ok=True)
            np.savez(r["oof"], ids_train=ids_tr, prob_train=oof, pliegue=pliegue)
            np.savez(r["val"], ids_val=np.asarray(ids_val, dtype=np.int64), prob_val=_predecir(cabeza, x_val))
            torch.save({"genero": genero, "semilla": semilla, "receta": receta, "huella": huella(genero, receta),
                        "vectores": receta["vectores"], "arquitectura": receta["cabeza"],
                        "capa": cabeza.state_dict(), "ap_val": ap, "epoca": epoca, "commit": commit_actual()},
                       r["modelo"])
            print(f"  {nombre}: final época {epoca}, AP val {ap:.4f}", flush=True)
            filas.append({"especialista": nombre, "genero": genero, "semilla": semilla, "AP_val": ap, "epoca": epoca})
    return pd.DataFrame(filas)


def cargar(genero: str, semillas=SEMILLAS, k: int = PLIEGUES) -> dict:
    """Lo entrenado de un especialista: capas por semilla y sus probabilidades (promedio de semillas)
    fuera de pliegue en train y en val, por id."""
    capas, oof, val, receta = [], [], [], None
    for semilla in semillas:
        r = rutas_especialista(genero, semilla, k)
        if not all(p.exists() for p in r.values()):
            raise FileNotFoundError(f"Falta el especialista {nombre_especialista(genero, semilla)}: corre "
                                    f"`python -m clasificador.especialistas entrenar --generos {genero}`.")
        guardado = torch.load(r["modelo"], map_location="cpu", weights_only=False)
        receta = guardado["receta"]
        capas.append(guardado["capa"])
        o, v = np.load(r["oof"]), np.load(r["val"])
        oof.append(dict(zip(o["ids_train"].tolist(), o["prob_train"])))
        val.append(dict(zip(v["ids_val"].tolist(), v["prob_val"])))
    promedio = lambda tablas: {i: float(np.mean([t[i] for t in tablas])) for i in tablas[0]}  # noqa: E731
    return {"genero": genero, "semillas": list(semillas), "capas": capas, "receta": receta,
            "oof": promedio(oof), "val": promedio(val)}


def alinear(por_id: dict, ids: np.ndarray, que: str) -> np.ndarray:
    faltan = [int(i) for i in ids if int(i) not in por_id]
    if faltan:
        raise ValueError(f"El especialista no tiene {que} de {len(faltan)} películas (p. ej. {faltan[:3]}).")
    return np.array([por_id[int(i)] for i in ids], dtype=np.float32)


def mezclar_oof(guardado: dict, ids: np.ndarray, prob: np.ndarray, k: int = PLIEGUES) -> np.ndarray:
    """Las probabilidades fuera de pliegue de un modelo con especialistas (para `umbrales`)."""
    for e in guardado.get("especialistas") or []:
        esp = cargar(e["genero"], e.get("semillas", SEMILLAS), k)
        prob = combinado.mezclar(prob, GENEROS.index(e["genero"]), alinear(esp["oof"], ids, "train"), e["alfa"])
    return prob


# --------------------------------------------------------------------------- armar

def elegir_alfa(y: np.ndarray, p_general: np.ndarray, p_esp: np.ndarray, ventana: int) -> tuple[float, dict]:
    """El alfa con mejor F1 (en el umbral de la curva suavizada) en train fuera de pliegue.
    Empate -> el más chico (menos cambio)."""
    from clasificador.umbrales import curva_f1, suavizar

    f1s = {}
    for alfa in ALFAS:
        curva = curva_f1(y, (1 - alfa) * p_general + alfa * p_esp)
        f1s[alfa] = float(curva[int(np.argmax(suavizar(curva, ventana)))])
    return max(ALFAS, key=lambda a: (round(f1s[a], 4), -a)), f1s


def elegir_base(candidatos: list[str], referencia: str = REFERENCIA, **kw) -> tuple[str, pd.DataFrame]:
    """El candidato con mejor promedio de débiles cuyo F1 macro no baja del de la referencia
    (medidos igual, sin trampa). Si ninguno, la referencia."""
    nombres = list(dict.fromkeys([referencia, *candidatos]))
    from clasificador.umbrales import comparar

    tabla = comparar(nombres, **kw)
    if referencia not in tabla.index:
        raise FileNotFoundError(f"No encuentro la referencia {referencia}.")
    macro_ref = tabla.at[referencia, "F1 macro"]
    validos = tabla[tabla["F1 macro"] >= macro_ref - 1e-9]
    elegido = validos["débiles"].idxmax()
    print(f"\nComparación sin trampa de los candidatos:\n{tabla.to_string(float_format='{:.3f}'.format)}")
    print(f"Base elegida: {elegido}")
    return elegido, tabla


def armar(base: str, nuevo: str, generos=GENEROS_DEBILES, semillas=SEMILLAS, fuente: str = "oof+val",
          ventana: int = 5, k: int = PLIEGUES, repeticiones: int = 10, candidatos: list[str] | None = None,
          referencia: str = REFERENCIA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mezcla los especialistas con el modelo `base` (o `auto`: el mejor de `candidatos`) y guarda
    `modelos/<nuevo>.pt`. Regresa (tabla por especialista, comparación sin trampa base vs nuevo)."""
    from clasificador.predictor import como_combinado
    from clasificador.umbrales import cargar_modelo, estimar, oof_modelo, predicciones_val, umbrales_de

    if base == "auto":
        base, _ = elegir_base(candidatos or [], referencia, fuente=fuente, ventana=ventana, k=k,
                              repeticiones=repeticiones)
    if nuevo == base:
        raise ValueError("El modelo nuevo no puede llamarse igual que la base.")
    guardado = cargar_modelo(base)
    if guardado.get("especialistas"):
        raise ValueError(f"'{base}' ya tiene especialistas: usa como base el modelo sin ellos.")
    ids_val, y_val, p_val = predicciones_val(guardado)
    ids_oof, y_oof, p_oof = oof_modelo(guardado, k)
    p_val_base, p_oof_base = p_val.copy(), p_oof.copy()

    filas, especialistas = [], []
    for genero in [genero_de(g) for g in generos]:
        g = GENEROS.index(genero)
        esp = cargar(genero, semillas, k)
        e_oof, e_val = alinear(esp["oof"], ids_oof, "train"), alinear(esp["val"], ids_val, "val")
        alfa, f1s = elegir_alfa(y_oof[:, g], p_oof[:, g], e_oof, ventana)
        filas.append({
            "genero": config.GENEROS_ES[genero], "alfa": alfa,
            "AP_oof_general": average_precision_score(y_oof[:, g], p_oof[:, g]),
            "AP_oof_especialista": average_precision_score(y_oof[:, g], e_oof),
            "AP_val_general": average_precision_score(y_val[:, g], p_val[:, g]),
            "AP_val_especialista": average_precision_score(y_val[:, g], e_val),
            **{f"F1_oof_alfa_{a:g}": f for a, f in f1s.items()},
        })
        if alfa == 0:
            print(f"{config.GENEROS_ES[genero]}: el especialista no ayuda en train fuera de pliegue (alfa 0), no entra.")
            continue
        p_oof = combinado.mezclar(p_oof, g, e_oof, alfa)
        p_val = combinado.mezclar(p_val, g, e_val, alfa)
        especialistas.append({"nombre": f"ESP_{genero}", "genero": genero, "vectores": esp["receta"]["vectores"],
                              "arquitectura": esp["receta"]["cabeza"], "capas": esp["capas"], "alfa": alfa,
                              "semillas": list(semillas)})
    por_especialista = pd.DataFrame(filas).set_index("genero")
    print(f"\nEspecialistas (alfa elegido en train fuera de pliegue):\n"
          f"{por_especialista.to_string(float_format='{:.3f}'.format)}")

    estrategia = [(fuente, ventana)]
    a = estimar(ids_val, y_val, p_val_base, estrategia, y_oof, p_oof_base, repeticiones)
    b = estimar(ids_val, y_val, p_val, estrategia, y_oof, p_oof, repeticiones)
    comparacion = pd.concat([a.rename(index={a.index[0]: base}), b.rename(index={b.index[0]: nuevo})])
    comparacion.index.name = f"modelo (umbrales {fuente}, ventana {ventana})"
    print(f"\nSin trampa (val en mitades por franquicia, {repeticiones} particiones):\n"
          f"{comparacion.to_string(float_format='{:.3f}'.format)}")

    carpeta = rutas.RESULTADOS / nuevo
    carpeta.mkdir(parents=True, exist_ok=True)
    por_especialista.to_csv(carpeta / "especialistas.csv", float_format="%.4f")
    comparacion.to_csv(carpeta / "especialistas_comparacion.csv", float_format="%.4f")

    general = como_combinado(guardado)
    umbrales = umbrales_de(fuente, ventana, y_val, p_val, y_oof, p_oof)
    experimento = {
        "nombre": nuevo, "pareja": "D",
        "descripcion": f"D2: {base} + especialistas ({', '.join(e['genero'] for e in especialistas) or 'ninguno'}).",
        "base": base, "especialistas": {e["genero"]: e["alfa"] for e in especialistas},
        "umbrales": {"fuente": fuente, "ventana": ventana, "pliegues": k},
    }
    modelo = combinado.armar(general["miembros"], umbrales, general["pesos"], general.get("apilamiento"),
                             experimento, commit_actual(), especialistas)
    ruta = combinado.guardar(modelo, rutas.ruta_modelo(nuevo))
    np.savez(rutas.carpeta_predicciones() / f"{nuevo}.npz", ids_val=ids_val, prob_val=p_val.astype(np.float32))
    print(f"Guardado en {ruta}")
    return por_especialista, comparacion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="accion", required=True)
    e = sub.add_parser("entrenar", help="entrena (o reutiliza) los especialistas")
    e.add_argument("--generos", nargs="+", default=GENEROS_DEBILES)
    e.add_argument("--semillas", nargs="+", type=int, default=list(SEMILLAS))
    e.add_argument("--peso-dificil", type=float, default=RECETA["peso_dificil"])
    a = sub.add_parser("armar", help="mezcla los especialistas con un modelo general")
    a.add_argument("base", help="modelo general, o 'auto' para elegir entre --candidatos")
    a.add_argument("nuevo")
    a.add_argument("--candidatos", nargs="*", default=[])
    a.add_argument("--referencia", default=REFERENCIA)
    a.add_argument("--generos", nargs="+", default=GENEROS_DEBILES)
    a.add_argument("--semillas", nargs="+", type=int, default=list(SEMILLAS))
    a.add_argument("--fuente", default="oof+val")
    a.add_argument("--ventana", type=int, default=5)
    c = sub.add_parser("comparar", help="tabla sin trampa entre modelos (mismos umbrales para todos)")
    c.add_argument("modelos", nargs="+")
    c.add_argument("--fuente", default="oof+val")
    c.add_argument("--ventana", type=int, default=5)
    args = parser.parse_args()
    if args.accion == "entrenar":
        print(entrenar(args.generos, args.semillas, {"peso_dificil": args.peso_dificil}).to_string())
    elif args.accion == "armar":
        armar(args.base, args.nuevo, args.generos, args.semillas, args.fuente, args.ventana,
              candidatos=args.candidatos, referencia=args.referencia)
    else:
        from clasificador.umbrales import comparar

        comparar(args.modelos, args.fuente, args.ventana, guardar=True)
