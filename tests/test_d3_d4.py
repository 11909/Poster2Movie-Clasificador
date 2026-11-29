"""Ideas D3 (criterio de paro temprano) y D4 (destilación con la sinopsis) con el dataset falso.

No necesita GPU, ni Drive, ni descargar modelos: el codificador de texto se reemplaza por uno falso.
"""

import json

import numpy as np
import pandas as pd
import pytest
import torch


def con_colecciones(entorno):
    """Columna `coleccion` en la metadata falsa (copia de test_apilamiento.py: importar otro archivo
    de pruebas falla en Colab, donde `tests` puede ser otro paquete)."""
    ruta = entorno / "datos" / "metadata.parquet"
    meta = pd.read_parquet(ruta)
    rng = np.random.default_rng(1)
    meta["coleccion"] = [str(100 + i % 40) if rng.random() < 0.4 else "" for i in range(len(meta))]
    meta.to_parquet(ruta)
    return meta


def receta(carpeta, nombre, vectores=("clip_b32__centro",), perdida=None, entrenamiento=None):
    ruta = carpeta / f"{nombre}.yaml"
    entrenamiento = {"epocas": 25, "paciencia": 5, **(entrenamiento or {})}
    ruta.write_text(
        f"nombre: {nombre}\npareja: D\nvectores: {json.dumps(list(vectores))}\n"
        f"cabeza: {json.dumps({'tipo': 'mlp', 'ocultas': [16], 'dropout': 0.1})}\n"
        f"perdida: {json.dumps(perdida or {'tipo': 'focal', 'gamma': 2, 'pos_weight': False})}\n"
        f"entrenamiento: {json.dumps(entrenamiento)}\n")
    return ruta


# --------------------------------------------------------------------------- D3

def test_criterio_por_defecto_es_el_de_siempre(entorno):
    from clasificador.entrenar import cargar_experimento, entrenar

    a = torch.load(entrenar(cargar_experimento(receta(entorno, "sin_criterio"))), weights_only=False)
    b = torch.load(entrenar(cargar_experimento(receta(entorno, "con_f1", entrenamiento={"criterio": "f1_05"}))),
                   weights_only=False)
    assert all(torch.equal(a["capa"][k], b["capa"][k]) for k in a["capa"])
    assert a["experimento"]["entrenamiento"]["criterio"] == "f1_05"


@pytest.mark.parametrize("criterio", ["map", "map_debiles"])
def test_criterios_nuevos_entrenan(entorno, criterio):
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.evaluar import evaluar

    nombre = f"d3_{criterio}"
    guardado = torch.load(entrenar(cargar_experimento(receta(entorno, nombre, entrenamiento={"criterio": criterio}))),
                          weights_only=False)
    assert guardado["experimento"]["entrenamiento"]["criterio"] == criterio
    resultado = evaluar(nombre, "val")
    assert resultado["F1_macro"] > resultado["trivial"]["F1_macro"]


def test_criterio_desconocido_da_error(entorno):
    from clasificador.entrenar import cargar_experimento

    with pytest.raises(ValueError):
        cargar_experimento(receta(entorno, "malo", entrenamiento={"criterio": "f1"}))


def test_umbrales_con_criterio_map(entorno):
    """Las predicciones fuera de pliegue (umbrales, apilamiento) reentrenan con el mismo criterio."""
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.umbrales import recalibrar

    con_colecciones(entorno)
    entrenar(cargar_experimento(receta(entorno, "d3_oof", entrenamiento={"criterio": "map"})))
    _, ruta = recalibrar("d3_oof", "d3_oof_u", k=3, repeticiones=1)
    assert ruta.exists()


# --------------------------------------------------------------------------- D4

class TextoFalso:
    """Reemplaza a all-mpnet-base-v2: un vector que depende del texto (y del género, para que el
    maestro tenga algo extra que aprender)."""
    dim = 8

    def codificar(self, textos):
        return np.array([[(hash((t, i)) % 1000) / 1000 for i in range(self.dim)] for t in textos], dtype=np.float32)


def con_sinopsis(entorno):

    meta = con_colecciones(entorno)
    meta["title"] = [f"Película {i}" for i in meta["id"]]
    meta["tagline"] = ""
    meta["overview"] = [" ".join(g) for g in meta["generos"]]   # la sinopsis "dice" los géneros
    meta.to_parquet(entorno / "datos" / "metadata.parquet")


def test_texto_de_la_sinopsis():
    from clasificador.sinopsis import texto

    assert texto({"title": "Seven", "tagline": "", "overview": "Dos detectives."}) == "Seven. Dos detectives."
    assert texto({"title": "A", "tagline": "B.", "overview": None}) == "A. B."


def test_destilacion_de_punta_a_punta(entorno):
    from clasificador import rutas
    from clasificador.destilacion import objetivos, preparar_maestro, ruta_maestro
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.evaluar import evaluar
    from clasificador.sinopsis import NOMBRE, calcular
    from clasificador.umbrales import recalibrar

    con_sinopsis(entorno)
    calcular(lote=50, codificador=TextoFalso())
    guardado = np.load(rutas.carpeta_vectores() / f"{NOMBRE}.npz")
    assert len(guardado["ids"]) == 600 and guardado["vectores"].shape[1] == 8
    calcular(lote=50, codificador=TextoFalso())                       # continúa: no recalcula nada

    entrenar(cargar_experimento(receta(entorno, "maestro", vectores=["clip_b32__centro", NOMBRE])))
    evaluar("maestro", "val")

    alumno = cargar_experimento(receta(entorno, "alumno", perdida={
        "tipo": "destilacion", "maestro": "maestro", "peso": 0.5,
        "base": {"tipo": "focal", "gamma": 2, "pos_weight": False}}))
    with pytest.raises(FileNotFoundError):                            # falta el maestro fuera de pliegue
        entrenar(alumno)

    resumen = preparar_maestro("maestro", k=3)
    assert 0 < resumen["mAP"] <= 1
    # la destilación busca el archivo de 5 pliegues: el de 3 es solo para la prueba rápida
    ruta_maestro("maestro", 3).rename(ruta_maestro("maestro"))

    ids = np.array([1, 2, 3])
    y = np.zeros((3, 17))
    assert objetivos({"perdida": {"tipo": "focal"}}, ids, y) is y      # sin destilación: igual
    o = objetivos(alumno, ids, y)
    assert o.shape == (3, 34) and (o[:, 17:] > 0).all()

    ruta = entrenar(alumno)
    guardado = torch.load(ruta, weights_only=False)
    assert guardado["vectores"] == ["clip_b32__centro"]               # el alumno solo ve el cartel
    resultado = evaluar("alumno", "val")
    assert resultado["F1_macro"] > resultado["trivial"]["F1_macro"]

    # sus predicciones fuera de pliegue también aprenden del maestro (umbrales / apilamiento)
    _, ruta_u = recalibrar("alumno", "alumno_u", k=3, repeticiones=1)
    assert ruta_u.exists()


def test_el_maestro_no_va_a_la_demo(entorno):
    from clasificador.codificadores import crear_codificador
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.release import preparar
    from clasificador.sinopsis import NOMBRE, calcular

    with pytest.raises(ValueError, match="SINOPSIS"):
        crear_codificador(NOMBRE)
    con_sinopsis(entorno)
    calcular(lote=100, codificador=TextoFalso())
    entrenar(cargar_experimento(receta(entorno, "maestro", vectores=["clip_b32__centro", NOMBRE])))
    with pytest.raises(SystemExit, match="maestro"):
        preparar("v9.0.0", "maestro")


def test_perdida_destilacion():
    from clasificador.perdidas import construir_perdida

    y = np.zeros((4, 17))
    y[:, 0] = 1
    perdida = construir_perdida({"tipo": "destilacion", "maestro": "m", "peso": 0.0,
                                 "base": {"tipo": "bce"}}, y)
    base = construir_perdida({"tipo": "bce"}, y)
    logits = torch.randn(4, 17)
    q = torch.rand(4, 17)
    objetivo = torch.cat([torch.tensor(y, dtype=torch.float32), q], dim=1)
    assert torch.isclose(perdida(logits, objetivo), base(logits, objetivo[:, :17]))
    with pytest.raises(ValueError):
        perdida(logits, objetivo[:, :17])                             # sin las del maestro
    for malo in ({"tipo": "destilacion", "peso": 0.5},                # sin maestro
                 {"tipo": "destilacion", "maestro": "m", "peso": 2},
                 {"tipo": "destilacion", "maestro": "m", "base": {"tipo": "destilacion", "maestro": "m"}}):
        with pytest.raises(ValueError):
            construir_perdida(malo, y)
