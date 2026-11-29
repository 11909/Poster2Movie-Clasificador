"""Idea D2: especialistas con negativos difíciles, con el dataset falso.

Entrenar (con caché), armar sobre un modelo general (y con `auto`), evaluar y predictor dan lo
mismo, umbrales sabe recalibrar un modelo con especialistas, y los .pt de antes no cambian.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from clasificador import combinado, predictor, rutas
from clasificador.datos import GENEROS

RAPIDA = {"vectores": ["clip_b32__centro"], "cabeza": {"tipo": "mlp", "ocultas": [16], "dropout": 0.1},
          "epocas": 15, "paciencia": 4}


def con_colecciones(entorno):
    """Columna `coleccion` en la metadata falsa (copia de test_apilamiento.py: importar otro archivo
    de pruebas falla en Colab, donde `tests` puede ser otro paquete)."""
    ruta = entorno / "datos" / "metadata.parquet"
    meta = pd.read_parquet(ruta)
    rng = np.random.default_rng(1)
    meta["coleccion"] = [str(100 + i % 40) if rng.random() < 0.4 else "" for i in range(len(meta))]
    meta.to_parquet(ruta)
    return meta


class CodificadorFalso:
    """En vez de imágenes recibe ids de película y regresa sus vectores del .npz."""

    def __init__(self, nombre):
        from clasificador.datos import cargar_vectores

        ids, x = cargar_vectores(nombre)
        self.fila = {int(i): n for n, i in enumerate(ids)}
        self.x, self.dim = x, x.shape[1]

    def codificar(self, ids):
        return self.x[[self.fila[i] for i in ids]]


@pytest.fixture
def generales(entorno, escribir_experimento, monkeypatch):
    """Dos modelos generales (semillas) y su ensamble; especialistas de 2 géneros, 2 semillas."""
    from clasificador.ensamble import ensamblar
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.especialistas import entrenar as entrenar_esp

    con_colecciones(entorno)
    monkeypatch.setattr(predictor, "crear_codificador", CodificadorFalso)
    for nombre, semilla in (("g_s1", 1), ("g_s2", 2)):
        ruta = escribir_experimento(entorno, nombre, {"tipo": "mlp", "ocultas": [16]})
        ruta.write_text(ruta.read_text().replace("{epocas: 30, paciencia: 5}",
                                                 f"{{epocas: 30, paciencia: 5, semilla: {semilla}}}"))
        entrenar(cargar_experimento(ruta))
    ensamblar("g_semillas", ["g_s1", "g_s2"])
    tabla = entrenar_esp(["Misterio", "Crime"], [42, 1], RAPIDA, k=3)
    return tabla


def test_pesos_de_negativos_dificiles():
    from clasificador.especialistas import pesos_muestra

    y = np.zeros((4, 17), dtype=int)
    y[0, GENEROS.index("Mystery")] = 1                     # positivo
    y[1, GENEROS.index("Thriller")] = 1                    # negativo difícil
    y[2, GENEROS.index("Comedy")] = 1                      # negativo fácil
    y[3, [GENEROS.index("Mystery"), GENEROS.index("Thriller")]] = 1   # positivo (aunque sea thriller)
    assert pesos_muestra(y, GENEROS.index("Mystery"), 3.0, "Mystery").tolist() == [1, 3, 1, 1]


def test_entrenar_usa_cache(generales):
    from clasificador.especialistas import entrenar as entrenar_esp, rutas_especialista

    assert len(generales) == 4 and set(generales["genero"]) == {"Mystery", "Crime"}
    ruta = rutas_especialista("Mystery", 42, 3)["modelo"]
    antes = ruta.stat().st_mtime_ns
    entrenar_esp(["Mystery"], [42], RAPIDA, k=3)
    assert ruta.stat().st_mtime_ns == antes                # misma receta: no reentrena
    entrenar_esp(["Mystery"], [42], {**RAPIDA, "peso_dificil": 5.0}, k=3)
    assert ruta.stat().st_mtime_ns != antes                # otra receta: reentrena


def test_armar_evaluar_y_predictor(generales):
    from clasificador.datos import cargar_split_por_archivo
    from clasificador.especialistas import armar
    from clasificador.evaluar import evaluar, probabilidades_split
    from clasificador.umbrales import recalibrar

    por_esp, comparacion = armar("g_semillas", "g_esp", ["Mystery", "Crime"], [42, 1], k=3, repeticiones=2)
    assert list(comparacion.index) == ["g_semillas", "g_esp"]
    assert set(por_esp.index) == {"Misterio", "Crimen"}
    assert (rutas.RESULTADOS / "g_esp" / "especialistas.csv").exists()

    guardado = torch.load(rutas.ruta_modelo("g_esp"), weights_only=False)
    base = torch.load(rutas.ruta_modelo("g_semillas"), weights_only=False)
    assert guardado["pesos"] == base["pesos"]
    for e in guardado["especialistas"]:
        assert 0 < e["alfa"] <= 1 and len(e["capas"]) == 2

    # evaluar (vectores) y predictor (carteles) combinan igual
    prob_eval, _ = probabilidades_split(guardado, "val")
    _, _, ids = cargar_split_por_archivo("val", guardado["vectores"])
    assert np.allclose(prob_eval, predictor.Clasificador(rutas.ruta_modelo("g_esp")).probabilidades(ids), atol=1e-6)
    resultado = evaluar("g_esp", "val")
    assert resultado["F1_macro"] > resultado["trivial"]["F1_macro"]

    # sin pasar los especialistas, error claro (no se ignoran en silencio)
    dims = {v: 32 for v in guardado["vectores"]}
    with pytest.raises(ValueError, match="especialistas"):
        combinado.probabilidades(guardado, combinado.cargar_cabezas(guardado, dims), None,
                                 {"clip_b32__centro": np.zeros((2, 32), np.float32)})

    # umbrales entiende un modelo con especialistas (sus fuera de pliegue están en caché)
    _, ruta = recalibrar("g_esp", "g_esp_u", fuente="oof", ventana=1, k=3, repeticiones=1)
    assert torch.load(ruta, weights_only=False)["especialistas"]

    with pytest.raises(ValueError):
        armar("g_esp", "g_esp2", ["Mystery"], [42, 1], k=3)          # base que ya tiene especialistas
    with pytest.raises(FileNotFoundError):
        armar("g_semillas", "g_x", ["History"], [42], k=3)          # especialista sin entrenar


def test_armar_auto_elige_entre_candidatos(generales):
    from clasificador.especialistas import armar
    from clasificador.umbrales import comparar

    _, comparacion = armar("auto", "g_auto", ["Mystery"], [42, 1], k=3, repeticiones=2,
                           candidatos=["g_s1", "g_s2", "no_existe"], referencia="g_semillas")
    elegido = comparacion.index[0]
    assert elegido in {"g_semillas", "g_s1", "g_s2"}
    tabla = comparar(["g_semillas", "g_s1", "no_existe"], k=3, repeticiones=2)
    assert list(tabla.index) == ["g_semillas", "g_s1"]


def test_pt_sin_especialistas_no_cambia(generales):
    """La clave nueva no cambia nada en los combinados de antes."""
    guardado = torch.load(rutas.ruta_modelo("g_semillas"), weights_only=False)
    guardado.pop("especialistas", None)                       # como un .pt de antes de D2
    xs = {"clip_b32__centro": np.random.default_rng(0).normal(size=(5, 32)).astype(np.float32)}
    cabezas = combinado.cargar_cabezas(guardado, {"clip_b32__centro": 32})
    a = combinado.probabilidades(guardado, cabezas, None, xs)
    b = combinado.probabilidades(guardado, cabezas, None, xs, especialistas=[])
    assert np.array_equal(a, b)
