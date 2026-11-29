"""Umbrales estables (`clasificador/umbrales.py`) con el dataset falso: calibrar, suavizar,
estimar sin hacer trampa y guardar el modelo recalibrado (normal y ensamble de semillas).

No necesita GPU, ni Drive, ni descargar modelos.
"""

import numpy as np
import pytest
import torch

from tests.test_apilamiento import con_colecciones


def test_calibrar_sin_suavizar_es_el_de_siempre():
    from clasificador.datos import calibrar_umbrales
    from clasificador.umbrales import calibrar

    rng = np.random.default_rng(0)
    p = rng.random((400, 17))
    y = (rng.random((400, 17)) < p).astype(int)
    assert np.allclose(calibrar(y, p, ventana=1), calibrar_umbrales(y, p))


def test_suavizar_ignora_un_pico_angosto():
    from clasificador.umbrales import CANDIDATOS, suavizar

    curva = np.full(len(CANDIDATOS), 0.40)
    curva[10] = 0.60                                   # pico de un solo umbral (ruido)
    curva[50:60] = 0.55                                # meseta ancha
    assert int(np.argmax(curva)) == 10
    assert 50 <= int(np.argmax(suavizar(curva, 5))) < 60
    assert np.array_equal(suavizar(curva, 1), curva)
    with pytest.raises(ValueError):
        suavizar(curva, 4)


def test_estimar_no_mide_con_umbrales_que_vieron_las_peliculas():
    """Con probabilidades al azar, calibrar y medir en las mismas películas da un F1 inflado;
    `estimar` no: queda cerca del F1 de no saber nada."""
    from clasificador.umbrales import calibrar, estimar
    from clasificador.datos import aplicar_umbrales
    from sklearn.metrics import f1_score
    import pandas as pd
    from unittest import mock

    rng = np.random.default_rng(0)
    n = 300
    y = (rng.random((n, 17)) < 0.08).astype(int)
    p = rng.random((n, 17))                            # no sabe nada
    trampa = f1_score(y, aplicar_umbrales(p, calibrar(y, p)), average="macro", zero_division=0)
    ids = np.arange(n)
    with mock.patch("clasificador.umbrales.mitades_val", lambda ids, semilla: (np.random.default_rng(semilla).random(len(ids)) < 0.5).astype(int)):
        tabla = estimar(ids, y, p, [("val", 1)], repeticiones=5)
    assert isinstance(tabla, pd.DataFrame)
    assert tabla.loc["val, ventana 1", "F1 macro"] < trampa


def test_recalibrar_modelo_y_ensamble_de_semillas(entorno, escribir_experimento):
    from clasificador import rutas
    from clasificador.apilamiento import apilar
    from clasificador.ensamble import ensamblar
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.evaluar import evaluar
    from clasificador.umbrales import ESTRATEGIAS, recalibrar

    con_colecciones(entorno)
    for nombre in ("m_s0", "m_s1"):
        ruta = escribir_experimento(entorno, nombre, {"tipo": "lineal"})
        texto = ruta.read_text().replace("{epocas: 30, paciencia: 5}",
                                         f"{{epocas: 30, paciencia: 5, semilla: {int(nombre[-1]) + 1}}}")
        ruta.write_text(texto)
        entrenar(cargar_experimento(ruta))

    # ensamble de semillas = ensamble.py de siempre
    ensamblar("m_semillas", ["m_s0", "m_s1"])

    # solo comparar: no guarda modelo, sí la tabla
    tabla, ruta = recalibrar("m_semillas", k=3, repeticiones=2)
    assert ruta is None and len(tabla) == len(ESTRATEGIAS)
    assert (rutas.RESULTADOS / "m_semillas" / "umbrales_estrategias.csv").exists()
    cache = rutas.carpeta_predicciones() / "m_s0__oof3.npz"
    assert cache.exists()
    antes = cache.stat().st_mtime_ns

    # guardar: reutiliza la caché, mismas probabilidades, otros umbrales
    tabla, ruta = recalibrar("m_semillas", "m_semillas_u", fuente="oof+val", ventana=5, k=3, repeticiones=2)
    assert cache.stat().st_mtime_ns == antes
    original = torch.load(rutas.ruta_modelo("m_semillas"), weights_only=False)
    nuevo = torch.load(ruta, weights_only=False)
    assert nuevo["tipo"] == "combinado" and nuevo["pesos"] == original["pesos"]
    assert nuevo["experimento"]["recalibrado_de"] == "m_semillas"
    assert len(nuevo["umbrales"]) == 17
    resultado = evaluar("m_semillas_u", "val")
    assert resultado["F1_macro"] > resultado["trivial"]["F1_macro"]

    # un experimento normal también
    _, ruta = recalibrar("m_s0", "m_s0_u", fuente="oof", ventana=1, k=3, repeticiones=1)
    assert "capa" in torch.load(ruta, weights_only=False)
    evaluar("m_s0_u", "val")

    with pytest.raises(ValueError):
        recalibrar("m_s0", "m_s0")                                       # no pisar el original
    apilar("m_apilado", ["m_s0"], k=3)
    with pytest.raises(ValueError):
        recalibrar("m_apilado", "m_apilado_u")                           # con etapa 2 no
