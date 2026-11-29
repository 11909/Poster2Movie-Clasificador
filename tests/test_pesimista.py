"""Pasos rápidos del plan pesimista: intervalos pareados (0a), diagnóstico (0b, 0c) y apilamiento
que no toca val (1c), con el dataset falso. No necesita GPU, ni Drive, ni descargar modelos."""

import numpy as np
import pandas as pd
import pytest
import torch

from tests.test_apilamiento import con_colecciones


def _casos(n=3000, reps=4, semilla=1):
    rng = np.random.default_rng(semilla)
    y = (rng.random((n, 17)) < 0.1).astype(int)

    def con_aciertos(q):  # acierta cada casilla con probabilidad q
        return np.stack([np.where(rng.random((n, 17)) < q, y, 1 - y) for _ in range(reps)]).astype(np.int8)

    grupo = np.array([f"saga{i // 3}" if i % 4 == 0 else f"peli{i}" for i in range(n)])
    return y, grupo, con_aciertos


def test_intervalos_pareados_distinguen_senal_de_ruido():
    from clasificador.umbrales import intervalos_pareados

    y, grupo, con_aciertos = _casos()
    base = con_aciertos(0.90)
    preds = {"base": base, "igual": base.copy(), "mejor": con_aciertos(0.94),
             "azar": np.stack([(np.random.default_rng(100 + r).random(y.shape) < 0.1).astype(np.int8) for r in range(4)])}
    largo = intervalos_pareados(preds, y, grupo, "base", bootstrap=300)
    d = largo[largo["metrica"] == "débiles"].set_index("modelo")
    assert set(largo["metrica"]) == {"Misterio", "Historia", "Fantasía", "Crimen", "débiles", "F1 macro"}
    assert d.loc["igual", "dif_ic95_inf"] == 0 == d.loc["igual", "dif_ic95_sup"]   # pareado: mismo modelo, 0 exacto
    assert d.loc["mejor", "dif_ic95_inf"] > 0 and d.loc["mejor", "p_mejor"] > 0.97
    assert d.loc["azar", "dif_ic95_sup"] < 0
    assert d.loc["base", "ic95_inf"] < d.loc["base", "valor"] < d.loc["base", "ic95_sup"]
    assert np.isnan(d.loc["base", "p_mejor"])


def test_intervalos_coinciden_con_sklearn_y_son_reproducibles():
    from sklearn.metrics import f1_score
    from clasificador.datos import GENEROS, GENEROS_DEBILES
    from clasificador.umbrales import _cuentas, _f1_desde_cuentas, intervalos_pareados

    y, grupo, con_aciertos = _casos(n=800, reps=3)
    p = con_aciertos(0.85)
    f1 = _f1_desde_cuentas(_cuentas(p, y, grupo).sum(axis=1))           # rep × 17
    for r in range(3):
        assert np.allclose(f1[r], f1_score(y, p[r], average=None, zero_division=0))
    a = intervalos_pareados({"m": p}, y, grupo, "m", bootstrap=100, semilla=3)
    b = intervalos_pareados({"m": p}, y, grupo, "m", bootstrap=100, semilla=3)
    pd.testing.assert_frame_equal(a, b)
    debiles = [GENEROS.index(g) for g in GENEROS_DEBILES]
    assert a.set_index("metrica").loc["débiles", "valor"] == pytest.approx(f1[:, debiles].mean())


def test_tabla_confusiones_y_cambios_a_mano():
    from clasificador.datos import GENEROS
    from clasificador.diagnostico import tabla_cambios, tabla_confusiones

    mis, thr, cri, fan = (GENEROS.index(g) for g in ("Mystery", "Thriller", "Crime", "Fantasy"))
    y = np.zeros((6, 17), dtype=int)
    pred = np.zeros((6, 17), dtype=int)
    y[0, mis] = pred[0, mis] = 1                       # acierto
    y[1, thr] = 1; pred[1, mis] = 1                    # FP: en realidad thriller
    y[2, [thr, cri]] = 1; pred[2, mis] = 1             # FP: thriller y crimen
    y[3, mis] = 1; pred[3, thr] = 1                    # FN: predijo thriller
    conf, resumen = tabla_confusiones(y, pred, generos=["Mystery"])
    fp = conf[(conf["tipo"] == "FP")].set_index("otro_genero")
    assert fp.loc["Thriller", "peliculas"] == 2 and fp.loc["Thriller", "porcentaje"] == 1.0
    assert fp.loc["Crimen", "peliculas"] == 1
    assert conf[(conf["tipo"] == "FN")].set_index("otro_genero").loc["Thriller", "peliculas"] == 1
    r = resumen.iloc[0]
    assert (r["aciertos"], r["falsos_positivos"], r["falsos_negativos"]) == (1, 2, 1)
    assert r["precision"] == pytest.approx(1 / 3) and r["recall"] == pytest.approx(1 / 2)

    # cambios en Fantasía: la 4 la pierde el nuevo, la 5 la gana
    y[4, fan] = y[5, fan] = 1
    ref, nuevo = pred.copy(), pred.copy()
    ref[4, fan] = 1
    nuevo[5, fan] = 1
    meta = pd.DataFrame({"id": range(6), "titulo": list("abcdef"), "generos": [""] * 6})
    prob = np.full((6, 17), 0.5)
    detalle, _, cuentas = tabla_cambios(np.arange(6), y, ref, nuevo, prob, prob, "Fantasy", meta)
    assert cuentas == {"perdida": 1, "ganada": 1, "falso_positivo_nuevo": 0, "falso_positivo_quitado": 0}
    assert detalle.set_index("tipo").loc["perdida", "titulo"] == "e"


def test_tabla_auditoria_elige_los_extremos():
    from clasificador.datos import GENEROS
    from clasificador.diagnostico import tabla_auditoria

    mis = GENEROS.index("Mystery")
    y = np.zeros((5, 17), dtype=int)
    y[[3, 4], mis] = 1
    prob = np.zeros((5, 17))
    prob[:, mis] = [0.95, 0.10, 0.50, 0.05, 0.90]
    meta = pd.DataFrame({"id": range(5), "titulo": list("abcde"), "generos": [""] * 5})
    t = tabla_auditoria(np.arange(5), y, prob, meta, por_genero=1, generos=["Mystery"]).set_index("tipo")
    assert t.loc["le_falta?", "titulo"] == "a"         # sin etiqueta y 0.95
    assert t.loc["le_sobra?", "titulo"] == "d"         # con etiqueta y 0.05


def test_flujo_completo_pasos_rapidos(entorno, escribir_experimento):
    """Dos semillas → ensamble y recalibrado → tabla con intervalos (0a) → diagnóstico (0b, 0c)
    → apilamiento MLP que no toca val, desde la caché (1c) → tabla `--fuente val` con el apilado."""
    from clasificador import rutas
    from clasificador.apilamiento import apilar
    from clasificador.diagnostico import auditoria, cambios, confusiones
    from clasificador.ensamble import ensamblar
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.release import elegir_ganador
    from clasificador.umbrales import comparar, recalibrar

    con_colecciones(entorno)
    for nombre, semilla in (("m_s0", 1), ("m_s1", 2)):
        ruta = escribir_experimento(entorno, nombre, {"tipo": "lineal"})
        ruta.write_text(ruta.read_text().replace("{epocas: 30, paciencia: 5}",
                                                 f"{{epocas: 30, paciencia: 5, semilla: {semilla}}}"))
        entrenar(cargar_experimento(ruta))
    ensamblar("m_semillas", ["m_s0", "m_s1"])
    recalibrar("m_semillas", "m_semillas_u", k=3, repeticiones=2)

    # 0a: la tabla de siempre no cambia de forma (la lee release --auto) y aparece la de intervalos
    tabla = comparar(["m_s0", "m_semillas_u"], k=3, repeticiones=2, guardar=True, intervalos=True, bootstrap=50)
    leida = pd.read_csv(rutas.RESULTADOS / "comparacion_sin_trampa.csv", index_col=0)
    assert list(leida.columns) == list(tabla.columns) and "débiles" in leida.columns
    elegir_ganador(leida, "m_s0")                                   # sigue funcionando
    largo = pd.read_csv(rutas.RESULTADOS / "comparacion_sin_trampa_intervalos.csv")
    assert set(largo["modelo"]) == {"m_s0", "m_semillas_u"} and (largo["referencia"] == "m_s0").all()
    otra = comparar(["m_s0", "m_semillas_u"], k=3, repeticiones=2)  # sin intervalos, igual que antes
    pd.testing.assert_frame_equal(otra, tabla)

    # 0b y 0c
    assert confusiones("m_semillas_u", k=3).exists()
    assert (rutas.RESULTADOS / "diagnostico" / "m_semillas_u" / "resumen.csv").exists()
    assert cambios("m_s0", "m_semillas_u", "Fantasía", k=3).exists()
    aud = pd.read_csv(auditoria("m_semillas_u", por_genero=3, k=3))
    assert len(aud) == 4 * 2 * 3

    # 1c: desde la caché (no reentrena etapa 1) y deteniéndose con train
    cache = rutas.carpeta_predicciones() / "m_s0__oof3.npz"
    antes = cache.stat().st_mtime_ns
    ruta = apilar("m_apil_mlp", ["m_s0", "m_s1"], k=3,
                  arquitectura={"tipo": "mlp", "ocultas": [8], "activacion": "gelu", "dropout": 0.1},
                  paro="train", cache=True)
    assert cache.stat().st_mtime_ns == antes
    guardado = torch.load(ruta, weights_only=False)
    assert guardado["experimento"]["etapa2"]["paro"] == "train"
    with pytest.raises(ValueError):
        comparar(["m_semillas_u", "m_apil_mlp"], k=3, repeticiones=2)              # oof+val: no puede
    t = comparar(["m_semillas_u", "m_apil_mlp"], fuente="val", repeticiones=2, guardar=True,
                 intervalos=True, bootstrap=30, tabla="comparacion_apilado.csv")
    assert list(t.index) == ["m_semillas_u", "m_apil_mlp"]
    assert (rutas.RESULTADOS / "comparacion_apilado_intervalos.csv").exists()
    with pytest.raises(ValueError):
        apilar("m_x", ["m_s0"], k=3, paro="test")
