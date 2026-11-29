"""Release automático (`release.elegir_ganador` y `release.automatico`): publica el mejor modelo de la
tabla sin trampa solo si sube el promedio de los débiles sin bajar el F1 macro de la referencia.

No necesita GPU, ni Drive, ni descargar modelos: `preparar` se sustituye.
"""

import pandas as pd
import pytest

import clasificador  # noqa: F401  (agrega el submódulo al path)
from clasificador import release, rutas

REF = "B_l14_semillas_u"


def tabla(filas: dict) -> pd.DataFrame:
    """{modelo: (débiles, F1 macro)} -> tabla con las columnas de `umbrales.comparar`."""
    t = pd.DataFrame(
        [{"Misterio": d, "Historia": d, "Fantasía": d, "Crimen": d, "débiles": d, "± débiles": 0.01, "F1 macro": m}
         for d, m in filas.values()],
        index=list(filas),
    )
    t.index.name = "modelo (umbrales oof+val, ventana 5)"
    return t


def test_gana_el_que_mas_sube_los_debiles_sin_bajar_el_macro():
    t = tabla({REF: (0.40, 0.60), "A": (0.42, 0.60), "B": (0.45, 0.61), "C": (0.50, 0.59)})
    # C sube más los débiles pero baja el macro: no cuenta
    assert release.elegir_ganador(t, REF) == "B"


def test_sin_ganador_si_nadie_mejora():
    t = tabla({REF: (0.40, 0.60), "A": (0.40, 0.62), "B": (0.39, 0.61), "C": (0.45, 0.599)})
    assert release.elegir_ganador(t, REF) is None
    assert release.elegir_ganador(tabla({REF: (0.40, 0.60)}), REF) is None


def test_macro_igual_si_cuenta():
    t = tabla({REF: (0.40, 0.60), "A": (0.41, 0.60)})
    assert release.elegir_ganador(t, REF) == "A"


def test_sin_referencia_en_la_tabla_se_detiene():
    with pytest.raises(SystemExit):
        release.elegir_ganador(tabla({"A": (0.41, 0.60)}), REF)


@pytest.fixture
def sin_preparar(tmp_path, monkeypatch):
    """`preparar` falso: anota a quién publicaría en vez de medir test."""
    llamadas = []
    monkeypatch.setattr(rutas, "RELEASES", tmp_path / "releases")
    monkeypatch.setattr(release, "preparar", lambda tag, nombre, notas="": llamadas.append((tag, nombre, notas)))
    return llamadas


def test_automatico_publica_al_ganador(tmp_path, sin_preparar):
    ruta = tmp_path / "comparacion_sin_trampa.csv"
    tabla({REF: (0.40, 0.60), "D2_final": (0.44, 0.605)}).to_csv(ruta)
    assert release.automatico("v0.4.0", REF, str(ruta)) == "D2_final"
    [(tag, nombre, notas)] = sin_preparar
    assert (tag, nombre) == ("v0.4.0", "D2_final")
    assert "sin trampa" in notas and "+0.040" in notas


def test_automatico_no_publica_si_nadie_mejora(tmp_path, sin_preparar):
    ruta = tmp_path / "comparacion_sin_trampa.csv"
    tabla({REF: (0.40, 0.60), "D2_final": (0.44, 0.59)}).to_csv(ruta)
    assert release.automatico("v0.4.0", REF, str(ruta)) is None
    assert sin_preparar == []


def test_automatico_no_reescribe_un_release(tmp_path, sin_preparar):
    ruta = tmp_path / "comparacion_sin_trampa.csv"
    tabla({REF: (0.40, 0.60), "D2_final": (0.44, 0.61)}).to_csv(ruta)
    (rutas.RELEASES / "v0.4.0").mkdir(parents=True)
    with pytest.raises(SystemExit):
        release.automatico("v0.4.0", REF, str(ruta))
    assert sin_preparar == []
