"""Plan después del techo humano: pérdida ASL (1d), predicciones de modelos en la muestra humana
(paso 1) y piloto del OCR (paso 3). Con el dataset falso: sin GPU, sin Drive, sin descargar modelos."""

import io
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from clasificador import RAIZ
from clasificador.perdidas import AsymmetricLoss, construir_perdida


def receta(carpeta, nombre, perdida, entrenamiento=None):
    ruta = carpeta / f"{nombre}.yaml"
    entrenamiento = {"epocas": 25, "paciencia": 5, "criterio": "map_debiles", **(entrenamiento or {})}
    ruta.write_text(
        f"nombre: {nombre}\npareja: D\nvectores: [\"clip_b32__centro\"]\n"
        f"cabeza: {json.dumps({'tipo': 'mlp', 'ocultas': [16], 'dropout': 0.1})}\n"
        f"perdida: {json.dumps(perdida)}\nentrenamiento: {json.dumps(entrenamiento)}\n")
    return ruta


# --------------------------------------------------------------------------- ASL (1d)

def test_asl_sin_parametros_es_la_bce():
    y = np.random.default_rng(0).integers(0, 2, (40, 17))
    z, t = torch.randn(40, 17), torch.tensor(y, dtype=torch.float32)
    asl = construir_perdida({"tipo": "asl", "gamma_pos": 0, "gamma_neg": 0, "clip": 0}, y)
    assert torch.allclose(asl(z, t), torch.nn.functional.binary_cross_entropy_with_logits(z, t), atol=1e-6)


def test_asl_casi_no_empuja_a_un_negativo_que_el_modelo_cree_positivo():
    """La razón de usarla: un negativo con p = 0.999 (probable etiqueta faltante) empuja mucho menos
    que uno con p = 0.9, mientras que en la BCE empuja MÁS (gradiente = p)."""
    asl = AsymmetricLoss(gamma_pos=0, gamma_neg=4, clip=0.05)

    def gradiente(perdida, p):
        z = torch.tensor([[float(np.log(p / (1 - p)))]], requires_grad=True)
        perdida(z, torch.zeros(1, 1)).backward()
        return z.grad.item()

    bce = torch.nn.BCEWithLogitsLoss()
    assert gradiente(asl, 0.999) < gradiente(asl, 0.9) / 5
    assert gradiente(bce, 0.999) > gradiente(bce, 0.9)
    assert gradiente(asl, 0.04) == 0.0   # por debajo del clip no cuesta nada


def test_asl_acepta_objetivos_suaves_y_pos_weight():
    y = np.random.default_rng(1).integers(0, 2, (30, 17))
    asl = construir_perdida({"tipo": "asl", "pos_weight": True}, y)
    assert asl.pos_weight is not None
    valor = asl(torch.randn(30, 17), torch.full((30, 17), 0.3))
    assert torch.isfinite(valor) and valor > 0


@pytest.mark.parametrize("config", [{"tipo": "asl", "clip": 1.0}, {"tipo": "asl", "gamma_neg": -1},
                                    {"tipo": "asl", "pos_weight": "si"}, {"tipo": "asl", "gamma": 2}])
def test_asl_rechaza_configuraciones_invalidas(config):
    with pytest.raises(ValueError):
        construir_perdida(config, np.ones((5, 17)))


def test_asl_entrena_y_evalua(entorno):
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.evaluar import evaluar

    guardado = torch.load(entrenar(cargar_experimento(receta(entorno, "e_asl", {"tipo": "asl"}))), weights_only=False)
    assert guardado["experimento"]["perdida"]["tipo"] == "asl"
    resultado = evaluar("e_asl", "val")
    assert resultado["F1_macro"] > resultado["trivial"]["F1_macro"]


def test_recetas_d6_son_la_de_v040_con_otra_perdida():
    from clasificador.entrenar import cargar_experimento

    v040 = cargar_experimento(RAIZ / "experimentos" / "D3_l14_mapdeb.yaml")
    for nombre in ("D6_asl", "D6_asl_s1", "D6_asl_s2", "D6_aslc10", "D6_aslc10_s1", "D6_aslc10_s2"):
        e = cargar_experimento(RAIZ / "experimentos" / f"{nombre}.yaml")
        assert e["perdida"]["tipo"] == "asl"
        assert e["cabeza"] == v040["cabeza"] and e["vectores"] == v040["vectores"]
        assert {k: v for k, v in e["entrenamiento"].items() if k != "semilla"} == \
            {k: v for k, v in v040["entrenamiento"].items() if k != "semilla"}


# --------------------------------------------------------------------------- paso 1: modelos en la muestra humana

def clave_falsa(entorno, n=40):
    meta = pd.read_parquet(entorno / "datos" / "metadata.parquet")
    test = meta[meta["split"] == "test"].head(n)
    clave = pd.DataFrame({"codigo": [f"C{i:04d}" for i in range(1, len(test) + 1)], "id": test["id"].values,
                          "title": "x", "split": "test", "generos": ["|".join(g) for g in test["generos"]]})
    ruta = entorno / "clave.csv"
    clave.to_csv(ruta, index=False)
    return clave, ruta


def test_predicciones_modelo_en_la_muestra(entorno):
    from clasificador.entrenar import cargar_experimento, entrenar
    from clasificador.datos import GENEROS

    entrenar(cargar_experimento(receta(entorno, "e_modelo", {"tipo": "focal", "gamma": 2, "pos_weight": False})))
    clave, ruta_clave = clave_falsa(entorno)
    r = subprocess.run([sys.executable, str(RAIZ / "herramientas/techo_humano/predicciones_modelo.py"),
                        "--clave", str(ruta_clave), "e_modelo", "--salida", str(entorno / "modelos")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    tabla = pd.read_csv(entorno / "modelos" / "modelo_e_modelo.csv")
    assert list(tabla["codigo"]) == list(clave["codigo"])
    assert set(GENEROS) <= set(tabla.columns) and all(f"p_{g}" in tabla for g in GENEROS)
    assert tabla[GENEROS].isin([0, 1]).all().all() and (tabla[GENEROS].sum(axis=1) >= 1).all()


def respuestas_falsas(entorno, clave, nombre, ruido, rng, n=None):
    from clasificador.datos import GENEROS

    clave = clave.head(n) if n else clave
    verdad = np.array([[int(g in s.split("|")) for g in GENEROS] for s in clave["generos"]])
    marcas = np.where(rng.random(verdad.shape) < ruido, 1 - verdad, verdad)
    r = pd.DataFrame(marcas, columns=GENEROS)
    r.insert(0, "anotador", nombre)
    r.insert(0, "codigo", clave["codigo"].values)
    r["reconozco"], r["segundos"], r["fecha"] = 0, 5.0, "2026-11-30"
    ruta = entorno / f"respuestas_{nombre}.csv"
    r.to_csv(ruta, index=False)
    return ruta


def test_evaluar_humanos_con_mayoria_varios_modelos_y_por_acuerdo(entorno):
    from clasificador.datos import GENEROS

    clave, ruta_clave = clave_falsa(entorno)
    rng = np.random.default_rng(3)
    rutas_resp = [respuestas_falsas(entorno, clave, n, 0.1, rng) for n in ("Ana", "Luis", "Eva")]
    rutas_resp.append(respuestas_falsas(entorno, clave, "Parcial", 0.1, rng, n=5))   # se deja fuera
    vieja = pd.DataFrame({"codigo": clave["codigo"].head(4), "anotador": "Viejo", "Misterio": 0, "Crimen": 1,
                          "Fantasia": 0, "Historia": 0, "ninguno": 0, "reconozco": 0})
    vieja.to_csv(entorno / "respuestas_Viejo.csv", index=False)   # formato viejo (solo débiles) y a medias
    rutas_resp.append(entorno / "respuestas_Viejo.csv")
    modelos = entorno / "modelos"
    modelos.mkdir()
    for nombre in ("m1", "m2"):
        m = pd.DataFrame(rng.integers(0, 2, (len(clave), len(GENEROS))), columns=GENEROS)
        m.insert(0, "codigo", clave["codigo"].values)
        m.to_csv(modelos / f"modelo_{nombre}.csv", index=False)
    salida = entorno / "res"
    r = subprocess.run([sys.executable, str(RAIZ / "herramientas/techo_humano/evaluar_humanos.py"),
                        "--clave", str(ruta_clave), *map(str, rutas_resp), "--bootstrap", "50",
                        "--predicciones", str(modelos / "modelo_m1.csv"), str(modelos / "modelo_m2.csv"),
                        "--salida", str(salida)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "Se deja fuera" in r.stdout
    resumen = pd.read_csv(salida / "resumen.csv", index_col=0)
    assert {"Ana", "Luis", "Eva", "consenso", "mayoria", "m1", "m2"} <= set(resumen.index)
    assert "Parcial" not in resumen.index and "Viejo" not in resumen.index
    acuerdo = pd.read_csv(salida / "por_acuerdo.csv")
    assert {"m1", "m2", "consenso", "mayoria"} <= set(acuerdo.columns)
    assert set(acuerdo["humanos_que_lo_marcan"]) <= {0, 1, 2, 3}
    # la mayoría marca exactamente donde 2 o 3 humanos marcaron
    assert (acuerdo.loc[acuerdo["humanos_que_lo_marcan"] >= 2, "mayoria"] == 1).all()
    assert (acuerdo.loc[acuerdo["humanos_que_lo_marcan"] <= 1, "mayoria"] == 0).all()


# --------------------------------------------------------------------------- paso 3: piloto del OCR

def test_texto_extra_quita_el_titulo_y_acentos():
    from clasificador.ocr_piloto import texto_extra

    assert texto_extra("The Dark Knight", "THE DARK KNIGHT  Why so serious? July 18") == ["why", "serious", "july"]
    assert texto_extra("Amélie", "AMELIE de Jean-Pierre Jeunet") == ["jean", "pierre", "jeunet"]
    assert texto_extra("Up", "") == []


def test_muestra_del_piloto_no_toca_test_y_es_fija(entorno):
    from clasificador.ocr_piloto import elegir
    from clasificador.datos import GENEROS_DEBILES

    meta = pd.read_parquet(entorno / "datos" / "metadata.parquet")
    a, b = elegir(meta, 200, semilla=7), elegir(meta, 200, semilla=7)
    assert list(a["id"]) == list(b["id"]) and len(a) == 200
    assert set(a["split"]) <= {"train", "val"}
    con_debil = a["generos"].apply(lambda g: any(d in list(g) for d in GENEROS_DEBILES))
    assert con_debil.sum() >= 100
    meta_real = meta.copy()
    meta_real['generos'] = [['Mystery'] if i % 2 else ['Comedy'] for i in range(len(meta))]
    c = elegir(meta_real, 100, semilla=7)
    assert c['generos'].apply(lambda g: 'Mystery' in list(g)).sum() == 50


class LectorFalso:
    """Imita EasyOCR: 'lee' el color medio del cartel como una palabra."""
    def __init__(self):
        self.llamadas = 0

    def readtext(self, imagen, detail=0):
        self.llamadas += 1
        return [f"tono{int(imagen.mean())}", "estreno", "pronto"] if imagen.mean() > 100 else []


def carteles_falsos(entorno):
    """Un archivo del dataset con carteles (JPEG chiquitos) para todas las películas."""
    from PIL import Image

    meta = pd.read_parquet(entorno / "datos" / "metadata.parquet")
    imagenes = []
    for i in meta["id"]:
        buf = io.BytesIO()
        Image.new("RGB", (8, 12), color=(int(i) * 37 % 256,) * 3).save(buf, format="JPEG")
        imagenes.append(buf.getvalue())
    pd.DataFrame({"id": meta["id"], "imagen": imagenes}).to_parquet(entorno / "datos" / "base-0000.parquet")


def test_leer_continua_donde_se_quedo(entorno):
    from clasificador.ocr_piloto import leer

    carteles_falsos(entorno)
    lector = LectorFalso()
    primeros = leer(list(range(1, 31)), lector=lector, lote=8)
    assert len(primeros) == 30 and lector.llamadas == 30
    todos = leer(list(range(1, 51)), lector=lector, lote=8)
    assert len(todos) == 50 and lector.llamadas == 50   # los 30 de antes no se releen


def test_piloto_completo_con_lector_y_texto_falsos(entorno, monkeypatch):
    from clasificador import ocr_piloto

    carteles_falsos(entorno)
    meta = pd.read_parquet(entorno / "datos" / "metadata.parquet")
    meta["title"] = "Una pelicula"
    meta.to_parquet(entorno / "datos" / "metadata.parquet")
    x = np.load(entorno / "datos" / "embeddings_clip_b32.npz")
    np.savez(entorno / "salidas" / "vectores" / "clip_l14__centro.npz", ids=x["ids"], vectores=x["vectores"])

    def codificar(textos):
        rng = np.random.default_rng(len(textos))
        return rng.normal(size=(len(textos), 8)).astype(np.float32)

    decision = ocr_piloto.correr(300, lector=LectorFalso(), codificar=codificar)
    assert set(decision) >= {"correr_2b", "con_texto_extra", "delta_ap_debiles", "razones"}
    from clasificador import rutas
    assert (rutas.RESULTADOS / "ocr_piloto" / "veredicto.json").exists()
    senal = pd.read_csv(rutas.RESULTADOS / "ocr_piloto" / "senal.csv")
    assert {"AP_imagen", "AP_imagen_texto", "delta"} <= set(senal.columns)
