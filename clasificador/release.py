"""Prepara un release: mide en val Y en test, y junta todo en `releases/<tag>/`.

    python -m clasificador.release v0.1.0 base --notas "Base reproducida del repo principal"

Copia a `releases/<tag>/`:
- `<nombre>.pt` (la cabeza: pesa de KB a pocos MB, por eso sí va en git)
- `metricas_val.json`, `metricas_test.json`, `por_genero_val.csv`, `por_genero_test.csv`
- `<nombre>.yaml` (la receta del experimento)
- `LEEME.md`: resumen y comparación contra el release anterior. Es el texto del release en GitHub.

Después: commit en la rama `release-<tag>` y Pull Request; al fusionarlo, `git tag <tag>` en
`main` y `git push origin <tag>`. GitHub Actions crea el release (notebook `C_release`).

Automático (lo usa D2): lee la tabla sin trampa (`umbrales --comparar`) y publica el mejor modelo SOLO si
sube el promedio de los débiles de la referencia sin bajar su F1 macro. Si ninguno cumple, no hace nada.

    python -m clasificador.release v0.4.0 --auto --referencia B_l14_semillas_u
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from clasificador import RAIZ, rutas
from clasificador.datos import GENEROS_DEBILES
from clasificador.evaluar import evaluar
from p2m import config


def release_anterior(tag: str) -> str | None:
    def version(nombre: str) -> tuple[int, ...]:
        return tuple(int(n) for n in nombre.lstrip("v").split("."))

    anteriores = [c.name for c in rutas.RELEASES.glob("v*")
                  if c.is_dir() and re.fullmatch(r"v\d+\.\d+\.\d+", c.name) and version(c.name) < version(tag)]
    return max(anteriores, key=version) if anteriores else None


def preparar(tag: str, nombre: str, notas: str = "") -> None:
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise SystemExit("El tag debe ser vMAYOR.MENOR.PARCHE, por ejemplo v0.2.0.")
    destino = rutas.RELEASES / tag
    if destino.exists():
        raise SystemExit(f"{destino} ya existe: un release no se reescribe, usa otro número.")

    import torch

    guardado = torch.load(rutas.ruta_modelo(nombre), map_location="cpu", weights_only=False)
    texto = [v for v in guardado.get("vectores") or [] if v.startswith("texto_")]
    if texto:
        raise SystemExit(f"'{nombre}' usa vectores de sinopsis ({', '.join(texto)}): es un maestro (idea D4) "
                         "y la demo solo tiene el cartel. Publica el alumno, no el maestro.")

    val = evaluar(nombre, "val")
    test = evaluar(nombre, "test", para_release=True)

    destino.mkdir(parents=True)
    shutil.copy(rutas.ruta_modelo(nombre), destino / f"{nombre}.pt")
    for split in ("val", "test"):
        for archivo in (f"metricas_{split}.json", f"por_genero_{split}.csv"):
            shutil.copy(rutas.RESULTADOS / val["nombre"] / archivo, destino / archivo)
    receta = RAIZ / "experimentos" / f"{nombre}.yaml"
    if receta.exists():
        shutil.copy(receta, destino / receta.name)

    anterior = release_anterior(tag)
    lineas = [f"# {tag} — {nombre}", "", notas or "(sin notas)", "",
              f"Vectores: {', '.join(val['vectores'])} · commit del modelo: {val['commit_modelo']}", "",
              "| Métrica | Validación | Test |", "| --- | --- | --- |"]
    for clave in ("F1_macro", "F1_micro", "mAP", "acierto_exacto"):
        lineas.append(f"| {clave} | {val[clave]:.3f} | {test[clave]:.3f} |")
    for g in GENEROS_DEBILES:
        lineas.append(f"| F1 {config.GENEROS_ES[g]} | {val['F1_debiles'][g]:.3f} | {test['F1_debiles'][g]:.3f} |")

    if anterior:
        previo = pd.read_csv(rutas.RELEASES / anterior / "por_genero_test.csv").set_index("genero")["F1"]
        actual = pd.read_csv(destino / "por_genero_test.csv").set_index("genero")
        lineas += ["", f"## Contra {anterior} (F1 en test)", "",
                   f"| Género | {anterior} | {tag} | Diferencia |", "| --- | --- | --- | --- |"]
        orden = GENEROS_DEBILES + [g for g in actual.index if g not in GENEROS_DEBILES]
        for g in orden:
            lineas.append(f"| {config.GENEROS_ES[g]} | {previo[g]:.3f} | {actual.loc[g, 'F1']:.3f} | "
                          f"{actual.loc[g, 'F1'] - previo[g]:+.3f} |")
        macro_previo = json.loads((rutas.RELEASES / anterior / "metricas_test.json").read_text())["F1_macro"]
        lineas.append(f"| **F1 macro** | {macro_previo:.3f} | {test['F1_macro']:.3f} | "
                      f"{test['F1_macro'] - macro_previo:+.3f} |")

    (destino / "LEEME.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\nListo: {destino}\nAhora (o con el notebook C_release):\n"
          f"  git checkout -b release-{tag}\n  git add releases/{tag} resultados\n"
          f"  git commit -m \"Release {tag}\"\n  git push origin release-{tag}   # y abrir el Pull Request\n"
          f"Al fusionarlo, en main:\n  git tag {tag} && git push origin {tag}")


def elegir_ganador(tabla: pd.DataFrame, referencia: str) -> str | None:
    """De la tabla sin trampa (`umbrales.comparar`): el modelo con mejor promedio de débiles entre los
    que SUBEN el de `referencia` sin bajar su F1 macro. None si ninguno cumple (o si solo está ella).
    El mismo criterio que `especialistas.elegir_base`, pero exigiendo que los débiles suban."""
    if referencia not in tabla.index:
        raise SystemExit(f"La referencia '{referencia}' no está en la tabla sin trampa: no hay contra qué comparar.")
    ref = tabla.loc[referencia]
    otros = tabla.drop(index=referencia)
    validos = otros[(otros["débiles"] > ref["débiles"] + 1e-9) & (otros["F1 macro"] >= ref["F1 macro"] - 1e-9)]
    return None if validos.empty else str(validos["débiles"].idxmax())


def automatico(tag: str, referencia: str, tabla: str | None = None, notas: str = "") -> str | None:
    """Publica como `tag` el ganador de la tabla sin trampa, si lo hay. Regresa su nombre o None."""
    ruta = rutas.RESULTADOS / "comparacion_sin_trampa.csv" if tabla is None else Path(tabla)
    if not ruta.exists():
        raise SystemExit(f"No encuentro {ruta}: corre antes `python -m clasificador.umbrales --comparar ...`.")
    datos = pd.read_csv(ruta, index_col=0)
    print(f"Tabla sin trampa ({ruta.name}):\n{datos.to_string(float_format='{:.3f}'.format)}\n")

    ganador = elegir_ganador(datos, referencia)
    ref = datos.loc[referencia]
    if ganador is None:
        print(f"Sin release: ningún modelo sube el promedio de los débiles de {referencia} "
              f"({ref['débiles']:.3f}) sin bajar su F1 macro ({ref['F1 macro']:.3f}).")
        return None
    if (rutas.RELEASES / tag).exists():
        raise SystemExit(f"{ganador} cumple, pero releases/{tag} ya existe: un release no se reescribe, usa otro número.")

    g = datos.loc[ganador]
    print(f"Ganador: {ganador} · débiles {ref['débiles']:.3f} -> {g['débiles']:.3f} "
          f"({g['débiles'] - ref['débiles']:+.3f}) · F1 macro {ref['F1 macro']:.3f} -> {g['F1 macro']:.3f} "
          f"({g['F1 macro'] - ref['F1 macro']:+.3f})\n")
    generos = [c for c in datos.columns if c not in ("débiles", "± débiles", "F1 macro")]
    lineas = [
        f"Elegido automáticamente con la tabla sin trampa ({datos.index.name or 'umbrales iguales para todos'}; "
        f"val en mitades por franquicia): es el que más sube el promedio de los débiles sin bajar el F1 macro "
        f"de {referencia}. El F1 de `evaluar` en val de v0.3.0 y anteriores está inflado (umbrales calibrados "
        f"en las mismas películas), por eso la decisión sale de esta tabla y no de la de abajo.",
        "",
        f"| Sin trampa (val) | {referencia} | {ganador} | Diferencia |",
        "| --- | --- | --- | --- |",
    ]
    for c in generos + ["débiles", "F1 macro"]:
        etiqueta = {"débiles": "**Promedio débiles**", "F1 macro": "**F1 macro**"}.get(c, f"F1 {c}")
        lineas.append(f"| {etiqueta} | {ref[c]:.3f} | {g[c]:.3f} | {g[c] - ref[c]:+.3f} |")
    if notas:
        lineas += ["", notas]
    preparar(tag, ganador, "\n".join(lineas))
    return ganador


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", help="vMAYOR.MENOR.PARCHE")
    parser.add_argument("nombre", nargs="?", help="experimento a publicar (su .pt en <P2M_SALIDAS>/modelos/)")
    parser.add_argument("--notas", default="", help="qué cambió y por qué")
    parser.add_argument("--auto", action="store_true",
                        help="elige el modelo de la tabla sin trampa y publica solo si mejora a --referencia")
    parser.add_argument("--referencia", default="B_l14_semillas_u", help="con --auto: el modelo del último release")
    parser.add_argument("--tabla", default=None, help="con --auto: otra tabla (por defecto resultados/comparacion_sin_trampa.csv)")
    args = parser.parse_args()
    if args.auto:
        if args.nombre:
            parser.error("Con --auto el modelo sale de la tabla: no des el nombre.")
        automatico(args.tag, args.referencia, args.tabla, args.notas)
    elif args.nombre:
        preparar(args.tag, args.nombre, args.notas)
    else:
        parser.error("Da el experimento a publicar, o usa --auto.")
