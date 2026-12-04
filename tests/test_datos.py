"""El test solo usa películas del dataset base; train y val usan todas."""

import pandas as pd

from clasificador.datos import cargar_split, cargar_split_por_archivo


def marcar_equipo(entorno, split, cuantas):
    """Marca como 'equipo3' las primeras `cuantas` películas de un split. Devuelve sus ids."""
    ruta = entorno / "datos" / "metadata.parquet"
    meta = pd.read_parquet(ruta)
    ids = meta.loc[meta["split"] == split, "id"].iloc[:cuantas].tolist()
    meta.loc[meta["id"].isin(ids), "fuente"] = "equipo3"
    meta.to_parquet(ruta)
    return ids


def test_test_solo_base(entorno):
    _, y_antes, ids_antes = cargar_split("test", "clip_b32__centro")
    fuera = marcar_equipo(entorno, "test", 10)
    x, y, ids = cargar_split("test", "clip_b32__centro")
    assert len(ids) == len(ids_antes) - 10
    assert not set(fuera) & set(ids)
    assert len(x) == len(y) == len(ids)


def test_train_y_val_usan_todas(entorno):
    for split in ("train", "val"):
        _, _, antes = cargar_split(split, "clip_b32__centro")
        marcar_equipo(entorno, split, 10)
        _, _, despues = cargar_split(split, "clip_b32__centro")
        assert despues == antes


def test_varios_archivos_alineados(entorno):
    fuera = marcar_equipo(entorno, "test", 10)
    xs, y, ids = cargar_split_por_archivo("test", ["clip_b32__centro", "otro__centro"])
    assert not set(fuera) & set(ids)
    assert all(len(x) == len(ids) for x in xs.values())


def test_sin_columna_fuente(entorno):
    """Datasets viejos sin `fuente`: el test se queda completo, sin error."""
    ruta = entorno / "datos" / "metadata.parquet"
    pd.read_parquet(ruta).drop(columns="fuente").to_parquet(ruta)
    _, _, ids = cargar_split("test", "clip_b32__centro")
    assert len(ids) == 60  # N // 10