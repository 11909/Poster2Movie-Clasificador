"""Idea D4 — Vectores de la sinopsis (texto) para el MAESTRO de la destilación.

    python -m clasificador.sinopsis                       # todas las películas (GPU: minutos; CPU: ~1 h)
    python -m clasificador.sinopsis --muestra 500         # prueba chica

Cada película: "título. tagline. sinopsis" -> un vector de 768 con un modelo de oraciones
(all-mpnet-base-v2: promedio de los vectores de sus palabras, normalizado). Las sinopsis del
dataset están en inglés (TMDB). Sale `vectores/texto_mpnet__sinopsis.npz` (+ `.json`), mismo
formato que el contrato 1, así un experimento los usa igual que los del cartel:

    vectores: [clip_l14__centro, texto_mpnet__sinopsis]   # maestro: cartel + sinopsis

Solo el maestro los usa. La demo no tiene sinopsis: ningún .pt que vaya a un release puede
llevar estos vectores (el predictor no sabe codificar texto y lo dice).

Guarda pedazos en `vectores/partes/texto_mpnet__sinopsis/`: si se corta, continúa.
"""

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import torch

from clasificador import rutas
from p2m import datos

MODELO_HF = "sentence-transformers/all-mpnet-base-v2"
NOMBRE = "texto_mpnet__sinopsis"
DIM = 768
MAX_TOKENS = 384           # el máximo de all-mpnet-base-v2
PEDAZO = 5000              # películas por pedazo guardado
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


def texto(fila) -> str:
    """'Título. Tagline. Sinopsis' (sin partes vacías)."""
    partes = [str(fila.get(c) or "").strip() for c in ("title", "tagline", "overview")]
    return ". ".join(p.rstrip(".") for p in partes if p) + "."


class CodificadorTexto:
    """Modelo de oraciones con transformers: promedio de los vectores de los tokens + norma 1."""

    def __init__(self, modelo_hf: str = MODELO_HF):
        from transformers import AutoModel, AutoTokenizer  # aquí, para que las pruebas no lo necesiten

        self.tokenizador = AutoTokenizer.from_pretrained(modelo_hf)
        self.modelo = AutoModel.from_pretrained(modelo_hf).to(DISPOSITIVO).eval()
        self.dim = self.modelo.config.hidden_size

    @torch.no_grad()
    def codificar(self, textos: list[str]) -> np.ndarray:
        entrada = self.tokenizador(textos, padding=True, truncation=True, max_length=MAX_TOKENS,
                                   return_tensors="pt").to(DISPOSITIVO)
        salida = self.modelo(**entrada).last_hidden_state
        mascara = entrada["attention_mask"].unsqueeze(-1).float()
        promedio = (salida * mascara).sum(1) / mascara.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(promedio, dim=1).cpu().numpy().astype(np.float32)


def calcular(lote: int = 64, muestra: int | None = None, codificador=None) -> None:
    """Vectores de la sinopsis de todas las películas (todos los splits)."""
    meta = datos.metadata()
    if muestra:
        from clasificador.codificadores import muestra_ids

        elegidas = muestra_ids(meta["id"], muestra)
        meta = meta[meta["id"].isin(elegidas)]
    meta = meta.sort_values("id").reset_index(drop=True)
    nombre = NOMBRE + (f"_muestra{muestra}" if muestra else "")
    partes = rutas.carpeta_vectores() / "partes" / nombre
    partes.mkdir(parents=True, exist_ok=True)
    codificador = codificador or CodificadorTexto()

    total = (len(meta) + PEDAZO - 1) // PEDAZO
    for n in range(total):
        salida = partes / f"{n:04d}.npz"
        bloque = meta.iloc[n * PEDAZO:(n + 1) * PEDAZO]
        if salida.exists() and np.array_equal(np.load(salida)["ids"], bloque["id"].to_numpy()):
            continue
        textos = [texto(f) for f in bloque.to_dict("records")]
        vectores = np.concatenate([codificador.codificar(textos[i:i + lote]) for i in range(0, len(textos), lote)])
        np.savez(salida, ids=bloque["id"].to_numpy(dtype=np.int64), vectores=vectores)
        print(f"{n + 1}/{total} pedazos ({len(bloque)} sinopsis)", flush=True)

    guardados = [np.load(partes / f"{n:04d}.npz") for n in range(total)]
    ids = np.concatenate([g["ids"] for g in guardados])
    destino = rutas.carpeta_vectores() / f"{nombre}.npz"
    np.savez(destino, ids=ids, vectores=np.concatenate([g["vectores"] for g in guardados]).astype(np.float32))
    destino.with_suffix(".json").write_text(json.dumps({
        "nombre": nombre, "codificador": "texto_mpnet", "variante": "sinopsis", "modelo_hf": MODELO_HF,
        "dim": int(guardados[0]["vectores"].shape[1]), "peliculas": int(len(ids)), "muestra": muestra,
        "texto": "title. tagline. overview", "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False))
    print(f"Guardados {len(ids)} vectores en {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--muestra", type=int, default=None, help="solo N películas fijas (prueba chica)")
    args = parser.parse_args()
    calcular(args.lote, args.muestra)
