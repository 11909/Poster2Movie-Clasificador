"""Codificadores: cartel -> vector (Pareja A). Produce los archivos del contrato 1.

Cada archivo de vectores se llama `<codificador>__<variante>`, por ejemplo
`clip_b32__centro`. La MISMA clase que genera el archivo es la que usa el
predictor, así el entrenamiento y la demo procesan igual el cartel.

Hoy existe:
    clip_b32 + centro      CLIP ViT-B/32, recorte central de 224 px (el de la base)
    clip_b32 + zeroshot    17 similitudes cartel-frases de género (Pareja B, idea 5; clasificador/zeroshot.py)
    clip_l14 + centro      CLIP ViT-L/14, recorte central (768)
    siglip_base + centro   SigLIP Base, recorte central (768)
    variantes              centro, zeroshot, relleno (cartel completo con bordes), 3recortes (concatenado 3x), ocr (EasyOCR -> texto)

Pendiente (Pareja A):
    codificadores opcionales `siglip_so400m`, `dinov2_base` (idea 7a)

Uso:
    python -m clasificador.codificadores clip_b32 --variante centro
    python -m clasificador.codificadores clip_b32 --variante relleno
    python -m clasificador.codificadores clip_b32 --variante 3recortes
    python -m clasificador.codificadores clip_b32 --variante ocr --muestra 2000   # prueba chica

Para agregar algo pendiente: muévanlo de *_PENDIENTES a CODIFICADORES / VARIANTES, implementen
su clase o su recorte, y quiten el `xfail` de su prueba en tests/test_pendientes.py.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import ImageOps

from clasificador import rutas
from p2m import datos

# id corto -> id en Hugging Face
CODIFICADORES = {
    "clip_b32": "openai/clip-vit-base-patch32",
    "clip_l14": "openai/clip-vit-large-patch14",
    "siglip_base": "google/siglip-base-patch16-224",
}
VARIANTES = ["centro", "zeroshot", "relleno", "3recortes", "ocr"]

# Lo que falta, con quién lo hace. Se pueden pedir por nombre: dan un error que dice qué falta.
CODIFICADORES_PENDIENTES = {
    "siglip_so400m": ("google/siglip-so400m-patch14-384", "Pareja A, idea 7a, opcional (1152)"),
    "dinov2_base": ("facebook/dinov2-base", "Pareja A, idea 7a, opcional (768; sin texto)"),
}
VARIANTES_PENDIENTES = {}
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=None)
def cargar_clip(modelo_hf: str):
    """(procesador, modelo) de CLIP, UNA vez por modelo: si varias variantes o varios miembros
    de un ensamble usan el mismo CLIP, comparten la memoria (la demo corre en una T4)."""
    from transformers import CLIPModel, CLIPProcessor  # aquí, para que las pruebas no lo necesiten

    return CLIPProcessor.from_pretrained(modelo_hf), CLIPModel.from_pretrained(modelo_hf).to(DISPOSITIVO).eval()


@lru_cache(maxsize=None)
def cargar_siglip(modelo_hf: str):
    """(procesador, modelo) de SigLIP, UNA vez por modelo (misma idea que cargar_clip)."""
    from transformers import AutoModel, AutoProcessor

    return AutoProcessor.from_pretrained(modelo_hf), AutoModel.from_pretrained(modelo_hf).to(DISPOSITIVO).eval()


@lru_cache(maxsize=None)
def cargar_ocr():
    """Reader de EasyOCR cargado UNA sola vez en memoria."""
    import easyocr

    return easyocr.Reader(["en", "es"], gpu=torch.cuda.is_available())


def pendiente(codificador: str, variante: str = "centro") -> None:
    """Error claro si se pide algo que todavía no existe."""
    if codificador in CODIFICADORES_PENDIENTES:
        raise NotImplementedError(f"Codificador '{codificador}': pendiente de la "
                                  f"{CODIFICADORES_PENDIENTES[codificador][1]}.")
    if variante in VARIANTES_PENDIENTES:
        raise NotImplementedError(f"Variante '{variante}': pendiente de la {VARIANTES_PENDIENTES[variante]}.")
    if codificador not in CODIFICADORES:
        raise ValueError(f"Codificador desconocido: '{codificador}'.")
    if variante not in VARIANTES:
        raise ValueError(f"Variante desconocida: '{variante}'.")


def recortes(imagen, variante: str = "centro") -> list:
    """Las imágenes que ve el codificador para UN cartel, según la variante (idea 1).

    centro      [cartel]: el procesador de CLIP reescala y recorta el cuadrado central
    zeroshot    [cartel]: el mismo recorte que centro; la diferencia está después (17 similitudes)
    relleno     [cartel con bordes hasta ser cuadrado]: CLIP lo ve completo
    3recortes   [arriba, centro, abajo]: tres cuadrados que cubren el cartel
    ocr         [cartel]: lee texto con EasyOCR y lo codifica con CLIP (máx. 77 tokens)

    Se usa IGUAL al calcular los vectores y al predecir (la clase del codificador la llama)."""
    if variante in ("centro", "zeroshot", "ocr"):
        return [imagen]
    if variante == "relleno":
        lado = max(imagen.size)
        return [ImageOps.pad(imagen, (lado, lado), color=(0, 0, 0))]
    if variante == "3recortes":
        w, h = imagen.size
        if h <= w:
            return [imagen, imagen, imagen]
        mitad = (h - w) // 2
        return [
            imagen.crop((0, 0, w, w)),             # arriba (título)
            imagen.crop((0, mitad, w, mitad + w)), # centro (arte principal)
            imagen.crop((0, h - w, w, h)),         # abajo (frase promocional)
        ]
    pendiente("clip_b32", variante)
    raise ValueError(f"Variante sin recortes: '{variante}'.")


def muestra_ids(ids, cuantos: int) -> set[int]:
    """`cuantos` películas fijas (por hash del id): la misma muestra en cada corrida y cuenta."""
    orden = sorted((int(i) for i in ids), key=lambda i: hashlib.md5(str(i).encode()).hexdigest())
    return set(orden[:cuantos])


class Codificador:
    """Interfaz común: todo codificador tiene `nombre`, `modelo_hf`, `dim` y `codificar`."""

    nombre: str
    modelo_hf: str
    dim: int

    def codificar(self, imagenes) -> np.ndarray:
        """Lista de imágenes PIL -> matriz float32 (n, dim)."""
        raise NotImplementedError


class CodificadorCLIP(Codificador):
    """CLIP de OpenAI. Port de `CodificadorCLIP` del repo principal: vectores normalizados.

    - Para `3recortes`, concatena los 3 vectores normalizados [arriba, centro, abajo]
      (dim = projection_dim * 3, p. ej. 1536 en B/32) para conservar la posición espacial.
    - Para `ocr`, lee texto con EasyOCR, lo codifica con `codificar_texto` (77 tokens)
      y devuelve un vector de ceros cuando el cartel no contiene texto legible."""

    def __init__(self, codificador: str = "clip_b32", variante: str = "centro"):
        pendiente(codificador, variante)
        self.variante = variante
        self.nombre = f"{codificador}__{variante}"
        self.modelo_hf = CODIFICADORES[codificador]
        self.procesador, self.modelo = cargar_clip(self.modelo_hf)
        base_dim = self.modelo.config.projection_dim
        self.dim = base_dim * 3 if variante == "3recortes" else base_dim

    @torch.inference_mode()
    def codificar(self, imagenes) -> np.ndarray:
        if self.variante == "ocr":
            lector = cargar_ocr()
            textos = []
            sin_texto = []
            for img in imagenes:
                palabras = lector.readtext(np.array(img), detail=0)
                texto = " ".join(palabras).strip()
                textos.append(texto if texto else "movie poster")
                sin_texto.append(len(texto) == 0)
            vectores = self.codificar_texto(textos)
            for idx, vacio in enumerate(sin_texto):
                if vacio:
                    vectores[idx] = np.zeros(self.dim, dtype=np.float32)
            return vectores

        if self.variante == "centro":
            imgs_a_procesar = imagenes
        else:
            imgs_a_procesar = [r for img in imagenes for r in recortes(img, self.variante)]

        entrada = self.procesador(images=imgs_a_procesar, return_tensors="pt").to(DISPOSITIVO)
        vectores = self.modelo.get_image_features(**entrada)
        if not torch.is_tensor(vectores):  # transformers >= 5 regresa un objeto
            vectores = vectores.pooler_output
        vectores = torch.nn.functional.normalize(vectores, dim=-1).float().cpu().numpy()

        if self.variante == "3recortes":
            vectores = vectores.reshape(len(imagenes), -1)
        return vectores

    @torch.inference_mode()
    def codificar_texto(self, textos: list[str]) -> np.ndarray:
        """Vector CLIP de textos (lee los primeros 77 tokens). Lo usarán OCR y zero-shot."""
        entrada = self.procesador(text=textos, return_tensors="pt", padding=True,
                                  truncation=True, max_length=77).to(DISPOSITIVO)
        vectores = self.modelo.get_text_features(**entrada)
        if not torch.is_tensor(vectores):
            vectores = vectores.pooler_output
        return torch.nn.functional.normalize(vectores, dim=-1).float().cpu().numpy()


class CodificadorSigLIP(Codificador):
    """SigLIP de Google. Sin projection_dim: `dim` sale del tamaño del vector."""

    def __init__(self, codificador: str = "siglip_base", variante: str = "centro"):
        pendiente(codificador, variante)
        self.nombre = f"{codificador}__{variante}"
        self.modelo_hf = CODIFICADORES[codificador]
        self.procesador, self.modelo = cargar_siglip(self.modelo_hf)
        from PIL import Image
        self.dim = self.codificar([Image.new("RGB", (224, 224))]).shape[1]

    @torch.inference_mode()
    def codificar(self, imagenes) -> np.ndarray:
        entrada = self.procesador(images=imagenes, return_tensors="pt").to(DISPOSITIVO)
        vectores = self.modelo.get_image_features(**entrada)
        if not torch.is_tensor(vectores):  # transformers >= 5 regresa un objeto
            vectores = vectores.pooler_output
        return torch.nn.functional.normalize(vectores, dim=-1).float().cpu().numpy()


class CodificadorZeroshot(Codificador):
    """Pistas de texto (idea 5): cartel -> 17 similitudes coseno con frases de cada género.

    Usa el MISMO cálculo que `zeroshot.calcular` (`similitudes` sobre vectores normalizados), así
    el entrenamiento (archivo `__zeroshot`) y el predictor (cartel nuevo) dan lo mismo. Comparte el
    CLIP cargado con `CodificadorCLIP` (`cargar_clip` guarda uno por modelo): no ocupa más memoria.
    Las frases se codifican una sola vez, al crearlo.
    """

    def __init__(self, codificador: str = "clip_b32"):
        from clasificador import zeroshot  # aquí: zeroshot.calcular importa este archivo

        self.base = CodificadorCLIP(codificador, "centro")
        self.nombre = f"{codificador}__zeroshot"
        self.modelo_hf = self.base.modelo_hf
        self.dim = len(zeroshot.FRASES)
        self.frases = zeroshot.codificar_frases(self.base)

    def codificar(self, imagenes) -> np.ndarray:
        from clasificador import zeroshot

        return zeroshot.similitudes(zeroshot.normalizar(self.base.codificar(imagenes)), self.frases)


def crear_codificador(nombre_vectores: str) -> Codificador:
    """`clip_b32__centro` -> el codificador que produce esos vectores."""
    codificador, _, variante = nombre_vectores.partition("__")
    variante = variante or "centro"
    if codificador.startswith("texto_"):
        raise ValueError(f"'{nombre_vectores}' son vectores de la SINOPSIS (maestro de la idea D4): la demo "
                         "solo tiene el cartel. Un modelo para la demo no puede usarlos.")
    pendiente(codificador, variante)
    if codificador.startswith("clip_"):
        if variante == "zeroshot":
            return CodificadorZeroshot(codificador)
        return CodificadorCLIP(codificador, variante)
    if codificador.startswith("siglip_"):
        return CodificadorSigLIP(codificador, variante)
    raise NotImplementedError(f"Codificador '{codificador}': falta registrarlo en crear_codificador.")


def calcular_vectores(codificador: str, variante: str = "centro", lote: int = 64,
                      muestra: int | None = None) -> None:
    """Vectores de todos los carteles del dataset -> `vectores/<codificador>__<variante>.npz` + `.json`.

    Guarda un pedazo por archivo del dataset en `vectores/partes/<nombre>/`: si Colab
    se desconecta, al volver a correrlo continúa donde se quedó.

    `muestra`: solo esas películas (fijas, de todos los splits), para probar una idea cara
    (p. ej. OCR con 2 mil) antes de correrla en todo el dataset. OJO: un experimento con
    estos vectores solo ve esas películas; compárenlo contra la base en las mismas."""
    if variante == "zeroshot":  # no hace falta ver los carteles otra vez: sale de los vectores `centro`
        from clasificador import zeroshot

        return zeroshot.calcular(codificador)
    modelo = crear_codificador(f"{codificador}__{variante}")
    destino = rutas.carpeta_vectores() / f"{modelo.nombre}.npz"
    partes = rutas.carpeta_vectores() / "partes" / (modelo.nombre + (f"_muestra{muestra}" if muestra else ""))
    elegidas = muestra_ids(datos.metadata()["id"], muestra) if muestra else None
    partes.mkdir(parents=True, exist_ok=True)
    archivos = datos.archivos()
    for numero, archivo in enumerate(archivos, start=1):
        salida = partes / f"{archivo.stem}.npz"
        if salida.exists() and salida.stat().st_mtime > archivo.stat().st_mtime:
            continue
        filas = pq.read_table(archivo, columns=["id", "imagen"]).to_pylist()
        if elegidas is not None:
            filas = [f for f in filas if int(f["id"]) in elegidas]
        if not filas:
            np.savez(salida, ids=np.array([], dtype=np.int64), vectores=np.zeros((0, modelo.dim), np.float32))
            continue
        vectores = [modelo.codificar([datos.abrir_cartel(f["imagen"]) for f in filas[i:i + lote]])
                    for i in range(0, len(filas), lote)]
        np.savez(salida, ids=np.array([f["id"] for f in filas]), vectores=np.concatenate(vectores))
        print(f"{numero}/{len(archivos)} archivos ({len(filas)} carteles)", flush=True)

    guardados = [np.load(partes / f"{a.stem}.npz") for a in archivos]
    ids = np.concatenate([g["ids"] for g in guardados])
    np.savez(destino, ids=ids, vectores=np.concatenate([g["vectores"] for g in guardados]).astype(np.float32))
    destino.with_suffix(".json").write_text(json.dumps({
        "nombre": modelo.nombre, "codificador": codificador, "variante": variante,
        "modelo_hf": modelo.modelo_hf, "dim": modelo.dim, "peliculas": int(len(ids)), "muestra": muestra,
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False))
    print(f"Guardados {len(ids)} vectores en {destino}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("codificador", choices=sorted({**CODIFICADORES, **CODIFICADORES_PENDIENTES}))
    parser.add_argument("--variante", default="centro", choices=VARIANTES + list(VARIANTES_PENDIENTES))
    parser.add_argument("--lote", type=int, default=64)
    parser.add_argument("--muestra", type=int, default=None, help="solo N películas fijas (prueba chica)")
    args = parser.parse_args()
    calcular_vectores(args.codificador, args.variante, args.lote, args.muestra)