"""Funciones de pérdida (Pareja B).

    {"tipo": "bce"}                            BCE con pos_weight = negativos/positivos por género (la base)
    {"tipo": "focal", "gamma": 2}              Focal Loss (idea 4)
    {"tipo": "focal", "gamma": 2, "pos_weight": false}   Focal Loss sin el peso de positivos
    {"tipo": "destilacion", "maestro": "D4_maestro", "peso": 0.5,
     "base": {"tipo": "focal", "gamma": 2, "pos_weight": false}}    destilación (idea D4)
    {"tipo": "asl", "gamma_pos": 0, "gamma_neg": 4, "clip": 0.05}   asimétrica (idea 1d, plan pesimista)

Asimétrica (ASL, Ridnik et al., 2021), para etiquetas FALTANTES. La auditoría 0c mostró que en train
hay positivos sin etiqueta (*1917* sin History, *Detective Conan* sin Mystery): con BCE o focal el
modelo aprende a decir «no» justo en los casos más claros. Con p = sigmoide(logit):

    p_m = max(p - clip, 0)                       (margen de probabilidad, solo para los negativos)
    ASL = -[ y · (1 - p)^γ+ · log p  +  (1 - y) · p_m^γ- · log(1 - p_m) ]

- `clip` corre la probabilidad de los negativos: un negativo con p ≤ clip ya no cuesta nada (es fácil).
- `gamma_neg` > `gamma_pos` baja más el peso de los negativos fáciles que el de los positivos.
- Un negativo con p muy alta (el modelo "cree" que sí es: posible etiqueta faltante) casi no empuja:
  con clip > 0 el gradiente respecto al logit vuelve a bajar hacia 0 cuando p → 1, en vez de ser
  máximo como en la BCE (gradiente = p). Es la parte que "rechaza" los negativos mal etiquetados
  (ver `tests/test_e_techo_asl.py`).
- Con gamma_pos = gamma_neg = 0 y clip = 0 es exactamente la BCE sin pos_weight.
- `pos_weight` (false por defecto): α por género en los positivos, como en la focal.

Destilación (idea D4): el alumno (solo cartel) aprende de las etiquetas Y de las probabilidades de
un maestro que además leyó la sinopsis (`clasificador/destilacion.py`):

    pérdida = (1 - peso) · base(logits, etiquetas) + peso · base(logits, probabilidades del maestro)

La misma pérdida `base` (BCE o focal) acepta objetivos "suaves" (0.3 en vez de 0/1). Las
probabilidades del maestro viajan pegadas a las etiquetas: el objetivo de cada película tiene
34 columnas (17 etiquetas + 17 probabilidades), las arma `destilacion.objetivos`.

Focal Loss (Lin et al., 2017), por cada par (película, género) con p = sigmoide(logit):

    FL = -[ α · y · (1 - p)^γ · log p  +  (1 - y) · p^γ · log(1 - p) ]

El factor (1 - p)^γ baja el peso de los aciertos fáciles (p = 0.9 → ×0.01 con γ = 2) y deja casi
intacto el de los confusos (p = 0.3 → ×0.49): el entrenamiento se va a donde el modelo duda.
Con γ = 0 es exactamente la BCE de la base.

Decisión sobre el pos_weight (α de la focal):
- Por defecto SE CONSERVA el `pos_weight` de la base como α por género (negativos/positivos).
  Razón: γ solo corrige "qué tan fácil es el ejemplo", no "qué tan raro es el género". Sin α, un
  Western (1 %) sigue teniendo ~99 % de ejemplos negativos fáciles y el modelo se inclina a decir
  «no». Además así la única diferencia contra la base es γ, y la comparación es limpia.
- `pos_weight: false` (α = 1) existe para medir lo contrario: ¿γ solo basta contra el desbalance?
  Ver `experimentos/B4_focal_g2_sinpw.yaml`.
- Efecto a vigilar: la focal con α grande empuja las probabilidades hacia arriba y las comprime.
  No importa para el F1 porque `entrenar` recalibra un umbral por género, pero sí para el mAP
  y para el ensamble (que promedia probabilidades): comparen mAP además de F1.
"""

import numpy as np
import torch
import torch.nn.functional as F

CLAVES = {"bce": {"tipo"}, "focal": {"tipo", "gamma", "pos_weight"},
          "destilacion": {"tipo", "maestro", "peso", "base"},
          "asl": {"tipo", "gamma_pos", "gamma_neg", "clip", "pos_weight"}}
GAMMA_POR_DEFECTO = 2.0


class FocalLoss(torch.nn.Module):
    """Focal Loss binaria multi-etiqueta sobre logits, con promedio sobre todos los pares.

    `pos_weight`: tensor (17,) con α por género para los positivos, o None (α = 1).
    Se calcula con logsigmoid y no con (1 - p).clamp().log(): es estable con logits extremos y su
    gradiente es finito aun con γ < 1 (donde (1 - p)^γ no es derivable en p = 1).
    """

    def __init__(self, gamma: float = GAMMA_POR_DEFECTO, pos_weight: torch.Tensor | None = None):
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma debe ser >= 0, no {gamma}.")
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", pos_weight)  # None es válido: no entra al state_dict

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        log_p = F.logsigmoid(logits)        # log p
        log_no_p = F.logsigmoid(-logits)    # log (1 - p)
        # (1 - p)^γ = exp(γ · log(1 - p)); p^γ = exp(γ · log p)
        positivo = -objetivo * torch.exp(self.gamma * log_no_p) * log_p
        if self.pos_weight is not None:
            positivo = positivo * self.pos_weight
        negativo = -(1 - objetivo) * torch.exp(self.gamma * log_p) * log_no_p
        return (positivo + negativo).mean()

    def extra_repr(self) -> str:
        return f"gamma={self.gamma}, pos_weight={'sí' if self.pos_weight is not None else 'no'}"


class AsymmetricLoss(torch.nn.Module):
    """ASL multi-etiqueta sobre logits (Ridnik et al., 2021), promedio sobre todos los pares.

    `pos_weight`: tensor (17,) con α por género para los positivos, o None (α = 1).
    Acepta objetivos suaves (0.3 en vez de 0/1), como la focal, para servir de base a la destilación.
    log(1 - p_m) se calcula con logsigmoid cuando clip = 0 (estable) y con un piso de 1e-8 cuando clip > 0
    (ahí 1 - p_m ≥ clip, así que nunca llega a 0).
    """

    def __init__(self, gamma_pos: float = 0.0, gamma_neg: float = 4.0, clip: float = 0.05,
                 pos_weight: torch.Tensor | None = None):
        super().__init__()
        if gamma_pos < 0 or gamma_neg < 0:
            raise ValueError("gamma_pos y gamma_neg deben ser >= 0.")
        if not 0 <= clip < 1:
            raise ValueError(f"clip debe estar en [0, 1), no {clip}.")
        self.gamma_pos, self.gamma_neg, self.clip = float(gamma_pos), float(gamma_neg), float(clip)
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        log_p = F.logsigmoid(logits)
        log_no_p = F.logsigmoid(-logits)
        positivo = -objetivo * torch.exp(self.gamma_pos * log_no_p) * log_p
        if self.pos_weight is not None:
            positivo = positivo * self.pos_weight
        if self.clip > 0:
            p_m = (torch.sigmoid(logits) - self.clip).clamp(min=0)
            log_no_pm = torch.log((1 - p_m).clamp(min=1e-8))
            peso_neg = p_m.pow(self.gamma_neg) if self.gamma_neg > 0 else torch.ones_like(p_m)
        else:
            log_no_pm = log_no_p
            peso_neg = torch.exp(self.gamma_neg * log_p)
        negativo = -(1 - objetivo) * peso_neg * log_no_pm
        return (positivo + negativo).mean()

    def extra_repr(self) -> str:
        return (f"gamma_pos={self.gamma_pos}, gamma_neg={self.gamma_neg}, clip={self.clip}, "
                f"pos_weight={'sí' if self.pos_weight is not None else 'no'}")


class Destilacion(torch.nn.Module):
    """(1 - peso) · base(logits, etiquetas) + peso · base(logits, probabilidades del maestro).
    `objetivo` trae 2 × 17 columnas: primero las etiquetas, luego las del maestro."""

    def __init__(self, base: torch.nn.Module, peso: float):
        super().__init__()
        self.base, self.peso = base, float(peso)

    def forward(self, logits: torch.Tensor, objetivo: torch.Tensor) -> torch.Tensor:
        n = logits.shape[1]
        if objetivo.shape[1] != 2 * n:
            raise ValueError("La destilación necesita etiquetas + probabilidades del maestro "
                             "(usa destilacion.objetivos; ¿falta el maestro en el .yaml?).")
        return ((1 - self.peso) * self.base(logits, objetivo[:, :n])
                + self.peso * self.base(logits, objetivo[:, n:]))

    def extra_repr(self) -> str:
        return f"peso={self.peso}"


def construir_perdida(config: dict | None, y_train: np.ndarray) -> torch.nn.Module:
    config = config or {"tipo": "bce"}
    tipo = config["tipo"]
    if tipo not in CLAVES:
        raise ValueError(f"Pérdida desconocida: {tipo}")
    sobran = set(config) - CLAVES[tipo]
    if sobran:
        raise ValueError(f"Claves que la pérdida '{tipo}' no conoce: {sorted(sobran)}")

    if tipo == "destilacion":
        peso = config.get("peso", 0.5)
        if isinstance(peso, bool) or not isinstance(peso, (int, float)) or not 0 <= peso <= 1:
            raise ValueError(f"peso de la destilación debe estar en [0, 1], no {peso!r}.")
        if not config.get("maestro"):
            raise ValueError("La destilación necesita 'maestro': el experimento que leyó la sinopsis.")
        base = config.get("base") or {"tipo": "bce"}
        if base.get("tipo") == "destilacion":
            raise ValueError("La base de la destilación no puede ser otra destilación.")
        return Destilacion(construir_perdida(base, y_train), peso)

    positivos = y_train.sum(axis=0)
    # Sin este peso el modelo aprende a decir "no" a Western siempre y acierta el 99 %.
    pos_weight = torch.tensor((len(y_train) - positivos) / np.maximum(positivos, 1), dtype=torch.float32)
    if tipo == "bce":
        return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    if tipo == "asl":
        valores = {}
        for clave, defecto in (("gamma_pos", 0.0), ("gamma_neg", 4.0), ("clip", 0.05)):
            v = config.get(clave, defecto)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
                raise ValueError(f"{clave} de la ASL debe ser un número >= 0, no {v!r}.")
            valores[clave] = float(v)
        if valores["clip"] >= 1:
            raise ValueError(f"clip de la ASL debe ser menor que 1, no {valores['clip']}.")
        con_peso = config.get("pos_weight", False)
        if not isinstance(con_peso, bool):
            raise ValueError(f"pos_weight de la ASL debe ser true o false, no {con_peso!r}.")
        return AsymmetricLoss(**valores, pos_weight=pos_weight if con_peso else None)

    gamma = config.get("gamma", GAMMA_POR_DEFECTO)
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)) or gamma < 0:
        raise ValueError(f"gamma debe ser un número >= 0, no {gamma!r}.")
    con_peso = config.get("pos_weight", True)
    if not isinstance(con_peso, bool):
        raise ValueError(f"pos_weight de la focal debe ser true o false, no {con_peso!r}.")
    return FocalLoss(gamma, pos_weight if con_peso else None)
