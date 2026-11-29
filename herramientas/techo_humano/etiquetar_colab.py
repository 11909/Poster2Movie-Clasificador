"""
Etiquetado a ciegas de carteles DENTRO de un notebook (Colab o Kaggle), con ipywidgets.

Es la misma tarea que `etiquetar.py` (la ventana de escritorio) y escribe el MISMO
`respuestas_<nombre>.csv`, con el mismo orden de carteles por persona: se puede empezar en
uno y terminar en el otro.

Uso, en una celda:
    import etiquetar_colab
    etiquetar_colab.iniciar("/content/paquete", "Ana", "/content/drive/MyDrive/respuestas_techo_humano_v1")
"""

import csv
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

import ipywidgets as w
from IPython.display import display

GENEROS = [("Misterio", "Mystery"), ("Crimen", "Crime"), ("Fantasia", "Fantasy"), ("Historia", "History")]
COLUMNAS = ["codigo", "anotador", *[g for g, _ in GENEROS], "ninguno", "reconozco", "segundos", "fecha"]
ACENTOS = {"Fantasia": "Fantasía"}


def limpiar_nombre(nombre: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", nombre.strip()).strip("_")[:40]


class Etiquetador:
    def __init__(self, paquete, nombre, carpeta_respuestas, al_guardar=None):
        self.paquete = Path(paquete)
        self.nombre = limpiar_nombre(nombre)
        if not self.nombre:
            raise ValueError("Escribe tu nombre en NOMBRE (sin espacios ni acentos).")
        with open(self.paquete / "muestra.csv", newline="", encoding="utf-8") as f:
            self.muestra = list(csv.DictReader(f))
        random.Random(f"orden-{self.nombre.lower()}").shuffle(self.muestra)  # igual que etiquetar.py
        Path(carpeta_respuestas).mkdir(parents=True, exist_ok=True)
        self.ruta = Path(carpeta_respuestas) / f"respuestas_{self.nombre}.csv"
        self.al_guardar = al_guardar  # opcional: se llama con la ruta después de cada guardado (p. ej. subir a Drive)
        self.respuestas = self.cargar()
        self.i = next((k for k, m in enumerate(self.muestra) if m["codigo"] not in self.respuestas),
                      len(self.muestra) - 1)
        self.inicio = time.monotonic()
        self.armar()

    # ---------- archivo ----------
    def cargar(self):
        if not self.ruta.exists():
            return {}
        with open(self.ruta, newline="", encoding="utf-8") as f:
            return {r["codigo"]: r for r in csv.DictReader(f)}

    def guardar(self):
        temporal = self.ruta.with_suffix(".tmp")
        with open(temporal, "w", newline="", encoding="utf-8") as f:
            escritor = csv.DictWriter(f, fieldnames=COLUMNAS)
            escritor.writeheader()
            for m in self.muestra:
                if m["codigo"] in self.respuestas:
                    escritor.writerow(self.respuestas[m["codigo"]])
        os.replace(temporal, self.ruta)
        if self.al_guardar:
            self.al_guardar(self.ruta)

    # ---------- interfaz ----------
    def armar(self):
        estilo = {"description_width": "initial"}
        self.imagen = w.Image(format="jpg", layout=w.Layout(width="360px"))
        self.progreso = w.HTML()
        self.generos = {}
        for k, (es, en) in enumerate(GENEROS, 1):
            b = w.ToggleButton(description=f"{ACENTOS.get(es, es)} ({en})", layout=w.Layout(width="230px"),
                               style=estilo)
            b.observe(self.marco_genero, "value")
            self.generos[es] = b
        self.ninguno = w.ToggleButton(description="Ninguno de los cuatro", layout=w.Layout(width="230px"))
        self.ninguno.observe(self.marco_ninguno, "value")
        self.reconozco = w.Checkbox(description="Reconozco la película", indent=False)
        self.b_ant = w.Button(description="← Anterior", layout=w.Layout(width="112px"))
        self.b_sig = w.Button(description="Siguiente →", button_style="primary", layout=w.Layout(width="112px"))
        self.b_ant.on_click(lambda _: self.anterior())
        self.b_sig.on_click(lambda _: self.siguiente())
        self.aviso = w.HTML()

        panel = w.VBox([
            self.progreso,
            w.HTML("<b>¿Qué géneros tiene esta película?</b>"),
            *self.generos.values(),
            w.HTML("<div style='height:6px'></div>"),
            self.ninguno,
            w.HTML("<hr style='margin:8px 0'>"),
            self.reconozco,
            w.HBox([self.b_ant, self.b_sig]),
            self.aviso,
        ], layout=w.Layout(padding="0 0 0 16px"))
        self.vista = w.HBox([self.imagen, panel])
        if len(self.respuestas) == len(self.muestra):
            self.terminar()
        else:
            self.mostrar()

    def marco_genero(self, cambio):
        if cambio["new"]:
            self.ninguno.value = False
            self.aviso.value = ""

    def marco_ninguno(self, cambio):
        if cambio["new"]:
            for b in self.generos.values():
                b.value = False
            self.aviso.value = ""

    def hay_seleccion(self):
        return self.ninguno.value or any(b.value for b in self.generos.values())

    # ---------- navegación ----------
    def mostrar(self):
        m = self.muestra[self.i]
        self.imagen.value = (self.paquete / m["archivo"]).read_bytes()
        previa = self.respuestas.get(m["codigo"], {})
        for es, b in self.generos.items():
            b.value = bool(int(previa.get(es, 0) or 0))
        self.ninguno.value = bool(int(previa.get("ninguno", 0) or 0))
        self.reconozco.value = bool(int(previa.get("reconozco", 0) or 0))
        self.progreso.value = (f"<h3 style='margin:0 0 8px'>Cartel {self.i + 1} de {len(self.muestra)}</h3>"
                               f"Respondidos: {len(self.respuestas)} · se guarda solo en "
                               f"<code>{self.ruta.name}</code>")
        self.b_ant.disabled = self.i == 0
        self.aviso.value = ""
        self.inicio = time.monotonic()

    def registrar(self):
        if not self.hay_seleccion():
            self.aviso.value = "<span style='color:#b00'>Marca al menos un género o «Ninguno».</span>"
            return False
        m = self.muestra[self.i]
        previo = float(self.respuestas.get(m["codigo"], {}).get("segundos", 0) or 0)
        self.respuestas[m["codigo"]] = {
            "codigo": m["codigo"], "anotador": self.nombre,
            **{es: int(b.value) for es, b in self.generos.items()},
            "ninguno": int(self.ninguno.value), "reconozco": int(self.reconozco.value),
            "segundos": round(previo + time.monotonic() - self.inicio, 1),
            "fecha": datetime.now().isoformat(timespec="seconds"),
        }
        self.guardar()
        return True

    def siguiente(self):
        if not self.registrar():
            return
        pendientes = [k for k, m in enumerate(self.muestra) if m["codigo"] not in self.respuestas]
        if not pendientes:
            self.terminar()
            return
        self.i = self.i + 1 if self.i + 1 < len(self.muestra) else pendientes[0]
        self.mostrar()

    def anterior(self):
        if self.i > 0:
            if self.hay_seleccion():
                self.registrar()
            self.i -= 1
            self.mostrar()

    def terminar(self):
        self.guardar()
        self.vista.children = [w.HTML(
            f"<h3>¡Terminaste! Respondiste los {len(self.muestra)} carteles. Gracias.</h3>"
            f"Tus respuestas quedaron en <code>{self.ruta}</code>.")]


def iniciar(paquete, nombre, carpeta_respuestas, al_guardar=None):
    app = Etiquetador(paquete, nombre, carpeta_respuestas, al_guardar)
    display(app.vista)
    return app
