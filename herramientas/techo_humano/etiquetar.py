"""
Etiquetado a ciegas de carteles (techo humano, Poster2Movie).

Uso (en la carpeta del paquete, junto a muestra.csv y carteles/):
    python etiquetar.py

Solo necesita Python 3.9+ y Pillow (pip install pillow). tkinter viene con Python.
Las respuestas se guardan después de cada cartel en respuestas_<nombre>.csv,
así que se puede cerrar y continuar después.

Atajos de teclado:
    1 Misterio · 2 Crimen · 3 Fantasía · 4 Historia · 0 Ninguno · R Reconozco la película
    Enter = Siguiente · Flecha izquierda = Anterior
"""

import csv
import os
import random
import re
import sys
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, simpledialog

try:
    from PIL import Image, ImageTk
except ImportError:
    sys.exit("Falta Pillow. Instálalo con:  pip install pillow")

AQUI = Path(__file__).resolve().parent
GENEROS = [("Misterio", "Mystery"), ("Crimen", "Crime"), ("Fantasia", "Fantasy"), ("Historia", "History")]
COLUMNAS = ["codigo", "anotador", *[g for g, _ in GENEROS], "ninguno", "reconozco", "segundos", "fecha"]
ALTO_MAX = 620

INSTRUCCIONES = """\
Vas a ver unos {n} carteles de películas, uno por uno.

Para cada cartel marca cuáles de estos géneros crees que tiene la película,
usando SOLO lo que ves en el cartel:

    Misterio · Crimen · Fantasía · Historia

• Puede tener varios a la vez, o ninguno (en ese caso marca "Ninguno").
  Muchos carteles no son de ninguno de los cuatro: es normal.
• Si reconoces la película (sabes cuál es), marca "Reconozco la película"
  y aun así responde lo que te sugiere el cartel.
• No busques nada en internet ni lo comentes con la otra persona.
• No hay tiempo límite, pero no le pienses demasiado: tu primera impresión vale.

Atajos: 1-4 géneros · 0 Ninguno · R Reconozco · Enter Siguiente · ← Anterior
Tu avance se guarda solo: puedes cerrar y continuar después.
"""


def limpiar_nombre(nombre: str) -> str:
    nombre = re.sub(r"[^A-Za-z0-9_-]+", "_", nombre.strip()).strip("_")
    return nombre[:40]


def leer_muestra() -> list[dict]:
    ruta = AQUI / "muestra.csv"
    if not ruta.exists():
        sys.exit(f"No encuentro {ruta}. Corre este programa dentro de la carpeta del paquete.")
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class App:
    def __init__(self, raiz: tk.Tk, nombre: str, muestra: list[dict]):
        self.raiz, self.nombre = raiz, nombre
        # cada anotador ve un orden distinto (pero siempre el mismo al reanudar)
        self.muestra = muestra[:]
        random.Random(f"orden-{nombre.lower()}").shuffle(self.muestra)
        self.ruta = AQUI / f"respuestas_{nombre}.csv"
        self.respuestas: dict[str, dict] = self.cargar()
        self.i = next((k for k, m in enumerate(self.muestra) if m["codigo"] not in self.respuestas), len(self.muestra))
        self.inicio = time.monotonic()

        raiz.title(f"Etiquetado de carteles — {nombre}")
        cuerpo = tk.Frame(raiz, padx=12, pady=12)
        cuerpo.pack(fill="both", expand=True)
        self.lienzo = tk.Label(cuerpo, bg="#222", width=420, height=ALTO_MAX)
        self.lienzo.grid(row=0, column=0, rowspan=12, sticky="n")

        panel = tk.Frame(cuerpo, padx=16)
        panel.grid(row=0, column=1, sticky="n")
        self.progreso = tk.Label(panel, font=("Segoe UI", 12, "bold"))
        self.progreso.pack(anchor="w", pady=(0, 12))
        tk.Label(panel, text="¿Qué géneros tiene esta película?", font=("Segoe UI", 11)).pack(anchor="w")

        self.vars = {}
        for k, (es, en) in enumerate(GENEROS, 1):
            v = tk.IntVar()
            tk.Checkbutton(panel, text=f"[{k}] {es.replace('Fantasia', 'Fantasía')}  ({en})", variable=v,
                           font=("Segoe UI", 11), command=self.marco_genero).pack(anchor="w", pady=2)
            self.vars[es] = v
        self.ninguno = tk.IntVar()
        tk.Checkbutton(panel, text="[0] Ninguno de los cuatro", variable=self.ninguno,
                       font=("Segoe UI", 11), command=self.marco_ninguno).pack(anchor="w", pady=(8, 2))
        tk.Frame(panel, height=2, bg="#ccc").pack(fill="x", pady=10)
        self.reconozco = tk.IntVar()
        tk.Checkbutton(panel, text="[R] Reconozco la película", variable=self.reconozco,
                       font=("Segoe UI", 11)).pack(anchor="w")

        botones = tk.Frame(panel, pady=16)
        botones.pack(anchor="w")
        self.b_ant = tk.Button(botones, text="← Anterior", width=12, command=self.anterior)
        self.b_ant.pack(side="left", padx=(0, 8))
        tk.Button(botones, text="Siguiente →", width=12, command=self.siguiente).pack(side="left")
        self.aviso = tk.Label(panel, fg="#b00", font=("Segoe UI", 10))
        self.aviso.pack(anchor="w")

        for k, (es, _) in enumerate(GENEROS, 1):
            raiz.bind(str(k), lambda e, es=es: self.alternar(self.vars[es], self.marco_genero))
        raiz.bind("0", lambda e: self.alternar(self.ninguno, self.marco_ninguno))
        raiz.bind("<KeyPress-r>", lambda e: self.alternar(self.reconozco))
        raiz.bind("<KeyPress-R>", lambda e: self.alternar(self.reconozco))
        raiz.bind("<Return>", lambda e: self.siguiente())
        raiz.bind("<Left>", lambda e: self.anterior())
        raiz.protocol("WM_DELETE_WINDOW", self.cerrar)

        if self.i >= len(self.muestra):
            self.terminar()
        else:
            self.mostrar()

    # ---------- archivo ----------
    def cargar(self) -> dict[str, dict]:
        if not self.ruta.exists():
            return {}
        with open(self.ruta, newline="", encoding="utf-8") as f:
            return {r["codigo"]: r for r in csv.DictReader(f)}

    def guardar(self):
        temporal = self.ruta.with_suffix(".tmp")
        with open(temporal, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNAS)
            w.writeheader()
            for m in self.muestra:  # en el orden en que se vieron
                if m["codigo"] in self.respuestas:
                    w.writerow(self.respuestas[m["codigo"]])
        os.replace(temporal, self.ruta)

    # ---------- casillas ----------
    @staticmethod
    def alternar(var: tk.IntVar, despues=None):
        var.set(1 - var.get())
        if despues:
            despues()

    def marco_genero(self):
        if any(v.get() for v in self.vars.values()):
            self.ninguno.set(0)
        self.aviso.config(text="")

    def marco_ninguno(self):
        if self.ninguno.get():
            for v in self.vars.values():
                v.set(0)
        self.aviso.config(text="")

    # ---------- navegación ----------
    def mostrar(self):
        m = self.muestra[self.i]
        imagen = Image.open(AQUI / m["archivo"]).convert("RGB")
        escala = min(ALTO_MAX / imagen.height, 420 / imagen.width, 1.0)
        imagen = imagen.resize((max(1, int(imagen.width * escala)), max(1, int(imagen.height * escala))))
        self.foto = ImageTk.PhotoImage(imagen)
        self.lienzo.config(image=self.foto, width=420, height=ALTO_MAX)

        previa = self.respuestas.get(m["codigo"], {})
        for es, v in self.vars.items():
            v.set(int(previa.get(es, 0) or 0))
        self.ninguno.set(int(previa.get("ninguno", 0) or 0))
        self.reconozco.set(int(previa.get("reconozco", 0) or 0))
        hechos = len(self.respuestas)
        self.progreso.config(text=f"Cartel {self.i + 1} de {len(self.muestra)}   ·   respondidos: {hechos}")
        self.b_ant.config(state="normal" if self.i > 0 else "disabled")
        self.aviso.config(text="")
        self.inicio = time.monotonic()

    def registrar(self) -> bool:
        if not self.ninguno.get() and not any(v.get() for v in self.vars.values()):
            self.aviso.config(text="Marca al menos un género o «Ninguno».")
            return False
        m = self.muestra[self.i]
        previo = float(self.respuestas.get(m["codigo"], {}).get("segundos", 0) or 0)
        self.respuestas[m["codigo"]] = {
            "codigo": m["codigo"], "anotador": self.nombre,
            **{es: v.get() for es, v in self.vars.items()},
            "ninguno": self.ninguno.get(), "reconozco": self.reconozco.get(),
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
        # el que sigue (aunque ya esté respondido, por si se regresó a corregir)
        self.i = self.i + 1 if self.i + 1 < len(self.muestra) else pendientes[0]
        self.mostrar()

    def anterior(self):
        if self.i > 0:
            if self.ninguno.get() or any(v.get() for v in self.vars.values()):
                self.registrar()  # no perder lo marcado en el cartel actual
            self.i -= 1
            self.mostrar()

    def terminar(self):
        self.guardar()
        messagebox.showinfo("¡Terminaste!",
                            f"Respondiste los {len(self.muestra)} carteles. Gracias.\n\n"
                            f"Envía este archivo:\n{self.ruta}")
        self.raiz.destroy()

    def cerrar(self):
        faltan = len(self.muestra) - len(self.respuestas)
        if faltan and not messagebox.askyesno(
                "Salir", f"Te faltan {faltan} carteles. Tu avance ya está guardado.\n¿Salir y continuar después?"):
            return
        self.raiz.destroy()


def main():
    muestra = leer_muestra()
    raiz = tk.Tk()
    raiz.withdraw()
    nombre = ""
    while not nombre:
        crudo = simpledialog.askstring("Etiquetado de carteles", "Escribe tu nombre (sin espacios ni acentos):", parent=raiz)
        if crudo is None:
            return
        nombre = limpiar_nombre(crudo)
    if not (AQUI / f"respuestas_{nombre}.csv").exists():
        messagebox.showinfo("Instrucciones", INSTRUCCIONES.format(n=len(muestra)), parent=raiz)
    raiz.deiconify()
    App(raiz, nombre, muestra)
    raiz.mainloop()


if __name__ == "__main__":
    main()
