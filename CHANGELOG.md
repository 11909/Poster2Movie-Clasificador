# Cambios

Formato: una sección por release, la más nueva arriba. Cada una dice qué cambió y por qué se
creyó que ayudaría. Los cambios a los contratos del README también se anotan aquí.

## Sin publicar

- **Después del techo humano** (rama `E-techo-asl`; pruebas en `tests/test_e_techo_asl.py`). Con 3 anotadores, v0.4.0
  ya iguala o supera a la mayoría humana en los débiles y el acuerdo humano en ellos es bajo (kappa 0.09–0.36):
  el cartel es ambiguo para esos géneros. Lo que falta es texto (maestro de D4). Tres pasos:
  - **Paso 1 · los modelos en la muestra humana:** `herramientas/techo_humano/predicciones_modelo.py` (predicciones
    de cualquier `.pt`, normal o combinado, sobre los carteles de la clave, con los vectores ya calculados) y
    `evaluar_humanos.py` acepta varios `--predicciones`, agrega la `mayoria` (con 3 o más anotadores), deja fuera a
    quien respondió menos de `--min-cobertura` (0.9) de la muestra y escribe `por_acuerdo.csv` (qué marca cada
    modelo según cuántos humanos marcaron el género). Notebook `E1_techo_modelos`. Es test: solo para el reporte.
  - **1d · pérdida `asl`** en `perdidas.py` (Ridnik et al., 2021): `gamma_pos`, `gamma_neg`, `clip`, `pos_weight`.
    Se creyó que ayudaría porque la auditoría 0c encontró etiquetas faltantes en train: con `clip` > 0, un negativo
    que el modelo ya cree positivo casi no empuja (en la BCE empuja al máximo). Recetas `D6_asl*` (γ- 4, clip 0.05) y
    `D6_aslc10*` (γ- 2, clip 0.10), la receta de v0.4.0 con 3 semillas. Notebook `E2_asl`; tabla `E_comparacion*.csv`.
  - **Paso 3 · `clasificador/ocr_piloto.py`:** EasyOCR en una muestra fija de train y val (la mitad con débiles), qué
    fracción trae texto además del título, y si el texto (codificador de texto de L/14) sube el AP de los débiles
    sobre la imagen sola (regresión logística, validación cruzada por franquicia). Decide si correr el OCR completo
    (2b). Notebook `E3_ocr_piloto` (GPU).
  - Todos los notebooks: si la rama cambió en GitHub mientras corrían, `empujar` integra esos cambios (rebase) y
    reintenta, en vez de fallar con "Updates were rejected".

- **Plan pesimista · pasos rápidos** (después de v0.4.0: D2 y D4 no aportaron). Nada de esto entrena una etapa 1;
  sale de modelos y predicciones fuera de pliegue que ya existen. Notebook `P1_pasos_rapidos` (+ `_kaggle`), rama
  `P-rapidos`; pruebas en `tests/test_pesimista.py`.
  - **0a · intervalos:** `umbrales --comparar ... --intervalos [--referencia M] [--bootstrap 2000]`. Bootstrap
    **pareado por franquicia**: en cada remuestreo todos los modelos se miden con las mismas películas de val y la
    misma partición en mitades, así la diferencia contra la referencia tiene su propio intervalo (mucho más
    angosto que el de cada modelo). Va a `resultados/<tabla>_intervalos.csv`. Se creyó necesario porque la columna
    "± débiles" solo mide cuánto cambia el resultado entre particiones de val, no la incertidumbre por muestreo,
    y el +0.007 de v0.4.0 no se podía distinguir del ruido. `--tabla` permite guardar en otro archivo:
    `comparacion_sin_trampa.csv` (la que lee `release --auto`) no cambia de forma.
  - `umbrales --comparar --fuente val` acepta modelos con etapa 2 (apilados): no tienen predicciones fuera de
    pliegue honestas de su salida, así que solo se comparan con umbrales de una mitad de val.
  - **0b/0c · `clasificador/diagnostico.py`:** `confusiones` (con qué géneros reales vienen los falsos positivos de
    cada débil y qué predice el modelo en sus falsos negativos), `cambios` (qué películas de un género gana o
    pierde un modelo contra otro, p. ej. la Fantasía de v0.4.0) y `auditoria` (en train fuera de pliegue, las
    etiquetas que el modelo cree más probablemente mal puestas, para revisarlas a mano). Umbrales solo de train
    fuera de pliegue. Salida en `resultados/diagnostico/<modelo>/`.
  - **1c · apilamiento que no toca val:** `apilamiento --paro train` detiene la etapa 2 con un pliegue de train
    (franquicias completas) en lugar de val, y `--cache` toma las predicciones fuera de pliegue de la caché de
    `umbrales` (no reentrena la etapa 1). Sin las opciones nuevas, todo da lo mismo que antes.
  - **1e:** ensamble de las 3 semillas de v0.3.0 (`f1_05`) y las 3 de v0.4.0 (`map_debiles`): Fantasía fue mejor con
    el primer criterio e Historia y Crimen con el segundo. Solo `ensamble` + `umbrales`.

- **Release automático desde D2** (`release.py --auto`, `elegir_ganador`): lee la tabla sin trampa y publica
  el modelo con mejor promedio de débiles SOLO si lo sube contra la referencia (v0.3.0, `B_l14_semillas_u`)
  sin bajar su F1 macro; si ninguno cumple, no hace nada. El `LEEME.md` lleva la tabla sin trampa como
  justificación. `D2_especialistas` (+ `_kaggle`) lo corre en el paso 4 con `TAG = "v0.4.0"`: si hay release,
  sube todo a `release-v0.4.0` (un solo Pull Request); si no, a `D2-especialistas`. La etiqueta sigue siendo
  a mano después de fusionar (celda final). Pruebas en `tests/test_release.py`.
- **Géneros débiles · D3, paro temprano configurable** (`entrenamiento.criterio` en el `.yaml`):
  `f1_05` (F1 macro a umbral 0.5, el de siempre y el valor por defecto: los `.pt` y `.yaml` de antes dan lo
  mismo), `map` (mAP macro) y `map_debiles` (AP promedio de los 4 débiles). Recetas `D3_l14_map*` y
  `D3_l14_mapdeb*` (la de v0.3.0 con cada criterio, 3 semillas). Notebook `D3_paro_map` (+ `_kaggle`).
- **Géneros débiles · D4, destilación con la sinopsis** (`sinopsis.py`, `destilacion.py`, pérdida
  `destilacion` en `perdidas.py`). Un maestro ve cartel + sinopsis (`texto_mpnet__sinopsis`,
  all-mpnet-base-v2); el alumno solo ve el cartel y aprende de las etiquetas y de las probabilidades fuera de
  pliegue del maestro. `entrenar_cabeza` acepta objetivos con columnas de más (etiquetas + maestro); el
  apilamiento y `umbrales` reentrenan a los alumnos igual. El predictor y `release` rechazan modelos con
  vectores de texto. Recetas `D4_maestro`, `D4_alumno*`. Notebook `D4_destilacion` (+ `_kaggle`).
- **Géneros débiles · D2, especialistas con negativos difíciles** (`especialistas.py`): cabezas binarias por
  género débil (3 semillas) que pesan más los negativos con los que se confunde (Misterio contra Thriller,
  Crimen, Terror; etc.). `entrenar` (con caché; no depende del modelo general) y `armar` (mezcla con un
  modelo general o el mejor de varios candidatos sin trampa; `alfa` elegido en train fuera de pliegue).
  Contrato 4: clave opcional `especialistas` en `combinado.py` (evaluar, predictor y `umbrales` la usan).
  Notebook `D2_especialistas` (+ `_kaggle`).
- `umbrales --comparar m1 m2 ...`: tabla sin trampa entre modelos (todos con los mismos umbrales), en
  `resultados/comparacion_sin_trampa.csv`. La caché de predicciones fuera de pliegue guarda una huella de la
  receta y se recalcula si la receta cambió.

- **Géneros débiles · ensamble de semillas y umbrales estables** (`clasificador/umbrales.py`,
  `notebooks/D1_semillas_umbrales.ipynb`). En `v0.2.0` Misterio cae de 0.383 (val) a 0.306 (test) e
  Historia de 0.460 a 0.359: se publicó la semilla con mejor Misterio en val y los umbrales se calibran y
  se miden en las mismas películas de val (233 de Historia). Remedios: promediar las 3 semillas
  (`ensamble.py`) y calibrar los umbrales con predicciones fuera de pliegue de train (~5× más películas,
  pliegues por franquicia, con caché en `predicciones/<miembro>__oof<k>.npz`) y/o con la curva F1
  suavizada (`--ventana`). `umbrales.estimar` compara las estrategias sin medir con umbrales que vieron
  las películas (val en dos mitades por franquicia, varias particiones) → `resultados/<modelo>/umbrales_estrategias.csv`.
  Ojo: el F1 en val de un modelo recalibrado no es comparable con el de uno calibrado en val (ese tiene
  ventaja); para la regla de publicación usen esa tabla. Prueba en `tests/test_umbrales.py`.

- Migración del clasificador desde el repo principal (`p2m/clasificador.py`,
  `p2m/evaluar_clasificador.py`) a este repo, con el repo principal como submódulo fijo en
  `f28928d`.
- Entrenamiento por experimentos `.yaml`, evaluación en val con registro, comparación entre
  modelos y preparación de releases.
- **Contrato 4 (nuevo):** modelo combinado para ensamble (7b) y apilamiento (6) en
  `clasificador/combinado.py`. `predictor` y `evaluar` lo cargan; un `.pt` normal se predice
  como un combinado de un miembro (mismas probabilidades que antes).
- **Contrato 3:** cada evaluación escribe su fila en `resultados/<nombre>/registro_<split>.csv`;
  `resultados/registro.csv` se arma con ellas y ya no va en git (los PR en paralelo no chocan).
- Notebooks por idea (ver README) y `00_reproducir_base` (antes `01_`).
- **Idea 7b (ensamble):** `clasificador/ensamble.py` alinea las predicciones de val de los
  miembros por id, las promedia (soft voting, pesos iguales), recalibra los 17 umbrales y guarda
  el combinado (contrato 4). Prueba en `tests/test_ensamble.py`; sin `xfail` en `test_idea7b`.
- **Idea 3 (MLP):** `cabezas.py` acepta `activacion: relu|gelu` y `layernorm: true|false` (capa =
  Linear → LayerNorm → activación → Dropout). Se creyó que GELU y la normalización ayudarían a que
  un MLP sobre 512 números se entrene más estable y combine mejor señales débiles (Misterio,
  Fantasía). Sin las claves nuevas la estructura no cambia (los `.pt` viejos cargan). Valores
  inválidos dan error.
- **Idea 4 (Focal Loss):** `perdidas.py` agrega `FocalLoss` (`tipo: focal`, `gamma`, `pos_weight`).
  Se creyó que bajar el peso de los aciertos fáciles enfocaría el entrenamiento en los géneros
  confusos. Decisión: el `pos_weight` de la BCE se conserva por defecto como α por género
  (γ = 0 reproduce exactamente la BCE de la base); `pos_weight: false` lo quita (`B4_focal_g2_sinpw`).
- **Idea 5 (zero-shot):** `zeroshot.py` (`FRASES`, `similitudes`, `calcular`, `--diagnostico`) y la
  variante `zeroshot` en `codificadores.py` (`CodificadorZeroshot`, comparte el CLIP cargado y da lo
  mismo que `calcular`). Se creyó que 17 pistas con significado darían a la cabeza un mejor punto de
  partida para los géneros raros. Ojo: son lineales en la imagen; con cabeza lineal no agregan
  información (ver `docs/PAREJA_B.md`), por eso también `B5_zeroshot_mlp`.
- Nuevo `clasificador/ranking.py`: ordena los experimentos de una idea contra la base con la regla 6.
- Quitados los `xfail` de las ideas 3, 4 y 5; `tests/test_pareja_b.py` cubre las tres, el predictor
  con un modelo imagen + pistas y el ranking.
- **Para integrar en el repo principal:** una cabeza con GELU o LayerNorm necesita llevar
  `construir_cabeza` de `cabezas.py` a `p2m/clasificador.py` (ver `docs/PAREJA_C.md`).
- **Resultados de la Pareja B (validación; base: F1 macro 0.544, débiles 0.384):** focal γ=1, 2, 3 igual a la base (cabeza lineal). Pistas zero-shot: igual a la base con cabeza lineal y peor con MLP (0.535, sobreajuste). MLP 512×256 GELU LayerNorm dropout 0.5: F1 macro 0.544 a 0.550 con 4 semillas, sin mejora confiable en los débiles. `B_combinado` (ese MLP + focal γ=2), 4 semillas: F1 macro 0.551 (+0.007) y mAP 0.548 (+0.010); débiles 0.386 (+0.002, dentro del ruido: suben Misterio y Crimen, bajan Historia y Fantasía). Sin `pos_weight` (focal γ=2, 4 semillas): F1 macro 0.548 con cabeza lineal; `B_combinado_sinpw` F1 macro 0.551, mAP 0.552, débiles 0.388 (varía 0.374 a 0.399 entre semillas; Misterio sube en las 4). Base con 4 semillas: F1 macro 0.544 a 0.545.
- **Idea 6 (apilamiento):** `clasificador/apilamiento.py`. `pliegues` reparte train en k pliegues
  por franquicia (columna `coleccion`; una saga nunca en dos pliegues). `apilar` reentrena cada
  miembro k veces con su misma receta para tener predicciones **fuera de pliegue** de train, entrena
  una etapa 2 lineal 17 → 17 residual (arranca en ceros = la etapa 1 tal cual; L2 hacia cero; paro
  temprano con la pérdida en val), calibra umbrales en val sobre la salida final y guarda el
  combinado (contrato 4). También guarda `predicciones/<nombre>_oof.npz` y, si es lineal,
  `resultados/<nombre>/pesos_etapa2.csv` y `mapa_calor.png`. Se creyó que aprovechar con qué géneros
  aparece cada uno (Misterio con Thriller o Crimen) ayudaría a los débiles. Prueba en
  `tests/test_apilamiento.py`; sin `xfail` en `test_idea6`.
- `entrenar.py`: el ciclo de entrenamiento pasa a `entrenar_cabeza` (lo reutiliza el apilamiento
  por pliegue). Mismo resultado bit a bit que antes.
- **Cierre:** `clasificador/cierre.py` elige un miembro por codificador (el primero según `ranking`;
  sin combinados ni experimentos evaluados con menos películas de val que la base, como `A2_ocr`) y
  `notebooks/C_cierre.ipynb` corre el cierre: vectores `clip_l14__3recortes`, experimentos
  `A1_l14_3recortes` y `B_l14_combinado_sinpw` (3 semillas), ensambles, apilamiento, tabla final y
  memoria en T4. Se creyó que llevar a L/14 lo que ayudó en B/32 (3 recortes, MLP + focal) y combinar
  codificadores daría el mejor modelo para el release. Prueba en `tests/test_cierre.py`.
- Pendiente: publicar `v0.1.0` con la base reproducida (debe dar F1 macro 0.537 en test).
