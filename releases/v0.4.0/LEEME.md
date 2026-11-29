# v0.4.0 — D3_l14_mapdeb_semillas_u

Elegido automáticamente con la tabla sin trampa (modelo (umbrales oof+val, ventana 5); val en mitades por franquicia): es el que más sube el promedio de los débiles sin bajar el F1 macro de B_l14_semillas_u. El F1 de `evaluar` en val de v0.3.0 y anteriores está inflado (umbrales calibrados en las mismas películas), por eso la decisión sale de esta tabla y no de la de abajo.

| Sin trampa (val) | B_l14_semillas_u | D3_l14_mapdeb_semillas_u | Diferencia |
| --- | --- | --- | --- |
| F1 Misterio | 0.365 | 0.368 | +0.003 |
| F1 Historia | 0.456 | 0.478 | +0.022 |
| F1 Fantasía | 0.495 | 0.484 | -0.011 |
| F1 Crimen | 0.480 | 0.492 | +0.011 |
| **Promedio débiles** | 0.449 | 0.456 | +0.007 |
| **F1 macro** | 0.616 | 0.618 | +0.002 |

Vectores: clip_l14__centro · commit del modelo: ff01eba

| Métrica | Validación | Test |
| --- | --- | --- |
| F1_macro | 0.620 | 0.613 |
| F1_micro | 0.660 | 0.657 |
| mAP | 0.648 | 0.636 |
| acierto_exacto | 0.227 | 0.214 |
| F1 Misterio | 0.368 | 0.322 |
| F1 Historia | 0.478 | 0.412 |
| F1 Fantasía | 0.484 | 0.446 |
| F1 Crimen | 0.493 | 0.519 |

## Contra v0.3.0 (F1 en test)

| Género | v0.3.0 | v0.4.0 | Diferencia |
| --- | --- | --- | --- |
| Misterio | 0.313 | 0.322 | +0.010 |
| Historia | 0.388 | 0.412 | +0.024 |
| Fantasía | 0.453 | 0.446 | -0.008 |
| Crimen | 0.504 | 0.519 | +0.015 |
| Acción | 0.707 | 0.711 | +0.004 |
| Aventura | 0.508 | 0.527 | +0.019 |
| Animación | 0.917 | 0.910 | -0.007 |
| Comedia | 0.709 | 0.713 | +0.004 |
| Documental | 0.593 | 0.589 | -0.004 |
| Drama | 0.755 | 0.756 | +0.002 |
| Familia | 0.668 | 0.675 | +0.007 |
| Terror | 0.755 | 0.755 | +0.000 |
| Romance | 0.590 | 0.600 | +0.010 |
| Ciencia ficción | 0.601 | 0.598 | -0.003 |
| Thriller | 0.612 | 0.618 | +0.006 |
| Guerra | 0.558 | 0.559 | +0.001 |
| Western | 0.703 | 0.706 | +0.003 |
| **F1 macro** | 0.608 | 0.613 | +0.005 |
