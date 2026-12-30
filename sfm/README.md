# SfM monocular — proyecto final CVIS

Seis combinaciones experimentales (tres tipos de SfM × dos frontends), independientes del baseline COLMAP. Se reutiliza el código de los laboratorios 4 y 5: descomposición de E y `pose_matrix` (`fundamental_matrix.py`), proyección/desproyección Kannala-Brandt y triangulación mediante planos (`camera.py`), PnP con OpenCV (como en el laboratorio 4) y BA adaptado a observaciones parciales (`bundleAdjustment.py`).

## Estructura e instalación

Extrae el ZIP en la raíz de tu proyecto, de modo que quede así. No es necesario borrar ni mover los resultados de COLMAP.

```text
proyecto_final/
├── calib.yaml
├── data/images/
│   ├── new/    # Seq_035
│   └── old/    # Seq_027
├── colmap/     # baseline ya existente
├── sfm/
│   ├── sfm_conventional.py
│   ├── sfm_robust.py
│   ├── sfm_deformable.py
│   ├── main.py
│   ├── camera.py
│   ├── fundamental_matrix.py
│   ├── learned_features.py
│   ├── features.py
│   ├── reconstruction.py
│   ├── bundleAdjustment.py
│   ├── test_synthetic.py
│   ├── compare.py
│   ├── requirements_learned.txt
│   ├── requirements.txt
│   └── README.md
└── results/sfm/ # generado automáticamente
```

Desde la raíz, en tu venv de Python (no necesitas activar el entorno de Conda de COLMAP):

```bash
python -m pip install -r sfm/requirements.txt
python sfm/sfm_conventional.py
python sfm/sfm_robust.py
python sfm/sfm_deformable.py
```

El primer comando de SfM calcula las características y los matches; los dos siguientes reutilizan la caché si no cambian imágenes, calibración ni parámetros de matching. Las tres versiones SIFT funcionan en CPU; el frontend aprendido también admite CPU y CUDA mediante PyTorch. Si tu venv ya tiene OpenCV, NumPy, SciPy y Matplotlib, no necesitas reinstalarlos si cumplen las versiones.

Cada script admite `-h` para mostrar opciones. Si la raíz o calibración cambian, utiliza `--root /ruta/proyecto_final` y/o `--calib /ruta/calib.yaml`. No se copia ni modifica `calib.yaml`.

## Comparación SIFT vs. SuperPoint + LightGlue

El enunciado recomienda SuperPoint + LightGlue (no SuperGlue). Para instalarlo desde el repositorio oficial, en tu venv:

```bash
python -m pip install -r sfm/requirements_learned.txt
```

Si quieres una instalación PyTorch solo CPU, instala primero torch y torchvision desde https://pytorch.org/get-started/locally/ seleccionando CPU y después ejecuta el comando anterior. El primer uso de SuperPoint y LightGlue necesita conexión para descargar pesos preentrenados. Consulta la licencia de SuperPoint en el repositorio oficial https://github.com/cvg/LightGlue.

Ejecuta los seis experimentos con el mismo límite solicitado de características (2048 es una opción más moderada para CPU que el valor por defecto de 4096):

```bash
python sfm/sfm_conventional.py --matcher sift --max-features 2048
python sfm/sfm_robust.py --matcher sift --max-features 2048
python sfm/sfm_deformable.py --matcher sift --max-features 2048
python sfm/sfm_conventional.py --matcher superpoint --max-features 2048 --device cpu
python sfm/sfm_robust.py --matcher superpoint --max-features 2048 --device cpu
python sfm/sfm_deformable.py --matcher superpoint --max-features 2048 --device cpu
python sfm/compare.py
```

Puedes utilizar `--device cuda` si tienes PyTorch con CUDA disponible o `--device auto` para seleccionarlo automáticamente. El matching aprendido calcula los puntos en la resolución original, filtra los keypoints con la misma máscara y valida las correspondencias con el mismo RANSAC que SIFT. Las cachés son independientes por frontend y sus parámetros; la de SIFT de la versión anterior sigue siendo compatible si no cambian los parámetros. Cada grupo de tres reutiliza su caché. Los resultados nuevos se guardan en subdirectorios por matcher, sin borrar los experimentos de la versión anterior. Los tiempos de frontend con caché no deben compararse con tiempos de ejecución en frío: usa `--no-cache` si vas a medirlos de forma controlada. El número efectivo de keypoints puede diferir entre detectores aun con el mismo límite.

`compare.py` genera `comparison.csv` y `comparison_old.csv` (por cámara antigua) en `results/sfm/`. Informa de ejecuciones pendientes o fallidas, no las confunde con resultados cero. No alinea las poses ni calcula errores absolutos; la comparación geométrica exige Sim(3) y un conjunto común de cámaras nuevas.

## Algoritmo común

1. Leer todas las imágenes y calibración KannalaBrandt8; comprobar resolución. No redimensionar.
2. SIFT (OpenCV) + BFMatcher con ratio test o SuperPoint + LightGlue preentrenados; ambos filtran zonas casi negras y saturadas. Se calculan pares new-new y new-old; no old-old porque las antiguas se tratan como consultas independientes. No se reutiliza ninguna pose, punto ni correspondencia de COLMAP. No se usa DSP-SIFT ni guided matching en el SfM propio.
3. Verificación epipolar con `findEssentialMat` + RANSAC en coordenadas normalizadas obtenidas a partir de los rayos KB. El umbral angular es aproximado; las comprobaciones posteriores usan píxeles distorsionados originales. El mapa se construye con los matches verificados new-new.
4. Seleccionar par inicial con soporte, paralaje, cheirality y error de reproyección. Construir feature tracks sin duplicar imágenes dentro de un track. Descomponer E y triangular mediante las funciones del laboratorio.
5. Registrar cámaras nuevas incrementalmente mediante PnP + RANSAC, ampliar los puntos 3D y ejecutar BA esparso. Filtrar observaciones con error elevado o profundidad negativa. No forzar cámaras sin suficientes correspondencias.
6. Congelar el mapa y localizar cada imagen antigua mediante correspondencias 2D–3D (votos de matches new-old asociados a tracks del mapa), PnP + RANSAC y refinamiento. No se requiere que una correspondencia new-old satisfaga E para ser candidata a PnP; se verifica con la geometría 3D. Si PnP falla, se informa explícitamente.

## Diferencias entre los tres scripts

- **Conventional:** BA y refinamiento de pose con pérdida cuadrática (L2). RANSAC y filtrado geométrico siguen activos.
- **Robust:** misma estructura, pero pérdida Huber en BA y refinamiento de pose. SciPy aplica Huber a cada componente del residual. `--loss-scale` fija su escala en píxeles.
- **Deformable:** mapa nuevo robusto y localización rígida inicial como en robust. Después, para cada imagen antigua localizada, optimiza su pose y una deformación independiente por cada landmark que pasó PnP. No modifica la nube nueva. Se añade un grafo kNN de puntos 3D y regularizadores elástico, de suavidad tipo viscosa y de anclaje. Es una versión estática simplificada del modelo viscoelástico de NR-SLAM (diapositivas de Medical SLAM), no una implementación completa de NR-SLAM ni un modelo temporal de dos semanas.

El residual deformable contiene:

- error de reproyección KB con Huber vectorial;
- cambios de distancia entre vecinos, ponderados por su distancia original;
- diferencias de desplazamiento entre vecinos;
- magnitud del desplazamiento de cada punto (prior hacia el mapa original, necesario para limitar la ambigüedad entre pose y deformación).

Los desplazamientos están parametrizados en unidades de la mediana de las aristas del grafo. Los pesos `--elastic 20 --viscous 10 --anchor 10` son valores iniciales experimentales, no calibrados físicamente. Un anclaje positivo reduce la ambigüedad, pero no garantiza una pose físicamente correcta. El refinamiento deformable usa los inliers de la pose rígida: no rescata una imagen para la que PnP no logra una inicialización. No modela deformación dentro de Seq_035 más allá de los métodos robustos y el filtrado; tampoco acopla temporalmente las distintas imágenes antiguas.

## Parámetros que puedes ajustar

Defaults compartidos: 4096 características solicitadas a SIFT, contrastThreshold 0.01, ratio 0.85, umbral epipolar 3 px aproximados, umbral de reproyección 5 px, mínimo 30 inliers para seleccionar un par inicial, mínimo 12 inliers PnP, paralaje mínimo 1.5 grados, máximo 8000 puntos en el mapa, BA cada 4 nuevas cámaras y máximo 50 evaluaciones por BA.

Si falla la inicialización, revisa `matches.csv` antes de cambiar parámetros. Ejemplo de una prueba más permisiva (solo si hay evidencia de correspondencias suficientes; puede reducir fiabilidad):

```bash
python sfm/sfm_conventional.py --ratio 0.9 --min-seed 20 --min-pnp 8 --seed-candidates 100
```

Si usas otra configuración, pásala también a los otros dos scripts para hacer una comparación coherente. `--no-cache` recalcula características y matches. `--max-points` y `--ba-iters` permiten reducir coste; el límite de puntos también puede reducir cobertura. No se inventan poses cuando falla el registro.

## Resultados

Cada ejecución escribe en `results/sfm/{sift,superpoint}/{conventional,robust,deformable}/`:

- `poses.json`: poses T_cw (mundo a cámara), T_wc (cámara a mundo), imagen de referencia y escala.
- `reconstruction.npz`: puntos, identificadores, nombres, poses y observaciones. Las filas de `observations` son `[point_id, image_id, keypoint_id, u, v]`. `image_id` indexa `image_names`, y las matrices `T_cw` y `T_wc` siguen el orden de `registered_ids`. Los puntos se almacenan en el orden de `point_ids`. En las imágenes antiguas se guardan las observaciones de PnP.
- `points3D.ply`: mapa de las nuevas, visualizable con MeshLab/CloudCompare.
- `scene.png`: vista 3D con cámaras nuevas azules y antiguas naranjas (se puede desactivar con `--no-plot`).
- `matches.csv`: matches brutos e inliers epipolares de todos los pares evaluados.
- `metrics.json`: registro, nº de puntos, observaciones, RMSE del mapa, RMSE de las antiguas, historial de BA, tiempos y parámetros. El tiempo del frontend incluye la lectura de caché en ejecuciones posteriores; no es comparable directamente con el cálculo en frío. El RMSE de la imagen antigua se calcula sobre los inliers de PnP, y en la variante deformable se reporta con y sin los desplazamientos estimados.
- Solo deformable: `deformations.npz` (claves `point_ids_ID`, `delta_ID`, donde ID es el índice de imagen) y `deformed_NOMBRE.ply` (subconjunto observado en esa imagen, no la nube completa).
- Si falla el SfM inicial, `failure.json` indica el problema y se conserva `matches.csv`.

Cada ejecución sustituye los archivos generados de su propia variante, no los archivos de COLMAP ni las imágenes. Guarda una copia si quieres conservar un experimento con parámetros distintos.

El sistema de coordenadas es el de la primera cámara del par inicial y la distancia entre las dos cámaras iniciales se fija a 1. No hay escala métrica absoluta. Para comparar con COLMAP, alinear por Sim(3) con cámaras nuevas comunes, no con las antiguas que se quieren evaluar. Un RMSE bajo (especialmente con deformaciones libres) no demuestra una pose más exacta; comparar también nº de inliers, cobertura espacial, magnitud de deformaciones y estabilidad de la pose, idealmente sobre observaciones independientes. Las variantes pueden registrar conjuntos diferentes de cámaras y puntos, por lo que también conviene comparar las observaciones comunes. COLMAP no es ground truth.

La comparación con COLMAP, las regiones comunes y VGGT/DUSt3R/MASt3R se dejan para las siguientes etapas del proyecto.

## Prueba sintética

```bash
python sfm/test_synthetic.py
```

Prueba proyección/desproyección KB, verificación epipolar, tracks parciales, triangulación, registro de 4 cámaras nuevas y una antigua, escala y las tres optimizaciones con una deformación sintética. También se han probado los tres ejecutables de principio a fin con imágenes sintéticas y la exportación de resultados. En esta actualización se han repetido las pruebas sintéticas geométricas; no se ha probado la inferencia real de SuperPoint/LightGlue ni se han ejecutado sobre las imágenes reales de EndoMapper de tu equipo; los parámetros pueden necesitar ajuste.

Referencia del método deformable: Gómez-Rodríguez et al., *NR-SLAM: Non-Rigid Monocular SLAM*, IEEE T-RO, 2024, y presentación `Real-Time-Medical-SLAM.pdf`, páginas 13–19 (del PDF).
