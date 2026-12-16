# Rapport phase 3 : quantification du latent, comparaison équitable PTQ / QAT

Projet SIR 4TC, INSA Lyon : codec d'image à base d'autoencodeur (PyTorch, CIFAR-10).

> **État :** expérience terminée le 14/12/2026 (exécution complète de `run_all.sh` : 6 h 03). Toutes les figures citées se trouvent dans `results/v2/`.

---

## 1. Objectif

L'autoencodeur compresse une image 3 × 32 × 32 en un **latent** c × 8 × 8 (c = nombre de canaux), puis reconstruit l'image à partir de ce latent. Pour stocker le latent avec moins de bits, on **arrondit** (on quantifie) chaque valeur du latent : de float32 (32 bits) à float16, puis 8, 4, 2 et 1 bit.

Questions de la phase 3 :
- De combien l'arrondi du latent dégrade-t-il la qualité de l'image (PSNR) ?
- Il existe deux façons de faire, laquelle est la meilleure ?
  - **PTQ** (post-training quantization) : on entraîne normalement, et on arrondit seulement à l'utilisation.
  - **QAT** (quantization-aware training) : le modèle s'habitue à l'arrondi dès l'entraînement.

La taille du latent est mesurée en **bpp** (bits par pixel) :

```
bpp = c × 8 × 8 × bits / (32 × 32)
```

L'image d'origine fait 24 bpp (3 couleurs × 8 bits). Exemple : c = 12 à 4 bits donne 3 bpp, soit une image 8 fois plus petite que l'originale.

---

## 2. Pourquoi refaire l'expérience (version v2)

La première version (`grid.py`) donnait des résultats inexplicables. Exemple avec le ViT, C = 12 :

| | PSNR |
|---|---|
| Modèle float32 (sans arrondi) | 26,50 dB |
| QAT 8 bits | **29,23 dB** |

L'arrondi ne peut que **perdre** de l'information, et pourtant le QAT 8 bits faisait mieux que le modèle sans arrondi. Il y a deux causes :

1. **Chaque modèle QAT était réentraîné depuis zéro**, avec une seule graine (seed). L'écart entre PTQ et QAT se mélangeait donc au hasard de chaque entraînement : un modèle avait simplement mieux appris que l'autre.
2. **Le PTQ arrondissait sur l'intervalle fixe [0, 1]** pour tous les canaux. Si les valeurs d'un canal ne se trouvent que dans [0,1 ; 0,6], la plupart des niveaux d'arrondi sont gaspillés. Cette méthode désavantageait le PTQ.

**Principe de la v2 :** PTQ et QAT doivent utiliser **la même règle d'arrondi** et **ne différer que par les poids**. L'écart de PSNR entre les deux mesure alors uniquement l'effet d'un entraînement qui tient compte de l'arrondi.

`grid.py` et `autoencoder.py` sont conservés tels quels comme expériences exploratoires initiales.

---

## 3. Notions principales

### 3.1 Arrondi par canal

Chaque canal k a un intervalle `[z_min[k], z_max[k]]`. Arrondir sur `bits` bits revient à découper cet intervalle en `2^bits` niveaux régulièrement espacés et à ramener chaque valeur au niveau le plus proche :

```
levels = 2^bits − 1
q      = round( (z − z_min) / (z_max − z_min) × levels )    # entier de 0 à levels
z_q    = z_min + q / levels × (z_max − z_min)               # valeur après arrondi
```

Le fichier ne contient que les entiers `q` (exactement `bits` bits par valeur). Le décodeur a besoin de `z_min` et `z_max` pour recalculer `z_q`.

### 3.2 Calibration

La **calibration** mesure l'intervalle réel de chaque canal sur le modèle entraîné. On passe 5 000 images dans l'encodeur, puis on prend :
- `z_min[k]` = quantile 0,1 % des valeurs du canal k,
- `z_max[k]` = quantile 99,9 %.

On utilise des quantiles plutôt que le min/max absolu pour que quelques valeurs aberrantes n'élargissent pas l'intervalle. La calibration **n'entraîne rien** : elle décide seulement où placer les niveaux d'arrondi.

### 3.3 Gradient à travers l'arrondi (straight-through)

La fonction `round` a une dérivée nulle presque partout, on ne peut donc pas entraîner directement à travers elle. Pendant l'entraînement QAT, on utilise l'astuce du **straight-through estimator** : la passe avant utilise la valeur arrondie, la passe arrière fait comme s'il n'y avait pas d'arrondi (dérivée = 1). C'est la même méthode que dans `grid.py`.

### 3.4 Méthodes comparées

Toutes les méthodes suivent le même chemin : **image de test → encodeur → (arrondi ?) → décodeur → comparaison avec l'image d'origine → PSNR**. Elles ne diffèrent que par les poids et la façon d'arrondir :

| Méthode | Poids | Arrondi du latent | Bits |
|---|---|---|---|
| `float32` | modèle float | aucun | 32 |
| `float16` | modèle float | conversion en float16 | 16 |
| `ptq_naive` | modèle float | intervalle [0, 1] (ancienne méthode) | 8, 4, 2, 1 |
| `ptq_calib` | modèle float | intervalle de calibration | 8, 4, 2, 1 |
| `qat` | modèle affiné en QAT | **même** intervalle de calibration | 8, 4, 2, 1 |
| `floatft` | modèle affiné **sans** arrondi (témoin) | aucun | 32 |

**La comparaison la plus importante :** `ptq_calib` contre `qat`, pour le même modèle, le même C, la même graine et le même nombre de bits.

**Pourquoi `floatft` ?** QAT = modèle float + 5 epochs d'entraînement supplémentaires avec arrondi. Si le QAT fait mieux que le PTQ, cela pourrait venir uniquement des 5 epochs en plus, et non de l'arrondi. `floatft` reçoit aussi 5 epochs supplémentaires, mais sans arrondi : il mesure donc à part l'effet de « l'entraînement en plus ». Si le modèle float a convergé, `floatft` ≈ `float32`.

---

## 4. Démarche

```
                        CIFAR-10
        train_x (45 000)    val_x (5 000)    test_x (10 000)
              │                  │                 │
              ▼                  │                 │
 ┌─────────────────────────┐     │                 │
 │ 1. train_float.py       │◄────┘ suivi           │
 │ entraînement, SANS      │                       │
 │ arrondi                 │                       │
 └───────────┬─────────────┘                       │
             │ modèle float (_float.pt)            │
             ▼                                     │
 ┌─────────────────────────┐                       │
 │ 2. calibrate.py         │ 5 000 premières       │
 │ mesure z_min, z_max     │ images de train_x     │
 │ par canal (pas          │                       │
 │ d'entraînement)         │                       │
 └───────────┬─────────────┘                       │
             │ intervalles (_calib.pt)             │
             ▼                                     │
 ┌─────────────────────────┐                       │
 │ 3. finetune_qat.py      │                       │
 │ depuis le modèle float, │                       │
 │ 5 epochs AVEC arrondi   │                       │
 │ (une fois par nombre    │                       │
 │ de bits) + témoin       │                       │
 │ floatft                 │                       │
 └───────────┬─────────────┘                       │
             │ _qat8/4/2/1.pt, _floatft.pt         │
             ▼                                     │
 ┌─────────────────────────┐                       │
 │ 4. evaluate.py          │◄──────────────────────┤
 │ PSNR de chaque méthode, │                       │
 │ moyenne ± écart-type    │                       │
 │ sur 3 graines (pas      │                       │
 │ d'entraînement)         │                       │
 └───────────┬─────────────┘                       │
             │ tableaux CSV, graphiques            │
             ▼                                     │
 ┌─────────────────────────┐                       │
 │ 5. filesize.py          │◄──────────────────────┘
 │ écrit le latent dans de │
 │ vrais fichiers .bin,    │
 │ les relit, reconstruit  │
 └───────────┬─────────────┘
             ▼
   6. compare.py      : comparaison conv / ViT à bpp égal
   7. latent.py       : figures du latent et des intervalles de calibration

 Code commun : common.py, models/quantize.py, models/conv.py, models/vit.py
```

`run_all.sh` exécute les 7 étapes ci-dessus l'une après l'autre.

**Règles d'utilisation des données :**
- `train_x` : pour l'entraînement.
- `val_x` : uniquement pour suivre l'entraînement.
- Les 5 000 premières images de `train_x` : pour la calibration.
- `test_x` : utilisé **uniquement** pour l'évaluation (étapes 4, 5 et 7). Aucune étape d'entraînement ne voit l'ensemble de test.

---

## 5. Les fichiers

### 5.1 Code

Le code de la phase 3 est dans le dossier `phase3/` ; `models/`, `data/` et `results/` sont à la racine du dépôt, partagés avec les autres phases.

| Fichier | Rôle |
|---|---|
| `models/quantize.py` | fonction d'arrondi `quantize(z, bits, z_min, z_max)` ; `to_bytes` / `from_bytes` pour écrire et lire le latent bit à bit ; `to_indices` (préparé pour la phase 4) |
| `models/conv.py`, `models/vit.py` | les deux autoencodeurs (convolutif et Vision Transformer). Seul ajout : `set_range()` pour recevoir l'intervalle de calibration ; architecture inchangée |
| `common.py` | code partagé : constantes, chargement des données, boucle d'entraînement, PSNR, noms de fichiers |
| `train_float.py` | étape 1 |
| `calibrate.py` | étape 2 |
| `finetune_qat.py` | étape 3 |
| `evaluate.py` | étape 4 |
| `filesize.py` | étape 5 |
| `compare.py` (à la racine du dépôt) | comparaison conv / ViT |
| `latent.py` (à la racine du dépôt) | figures du latent et histogrammes |
| `run_all.sh` | exécute tout dans l'ordre |
| `tests/check_compat.py` (dans `phase3/`) | vérifie que le nouveau code donne exactement les mêmes résultats que l'ancien |

### 5.2 Entrées et sorties de chaque étape

Les noms de fichiers suivent le modèle `<arch>_c<c>_s<seed>_<type>`, par exemple `vit_c12_s0_float.pt`.

| Étape | Lit | Écrit |
|---|---|---|
| 1. `train_float.py` | train_x, val_x | `models/*_float.pt`, `logs/*_float.csv`, `logs/val_curve_<arch>.png` |
| 2. `calibrate.py` | `*_float.pt`, 5 000 images d'entraînement | `models/*_calib.pt` |
| 3. `finetune_qat.py` | `*_float.pt`, `*_calib.pt`, train_x, val_x | `models/*_qat<bits>.pt`, `models/*_floatft.pt`, `logs/*_qat<bits>.csv`, `logs/*_floatft.csv` |
| 4. `evaluate.py` | tous les fichiers `.pt` ci-dessus, test_x | `eval/eval_raw_<arch>.csv`, `eval/eval_summary_<arch>.csv`, `eval/rd_<arch>.png`, `eval/rd_best.png`, `eval/recon_<arch>_c12_s0.png` |
| 5. `filesize.py` | `*_float.pt` ou `*_qat<bits>.pt`, `*_calib.pt`, 100 images de test | `filesize/filesize_<arch>_<method>.csv` (+ les fichiers `.bin`) |
| 6. `compare.py` | `eval/eval_summary_<arch>.csv` | `eval/rd_compare.png` |
| 7. `latent.py` | `*_float.pt`, `*_calib.pt` | `latent/<arch>_c<c>_s0.png`, `latent/<arch>_c<c>_s0_hist.png` |

Tous ces chemins sont dans `results/v2/`.

---

## 6. Configuration de l'expérience

| | Valeur |
|---|---|
| Données | CIFAR-10 : 45 000 images d'entraînement, 5 000 de validation (fin de l'ensemble d'entraînement d'origine), 10 000 de test |
| Architectures | conv, ViT |
| Nombre de canaux latents C | 3, 6, 12, 24 |
| Graines | 0, 1, 2 |
| Nombre de bits | 32, 16, 8, 4, 2, 1 |
| Perte | MSE |
| Entraînement float | 40 epochs, batch 64, Adam, learning rate 1e-3 décroissant jusqu'à 0 (cosinus) |
| Affinage QAT / témoin | 5 epochs, batch 64, Adam, learning rate 1e-4 constant |
| Calibration | 5 000 premières images d'entraînement, quantiles 0,1 % et 99,9 % |
| Évaluation | PSNR sur tout l'ensemble de test, moyenne ± écart-type sur 3 graines |

Nombre de modèles : 2 architectures × 4 C × 3 graines = **24 modèles float**. Chaque modèle float donne en plus 4 modèles QAT (8, 4, 2, 1 bits) et 1 modèle témoin, soit **144 modèles** au total. Tous les modèles utilisent les mêmes hyperparamètres ; seuls l'architecture, C et la graine changent.

**Pourquoi un learning rate décroissant (cosinus) ?** Lors d'un premier essai (30 epochs, learning rate constant), 12 modèles float sur 24 n'avaient pas convergé : le PSNR de validation augmentait encore à la fin, et le ViT oscillait fortement. Dans ce cas, 5 epochs d'entraînement en plus suffisaient à augmenter le PSNR, et ce gain se mélangeait à la comparaison QAT / PTQ. Un learning rate décroissant stabilise le modèle en fin d'entraînement.

---

## 7. Vérifications de fiabilité

| Vérification | Méthode | But |
|---|---|---|
| Compatibilité ascendante | `tests/check_compat.py` : compare le nouveau code à l'ancien (récupéré depuis git) | garantir que `grid.py` et `autoencoder.py` donnent **exactement** les mêmes résultats qu'avant |
| Vrais fichiers | `filesize.py` : écrit le latent en `.bin`, le relit, vérifie qu'il est identique à l'arrondi en mémoire | garantir que le PSNR mesuré est celui de l'image reconstruite **uniquement à partir du fichier** |
| Convergence | courbes de validation (`val_curve_<arch>.png`) + avertissement automatique | le modèle float a fini d'apprendre avant la comparaison |
| Témoin | `floatft` contre `float32` | séparer l'effet de « l'entraînement en plus » de celui de l'arrondi |
| Plusieurs graines | 3 graines, moyenne ± écart-type | vérifier que l'écart dépasse le hasard de l'entraînement |

Résultat de `tests/check_compat.py` : **toutes les vérifications passent**. Sans intervalle de calibration, la fonction d'arrondi, les fichiers binaires et les sorties des modèles sont identiques bit à bit à l'ancien code, et les anciens fichiers de modèle se chargent toujours.

---

## 8. Exécution et lecture des résultats

### 8.1 Exécution

```
source .venv/bin/activate
python phase3/tests/check_compat.py
mkdir -p results/v2/logs
nohup bash phase3/run_all.sh > results/v2/logs/run_all.log 2>&1 &
tail -f results/v2/logs/run_all.log        # suivre l'avancement
```

Les commandes se lancent depuis la racine du dépôt. Chaque script peut aussi être lancé seul, voir `python phase3/<script>.py --help`.

### 8.2 Quel fichier regarder pour quelle question

Tous les chemins sont dans `results/v2/`.

| Question | Fichier à regarder |
|---|---|
| Les modèles float ont-ils convergé ? | `logs/val_curve_conv.png`, `logs/val_curve_vit.png` (les courbes doivent être plates à la fin) ; `grep WARNING logs/run_all.log` |
| Quel est l'intervalle réel de chaque canal latent ? | tableau affiché par `calibrate.py` dans `logs/run_all.log` ; `latent/<arch>_c<c>_s0_hist.png` |
| Combien l'affinage QAT apporte-t-il sur la validation ? | `logs/<arch>_c<c>_s<seed>_qat<bits>.csv` (la ligne epoch 0 = avant affinage) |
| La calibration aide-t-elle le PTQ ? | `ptq_naive` contre `ptq_calib` dans `eval/eval_summary_<arch>.csv` |
| Le QAT fait-il mieux que le PTQ ? | `qat` contre `ptq_calib` dans `eval/eval_summary_<arch>.csv` ; colonne `qat - ptq_calib` du tableau final de `logs/run_all.log` |
| L'entraînement en plus augmente-t-il le PSNR à lui seul ? | `floatft` contre `float32` dans `eval/eval_summary_<arch>.csv` |
| L'écart dépasse-t-il le hasard entre graines ? | colonne `psnr_std` de `eval/eval_summary_<arch>.csv` |
| PSNR en fonction du bpp, vue d'ensemble | `eval/rd_conv.png`, `eval/rd_vit.png` |
| Quelle configuration est la meilleure à chaque bpp ? conv ou ViT ? | `eval/rd_best.png`, `eval/rd_compare.png` ; tableau « best curve » de `logs/run_all.log` |
| À quoi ressemblent les images reconstruites ? | `eval/recon_conv_c12_s0.png`, `eval/recon_vit_c12_s0.png` |
| Quelle est la taille réelle des fichiers ? | `filesize/filesize_<arch>_ptq_calib.csv`, `filesize/filesize_<arch>_qat.csv` |
| À quoi ressemble le latent ? | `latent/<arch>_c<c>_s0.png` |
| Chiffres par graine | `eval/eval_raw_<arch>.csv` |

---

## 9. Résultats

Durée de l'exécution complète (GPU RTX 3050 portable) : entraînement float 3 h 25, calibration 29 s, affinage QAT + témoin 2 h 32, évaluation 2 min, taille de fichier + figures 3 min.

### 9.1 Convergence des modèles float

Figures : [`results/v2/logs/val_curve_conv.png`](../results/v2/logs/val_curve_conv.png), [`results/v2/logs/val_curve_vit.png`](../results/v2/logs/val_curve_vit.png)

![PSNR de validation par epoch, conv](../results/v2/logs/val_curve_conv.png)

![PSNR de validation par epoch, ViT](../results/v2/logs/val_curve_vit.png)

- **Aucun avertissement de non-convergence** (0 sur 24 modèles, contre 12 sur 24 lors du premier essai à 30 epochs et learning rate constant).
- Toutes les courbes de validation sont plates sur les 5 à 10 dernières epochs. Les oscillations du ViT disparaissent quand le learning rate diminue (après l'epoch 25 environ).
- Le ViT C = 24 est le seul modèle où les graines restent nettement séparées à la fin (39,4 / 40,2 / 38,8 dB en validation), d'où l'écart-type de 0,7 dB sur le test.

Remarque : avec un learning rate qui tend vers 0, la courbe devient plate par construction. La vraie preuve de convergence est le témoin `floatft` (section 9.4).

### 9.2 Intervalles de calibration

Figures : `results/v2/latent/<arch>_c<c>_s0_hist.png`, par exemple [`results/v2/latent/vit_c12_s0_hist.png`](../results/v2/latent/vit_c12_s0_hist.png)

![Histogrammes du latent, conv C = 3, avec l'intervalle de calibration](../results/v2/latent/conv_c3_s0_hist.png)

![Histogrammes du latent, conv C = 6, avec l'intervalle de calibration](../results/v2/latent/conv_c6_s0_hist.png)

![Histogrammes du latent, conv C = 12, avec l'intervalle de calibration](../results/v2/latent/conv_c12_s0_hist.png)

![Histogrammes du latent, conv C = 24, avec l'intervalle de calibration](../results/v2/latent/conv_c24_s0_hist.png)

![Histogrammes du latent, ViT C = 3, avec l'intervalle de calibration](../results/v2/latent/vit_c3_s0_hist.png)

![Histogrammes du latent, ViT C = 6, avec l'intervalle de calibration](../results/v2/latent/vit_c6_s0_hist.png)

![Histogrammes du latent, ViT C = 12, avec l'intervalle de calibration](../results/v2/latent/vit_c12_s0_hist.png)

![Histogrammes du latent, ViT C = 24, avec l'intervalle de calibration](../results/v2/latent/vit_c24_s0_hist.png)

Largeur moyenne de l'intervalle `z_max − z_min` (moyenne sur les canaux et les 3 graines ; l'intervalle [0, 1] a une largeur de 1) :

| | C = 3 | C = 6 | C = 12 | C = 24 |
|---|---|---|---|---|
| conv | 0,60 | 0,61 | 0,59 | 0,62 |
| ViT | 0,78 | 0,67 | 0,62 | 0,40 |

- Les valeurs latentes n'utilisent qu'une partie de [0, 1] : environ 60 % pour le conv, de 40 % à 78 % pour le ViT.
- Les histogrammes ont une forme en cloche : la plupart des valeurs sont au centre, les bornes `z_min` et `z_max` (quantiles 0,1 % et 99,9 %) sont dans les queues de la distribution.
- Le ViT C = 24 a les intervalles les plus étroits (0,40 en moyenne, le canal le plus étroit fait 0,30).

### 9.3 PSNR sur l'ensemble de test (dB, moyenne ± écart-type sur 3 graines)

Fichiers : [`results/v2/eval/eval_summary_conv.csv`](../results/v2/eval/eval_summary_conv.csv), [`results/v2/eval/eval_summary_vit.csv`](../results/v2/eval/eval_summary_vit.csv) (moyennes), `eval_raw_<arch>.csv` (chaque graine).

La colonne « sans arrondi » contient float32 (32 bits) et float16 (16 bits). En gras : écart QAT − PTQ supérieur à 1 dB en valeur absolue.

**conv**

| C | bits | bpp | sans arrondi | ptq_naive | ptq_calib | qat | ptq_calib − ptq_naive | qat − ptq_calib |
|---|---|---|---|---|---|---|---|---|
| **3** | 32 | 6 | 22,91 ± 0,21 | | | | | |
| | 16 | 3 | 22,91 ± 0,21 | | | | | |
| | 8 | 1,5 | | 22,91 ± 0,21 | 22,91 ± 0,21 | 22,91 ± 0,21 | −0,01 | +0,01 |
| | 4 | 0,75 | | 22,08 ± 0,15 | 22,60 ± 0,16 | 22,63 ± 0,19 | +0,51 | +0,04 |
| | 2 | 0,375 | | 14,84 ± 0,17 | 18,20 ± 0,49 | 20,54 ± 0,12 | +3,36 | **+2,34** |
| | 1 | 0,188 | | 10,26 ± 0,30 | 12,01 ± 0,40 | 17,56 ± 0,21 | +1,75 | **+5,55** |
| **6** | 32 | 12 | 25,63 ± 0,21 | | | | | |
| | 16 | 6 | 25,63 ± 0,21 | | | | | |
| | 8 | 3 | | 25,62 ± 0,20 | 25,60 ± 0,20 | 25,64 ± 0,21 | −0,02 | +0,03 |
| | 4 | 1,5 | | 24,45 ± 0,08 | 25,15 ± 0,16 | 25,19 ± 0,16 | +0,69 | +0,05 |
| | 2 | 0,75 | | 16,10 ± 0,31 | 19,49 ± 0,25 | 22,36 ± 0,07 | +3,39 | **+2,87** |
| | 1 | 0,375 | | 11,12 ± 0,29 | 12,77 ± 0,29 | 18,82 ± 0,36 | +1,65 | **+6,05** |
| **12** | 32 | 24 | 29,14 ± 0,56 | | | | | |
| | 16 | 12 | 29,14 ± 0,56 | | | | | |
| | 8 | 6 | | 29,13 ± 0,56 | 29,10 ± 0,56 | 29,17 ± 0,54 | −0,03 | +0,07 |
| | 4 | 3 | | 27,21 ± 0,43 | 28,34 ± 0,48 | 28,43 ± 0,47 | +1,13 | +0,09 |
| | 2 | 1,5 | | 17,32 ± 0,35 | 21,19 ± 0,21 | 24,46 ± 0,23 | +3,87 | **+3,27** |
| | 1 | 0,75 | | 11,38 ± 0,24 | 13,30 ± 0,44 | 20,12 ± 0,40 | +1,92 | **+6,82** |
| **24** | 32 | 48 | 31,66 ± 0,07 | | | | | |
| | 16 | 24 | 31,66 ± 0,07 | | | | | |
| | 8 | 12 | | 31,65 ± 0,07 | 31,60 ± 0,07 | 31,70 ± 0,13 | −0,05 | +0,09 |
| | 4 | 6 | | 29,60 ± 0,08 | 30,72 ± 0,05 | 30,86 ± 0,03 | +1,12 | +0,14 |
| | 2 | 3 | | 18,66 ± 0,77 | 22,93 ± 0,05 | 26,12 ± 0,12 | +4,28 | **+3,19** |
| | 1 | 1,5 | | 11,32 ± 1,00 | 13,66 ± 0,43 | 22,01 ± 0,63 | +2,34 | **+8,36** |

**ViT**

| C | bits | bpp | sans arrondi | ptq_naive | ptq_calib | qat | ptq_calib − ptq_naive | qat − ptq_calib |
|---|---|---|---|---|---|---|---|---|
| **3** | 32 | 6 | 25,05 ± 0,05 | | | | | |
| | 16 | 3 | 25,05 ± 0,05 | | | | | |
| | 8 | 1,5 | | 25,05 ± 0,05 | 25,04 ± 0,05 | 25,00 ± 0,02 | −0,00 | −0,04 |
| | 4 | 0,75 | | 22,78 ± 0,17 | 23,49 ± 0,20 | 24,40 ± 0,06 | +0,72 | +0,90 |
| | 2 | 0,375 | | 13,59 ± 0,32 | 14,68 ± 0,08 | 21,57 ± 0,10 | +1,10 | **+6,89** |
| | 1 | 0,188 | | 10,38 ± 0,31 | 10,29 ± 0,13 | 17,92 ± 0,21 | −0,09 | **+7,64** |
| **6** | 32 | 12 | 28,35 ± 0,05 | | | | | |
| | 16 | 6 | 28,35 ± 0,05 | | | | | |
| | 8 | 3 | | 28,34 ± 0,05 | 28,33 ± 0,05 | 28,34 ± 0,04 | −0,01 | +0,01 |
| | 4 | 1,5 | | 25,29 ± 0,34 | 26,66 ± 0,10 | 27,52 ± 0,06 | +1,37 | +0,87 |
| | 2 | 0,75 | | 14,50 ± 0,30 | 17,36 ± 0,34 | 24,21 ± 0,05 | +2,87 | **+6,85** |
| | 1 | 0,375 | | 11,77 ± 0,28 | 11,65 ± 0,27 | 20,46 ± 0,10 | −0,12 | **+8,81** |
| **12** | 32 | 24 | 32,23 ± 0,01 | | | | | |
| | 16 | 12 | 32,23 ± 0,01 | | | | | |
| | 8 | 6 | | 32,20 ± 0,01 | 32,18 ± 0,01 | 32,19 ± 0,01 | −0,02 | +0,01 |
| | 4 | 3 | | 27,66 ± 0,13 | 29,82 ± 0,03 | 30,87 ± 0,06 | +2,16 | **+1,04** |
| | 2 | 1,5 | | 15,03 ± 0,24 | 19,14 ± 0,06 | 26,53 ± 0,02 | +4,11 | **+7,39** |
| | 1 | 0,75 | | 12,20 ± 0,43 | 12,46 ± 0,04 | 22,45 ± 0,05 | +0,25 | **+10,00** |
| **24** | 32 | 48 | 39,36 ± 0,70 | | | | | |
| | 16 | 24 | 39,36 ± 0,69 | | | | | |
| | 8 | 12 | | 39,08 ± 0,60 | 39,11 ± 0,63 | 35,52 ± 0,74 | +0,03 | **−3,59** |
| | 4 | 6 | | 26,50 ± 0,73 | 33,17 ± 0,03 | 32,82 ± 0,90 | +6,66 | −0,34 |
| | 2 | 3 | | 14,62 ± 0,51 | 20,56 ± 0,21 | 28,22 ± 0,22 | +5,94 | **+7,66** |
| | 1 | 1,5 | | 13,26 ± 0,21 | 14,81 ± 0,48 | 24,43 ± 0,06 | +1,55 | **+9,61** |

Comparaison graine par graine (même modèle float, même graine, même nombre de bits) : pour le **conv**, `qat` ≥ `ptq_calib` dans **les 48 cas**. Pour le **ViT**, `qat` < `ptq_calib` dans 7 cas sur 48 : 4 au ViT C = 24 à 8 et 4 bits (de −1,4 à −5,0 dB) et 3 cas négligeables à 8 bits (C = 3 et 6, au plus −0,11 dB).

Jusqu'à 8 bits, la quantification ne coûte presque rien : float16 = float32, et 8 bits perd seulement 0,01 à 0,05 dB pour une taille divisée par 4. La calibration améliore le PTQ de +0,5 à +2,2 dB à 4 bits (+6,7 dB pour le ViT C = 24) et de +1,1 à +4,3 dB à 2 bits, mais n'apporte rien à 8 bits. Le QAT n'a aucun effet à 8 bits, apporte environ +1 dB à 4 bits pour le ViT, puis +2 à +8 dB à 2 bits et +5 à +10 dB à 1 bit, pour un écart-type entre graines de 0,05 à 0,5 dB. À débit égal, 4 bits est le meilleur compromis, et la configuration retenue est le ViT C = 12 en QAT 4 bits : 3 bpp, 30,87 dB, compression × 8.

### 9.4 Témoin : `floatft` contre `float32`

`floatft` = modèle float + 5 epochs d'entraînement supplémentaires **sans** arrondi (même learning rate que le QAT). La dernière colonne rappelle le même écart lors du premier essai (30 epochs, learning rate constant, résultats dans `results/v2_30ep/`).

| arch | C | float32 | floatft | floatft − float32 | (1er essai : 30 epochs, lr constant) |
|---|---|---|---|---|---|
| conv | 3 | 22,91 ± 0,21 | 22,92 ± 0,21 | +0,00 | +0,03 |
| conv | 6 | 25,63 ± 0,21 | 25,66 ± 0,22 | +0,03 | +0,09 |
| conv | 12 | 29,14 ± 0,56 | 29,21 ± 0,55 | +0,06 | +0,22 |
| conv | 24 | 31,66 ± 0,07 | 31,75 ± 0,14 | +0,09 | +0,42 |
| ViT | 3 | 25,05 ± 0,05 | 25,04 ± 0,08 | −0,01 | +0,46 |
| ViT | 6 | 28,35 ± 0,05 | 28,34 ± 0,06 | −0,01 | +0,47 |
| ViT | 12 | 32,23 ± 0,01 | 32,23 ± 0,02 | −0,00 | +0,32 |
| ViT | 24 | 39,36 ± 0,70 | 39,33 ± 0,66 | −0,03 | +1,59 |

- ViT : l'entraînement en plus n'apporte plus rien (écart entre −0,03 et 0,00 dB) : les modèles ont convergé.
- conv : il reste un petit gain de +0,03 à +0,09 dB pour C = 6 à 24. C'est faible, mais du même ordre que l'écart QAT − PTQ à 8 bits.
- Lors du premier essai, cet écart atteignait +0,46 dB (ViT C = 3) et +1,59 dB (ViT C = 24) : c'est ce qui a motivé le learning rate décroissant.

### 9.5 Courbes PSNR en fonction du bpp

Figures :
- [`results/v2/eval/rd_conv.png`](../results/v2/eval/rd_conv.png), [`results/v2/eval/rd_vit.png`](../results/v2/eval/rd_vit.png) : toutes les méthodes, une couleur par C.
- [`results/v2/eval/rd_best.png`](../results/v2/eval/rd_best.png), [`results/v2/eval/rd_compare.png`](../results/v2/eval/rd_compare.png) : meilleure courbe de chaque architecture.

![PSNR en fonction du bpp, conv](../results/v2/eval/rd_conv.png)

![PSNR en fonction du bpp, ViT](../results/v2/eval/rd_vit.png)

![Meilleure courbe de chaque architecture](../results/v2/eval/rd_best.png)

![Comparaison conv / ViT](../results/v2/eval/rd_compare.png)

Meilleur PSNR à chaque débit (toutes méthodes et tous C confondus, moyenne sur 3 graines) :

| bpp | conv | configuration | ViT | configuration |
|---|---|---|---|---|
| 0,19 | 17,56 ± 0,21 | C = 3, qat 1 bit | 17,92 ± 0,21 | C = 3, qat 1 bit |
| 0,375 | 20,54 ± 0,12 | C = 3, qat 2 bits | 21,57 ± 0,10 | C = 3, qat 2 bits |
| 0,75 | 22,63 ± 0,19 | C = 3, qat 4 bits | 24,40 ± 0,06 | C = 3, qat 4 bits |
| 1,5 | 25,19 ± 0,16 | C = 6, qat 4 bits | 27,52 ± 0,06 | C = 6, qat 4 bits |
| 3 | 28,43 ± 0,47 | C = 12, qat 4 bits | 30,87 ± 0,06 | C = 12, qat 4 bits |
| 6 | 30,86 ± 0,03 | C = 24, qat 4 bits | 33,17 ± 0,03 | C = 24, ptq_calib 4 bits |
| 12 | 31,70 ± 0,13 | C = 24, qat 8 bits | 39,11 ± 0,63 | C = 24, ptq_calib 8 bits |
| 24 | | | 39,36 ± 0,69 | C = 24, float16 |

### 9.6 Images reconstruites

Figures : [`results/v2/eval/recon_conv_c12_s0.png`](../results/v2/eval/recon_conv_c12_s0.png), [`results/v2/eval/recon_vit_c12_s0.png`](../results/v2/eval/recon_vit_c12_s0.png) (8 images de test, C = 12, graine 0).

![Images reconstruites, conv C = 12](../results/v2/eval/recon_conv_c12_s0.png)

![Images reconstruites, ViT C = 12](../results/v2/eval/recon_vit_c12_s0.png)

- À 8 et 4 bits, PTQ et QAT sont visuellement très proches de float32.
- À 2 bits, le PTQ produit des blocs de couleurs aberrantes ; le QAT donne une image floue mais fidèle en couleurs et en formes.
- À 1 bit, le PTQ est inexploitable (couleurs saturées, motifs en damier) ; le QAT garde la composition de l'image, avec des blocs 4 × 4 visibles.

Images du latent (pour illustration) : `results/v2/latent/<arch>_c<c>_s0.png`.

![Latent de 8 images de test, conv C = 3](../results/v2/latent/conv_c3_s0.png)

![Latent de 8 images de test, conv C = 6](../results/v2/latent/conv_c6_s0.png)

![Latent de 8 images de test, conv C = 12](../results/v2/latent/conv_c12_s0.png)

![Latent de 8 images de test, conv C = 24](../results/v2/latent/conv_c24_s0.png)

![Latent de 8 images de test, ViT C = 3](../results/v2/latent/vit_c3_s0.png)

![Latent de 8 images de test, ViT C = 6](../results/v2/latent/vit_c6_s0.png)

![Latent de 8 images de test, ViT C = 12](../results/v2/latent/vit_c12_s0.png)

![Latent de 8 images de test, ViT C = 24](../results/v2/latent/vit_c24_s0.png)

### 9.7 Taille réelle des fichiers

Fichiers : `results/v2/filesize/filesize_<arch>_ptq_calib.csv`, `results/v2/filesize/filesize_<arch>_qat.csv` (tous les C). Extrait pour C = 12, graine 0, 100 premières images de test (PSNR calculé uniquement à partir des fichiers `.bin` relus) :

| arch | C | bits | octets / image | bpp (formule) | bpp réel | taux de compression | PSNR ptq_calib | PSNR qat |
|---|---|---|---|---|---|---|---|---|
| conv | 12 | 32 | 3072 | 24 | 24 | 1,0 | 28,40 | 28,40 |
| conv | 12 | 16 | 1536 | 12 | 12 | 2,0 | 28,40 | 28,40 |
| conv | 12 | 8 | 768 | 6 | 6 | 4,0 | 28,37 | 28,45 |
| conv | 12 | 4 | 384 | 3 | 3 | 8,0 | 27,66 | 27,78 |
| conv | 12 | 2 | 192 | 1,5 | 1,5 | 16,0 | 20,99 | 24,28 |
| conv | 12 | 1 | 96 | 0,75 | 0,75 | 32,0 | 13,82 | 20,26 |
| ViT | 12 | 32 | 3072 | 24 | 24 | 1,0 | 31,67 | 31,67 |
| ViT | 12 | 16 | 1536 | 12 | 12 | 2,0 | 31,67 | 31,67 |
| ViT | 12 | 8 | 768 | 6 | 6 | 4,0 | 31,63 | 31,63 |
| ViT | 12 | 4 | 384 | 3 | 3 | 8,0 | 29,55 | 30,50 |
| ViT | 12 | 2 | 192 | 1,5 | 1,5 | 16,0 | 19,19 | 26,33 |
| ViT | 12 | 1 | 96 | 0,75 | 0,75 | 32,0 | 12,52 | 22,36 |

- La taille réelle est **exactement** celle donnée par la formule : `c × 64 × bits / 8` octets par image, sans aucun octet perdu (le format ne contient pas d'en-tête).
- Pour toutes les images, le latent relu depuis le fichier est identique à celui de `evaluate.py` (vérification automatique).
- Le PSNR est un peu différent de la section 9.3 car il est calculé sur 100 images au lieu de 10 000.

---

## 10. Analyse

### 10.1 La calibration aide le PTQ, sauf aux extrêmes

- **À 4 et 2 bits, la calibration est nettement utile** : de +0,5 à +2,2 dB à 4 bits et de +1,1 à +4,3 dB à 2 bits, et jusqu'à +6,7 dB (4 bits) et +5,9 dB (2 bits) pour le ViT C = 24, dont l'intervalle est le plus étroit. Avec l'intervalle [0, 1], une partie des niveaux d'arrondi tombe là où il n'y a aucune valeur (section 9.2).
- **À 8 bits, elle est légèrement défavorable** (−0,01 à −0,05 dB). Le pas d'arrondi est déjà très fin, et couper les 0,2 % de valeurs extrêmes coûte un peu plus que ce que fait gagner un pas plus fin. L'erreur sur le latent le confirme : 1,3 × 10⁻⁶ sur [0, 1] contre 1,9 × 10⁻⁶ avec calibration (conv).
- **À 1 bit, le gain est faible ou nul** (ViT : −0,1 à +0,3 dB pour C ≤ 12). Avec 1 bit, les deux seuls niveaux sont `z_min` et `z_max`, situés dans les queues de la distribution : presque toutes les valeurs en sont loin. Les quantiles 0,1 % / 99,9 % conviennent à 4–8 bits mais sont trop larges pour 1–2 bits.

### 10.2 Le QAT apporte un vrai gain à 4 bits et moins

On compare `qat` à `ptq_calib` (même intervalle, mêmes graines), et on garde en tête le témoin `floatft` (section 9.4) :

| Bits | conv : qat − ptq_calib | ViT : qat − ptq_calib | Lecture |
|---|---|---|---|
| 8 | +0,01 à +0,09 | −0,04 à +0,01 (C ≤ 12) | **aucun effet du QAT** : pour le conv, le gain est égal à celui du témoin `floatft` ; il vient de l'entraînement en plus, pas de l'arrondi |
| 4 | +0,04 à +0,14 | **+0,87 à +1,04** (C ≤ 12) | effet faible pour le conv (proche du témoin), réel pour le ViT |
| 2 | **+2,34 à +3,27** | **+6,85 à +7,66** | effet très net |
| 1 | **+5,55 à +8,36** | **+7,64 à +10,00** | effet très net |

- À 2 et 1 bit, le gain du QAT est **au moins 5 fois plus grand** que l'écart-type entre graines (souvent 0,1 à 0,4 dB) et que l'effet de l'entraînement en plus (≤ 0,09 dB). Le résultat est donc fiable.
- Le gain est plus grand pour le ViT que pour le conv : le ViT est plus sensible à l'arrondi en PTQ (à 2 bits, ptq_calib ViT C = 12 = 19,1 dB contre 21,2 dB pour le conv), et récupère davantage avec le QAT.
- Mécanisme : pendant l'affinage, le décodeur apprend à interpréter des latents arrondis. On le voit aussi dans les journaux d'affinage (`results/v2/logs/*_qat<bits>.csv`) : par exemple ViT C = 24, graine 1, 2 bits passe de 20,3 dB (epoch 0, = PTQ) à 28,0 dB en 5 epochs sur la validation.

### 10.3 Cas anormal : ViT C = 24 à 8 et 4 bits

Le QAT est **moins bon** que le PTQ : −3,59 dB à 8 bits, −0,34 ± 0,90 dB à 4 bits. Ce n'est pas un hasard de graine (les 3 graines sont concernées à 8 bits).

- Dans le journal d'affinage (`results/v2/logs/vit_c24_s1_qat8.csv`), la perte d'entraînement est multipliée par 5 à l'epoch 2 et le PSNR de validation tombe de 39,8 à 30,6 dB. Le témoin `floatft` (même learning rate, sans arrondi) reste stable à 40,1 dB : c'est donc bien l'arrondi qui pose problème.
- Mesure complémentaire (ViT C = 24, graine 1, 2 000 images de test) : la part des valeurs latentes **en dehors de l'intervalle de calibration** passe de 0,2 % (modèle float) à **11 %** après QAT 8 bits, 29 % à 4 bits et 54 % à 2 bits. Ces valeurs sont coupées (clamp) à `z_min` ou `z_max`. Pour comparaison, le ViT C = 12 en QAT 8 bits reste à 0,2 %, et le conv C = 24 à 0,2 %.
- **Explication :** l'intervalle de calibration est fixé pendant l'affinage, et le straight-through estimator laisse passer le gradient comme s'il n'y avait ni arrondi ni coupure. L'encodeur ne « voit » donc pas qu'une valeur sortie de l'intervalle est perdue, et rien ne l'empêche de dériver hors de l'intervalle. Le ViT C = 24, qui a les intervalles les plus étroits (0,40), est le plus exposé.
- Pistes de correction (non testées) : mettre le gradient à zéro hors de l'intervalle (straight-through « coupé »), recalibrer après l'affinage, apprendre `z_min` / `z_max` pendant le QAT, ou réduire le learning rate d'affinage.

### 10.4 Stabilité entre les graines

- L'écart-type est en général de 0,05 à 0,5 dB, bien plus petit que les gains du QAT à 2 et 1 bit et de la calibration à 4 et 2 bits.
- Les cas les plus dispersés sont le conv C = 12 (~0,5 dB, présent dès le modèle float) et le ViT C = 24 (~0,7 dB, idem). Pour les écarts inférieurs à 0,1 dB (8 bits), on ne peut rien conclure.

### 10.5 float16

float16 donne le même PSNR que float32 (écart ≤ 0,01 dB) pour tous les modèles : on divise la taille par 2 sans perte. Mais 8 bits avec calibration fait presque aussi bien pour 2 fois moins cher (de −0,03 à −0,05 dB par rapport à float16, sauf ViT C = 24 : −0,25 dB).

### 10.6 Comment choisir C et le nombre de bits

- À débit égal, il vaut mieux **réduire C que descendre sous 4 bits**. Exemple ViT à 1,5 bpp : C = 6 à 4 bits donne 27,5 dB, C = 12 à 2 bits 26,5 dB, C = 24 à 1 bit 24,4 dB, C = 3 à 8 bits 25,0 dB.
- Les deux meilleures courbes (section 9.5) utilisent **4 bits de 0,75 à 6 bpp**. On ne descend à 2 ou 1 bit que pour les tout petits débits (C = 3 est le plus petit C testé).

### 10.7 conv contre ViT

- Le **ViT est meilleur à tous les débits**. L'écart est faible à très bas débit (+0,4 dB à 0,19 bpp, +1,0 dB à 0,375 bpp) et grandit avec le débit : +2,3 à +2,4 dB de 1,5 à 6 bpp, +7,4 dB à 12 bpp.
- Le conv sature vers 31,7 dB (C = 24), alors que le ViT atteint 39,4 dB. Le conv utilisé est très petit (deux couches de chaque côté) ; cette comparaison porte donc aussi sur la capacité des modèles.

### 10.8 Comparaison avec l'ancienne expérience (`grid.py`)

- L'anomalie de départ a disparu. Pour le ViT C = 12 : float32 = 32,23 dB (contre 26,50 dB avant) et QAT 8 bits = 32,19 dB, c'est-à-dire **inférieur ou égal** à float32, comme attendu.
- Sur l'ensemble des 32 moyennes QAT (2 architectures × 4 C × 4 nombres de bits), aucune ne dépasse le float32 correspondant de plus de 0,04 dB (conv C = 24 à 8 bits), écart couvert par l'effet du témoin.
- Les modèles v2 sont aussi meilleurs en float32 (entraînement plus long avec learning rate décroissant), ce qui confirme que l'ancienne expérience souffrait surtout de modèles insuffisamment entraînés et de la comparaison entre entraînements séparés.

---

## 11. Conclusion

1. **La méthode v2 donne une comparaison fiable** : modèles convergés (témoin `floatft` ≈ `float32`, à moins de 0,1 dB), même règle d'arrondi pour PTQ et QAT, 3 graines. L'incohérence de `grid.py` (QAT meilleur que float32) a disparu.
2. **La calibration par canal** améliore nettement le PTQ à 4 et 2 bits (+0,5 à +6,7 dB selon le modèle) ; elle n'aide pas à 8 bits et peu à 1 bit, car l'intervalle 0,1 % / 99,9 % est trop large pour 1–2 bits.
3. **Le QAT n'est utile qu'à 4 bits et moins** : inutile à 8 bits (le PTQ suffit), gain faible à 4 bits pour le conv et d'environ +1 dB pour le ViT, gain très important à 2 bits (+2 à +8 dB) et à 1 bit (+5 à +10 dB).
4. **Limite du QAT observée** : avec un intervalle fixe et le straight-through estimator, l'encodeur peut dériver hors de l'intervalle (ViT C = 24 : −3,6 dB à 8 bits). Il faut vérifier la part de valeurs coupées après chaque affinage.
5. **4 bits est le meilleur compromis** : à débit égal, réduire C est préférable à descendre sous 4 bits. Le ViT est meilleur que le conv à tous les débits.

### Configuration proposée pour la phase 4

> Proposition à valider en équipe.

- **Méthode :** QAT 4 bits, C = 12 avec intervalle de calibration, ViT.
- **C selon le débit visé :** C = 12 (3 bpp, 30,87 ± 0,06 dB, 384 octets par image, compression × 8) comme configuration principale ; C = 6 (1,5 bpp, 27,52 dB, 192 octets, × 16) si l'on vise un débit plus faible.
- **Fichiers à conserver :** `results/v2/models/vit_c12_s0_qat4.pt` + `results/v2/models/vit_c12_s0_calib.pt` (le modèle n'est décodable qu'avec sa calibration). Les indices entiers sur 4 bits (`to_indices`) seront l'entrée du codage entropique de la phase 4.
- **À éviter :** le QAT pour le ViT C = 24 à 8 et 4 bits (utiliser le PTQ calibré à la place).

---

## 12. Limites

- Uniquement CIFAR-10 (images 32 × 32) ; les résultats peuvent différer sur des images plus grandes.
- Trois graines ne donnent qu'une estimation grossière de l'écart-type.
- Tous les modèles partagent les mêmes hyperparamètres ; rien n'a été ajusté spécifiquement pour chaque architecture.
- La taille de fichier mesurée ici est celle du latent écrit directement, sans codage entropique (c'est l'objet de la phase 4).
- Sur GPU, cuDNN n'est pas forcément entièrement déterministe : une nouvelle exécution peut donner des résultats très légèrement différents.
- L'intervalle de calibration est fixe pendant le QAT ; une version où l'intervalle est recalculé ou appris n'a pas été testée (section 10.3).
- Un seul choix de quantiles (0,1 % / 99,9 %) a été testé ; un intervalle plus étroit serait probablement meilleur à 1 et 2 bits.
- La part de valeurs coupées après QAT n'a été mesurée que pour quelques modèles (graine 1), pas de façon systématique.
