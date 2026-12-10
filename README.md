# Détection d'anomalies d'une pompe hydraulique (SKAB)

Mini-projet AML313 · Séries temporelles de capteurs IoT · Master SupNum · Sujet 4

## Objectif
Détecter le plus tôt possible les anomalies d'une pompe à eau, avec peu de fausses alertes.

## Données
SKAB (Skoltech Anomaly Benchmark) : https://github.com/waico/SKAB
- 8 capteurs (vibrations, courant, pression, températures, tension, débit), 1 mesure par seconde.
- `anomaly-free` : fichier sans anomalie, utilisé pour apprendre le « normal ».
- `valve1`, `valve2`, `other` : fichiers avec anomalies étiquetées (`anomaly`, `changepoint`), utilisés uniquement pour évaluer.

## Structure du dépôt
- `data/raw/` : données brutes téléchargées (non versionnées)
- `src/` : code du projet
- `scripts/` : outils annexes (téléchargement des données)
- `results/` : tableaux et figures produits
- `notebooks/` : exploration
- `article/` : brouillons de l'article


```
## Reproduire les résultats
Détail des étapes :

1. Cloner le dépôt
```bash
git clone https://github.com/ahmedelmewloud/skab-anomaly-detection.git
cd skab-anomaly-detection
```

2. Créer l'environnement et installer les dépendances
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. La commande unique

    Tout relancer en une commande (depuis la racine, environnement activé) :
```bash
./scripts/run_all.sh
```

## Vérifications

Depuis la racine, environnement activé.

**1. Graines**
```bash
grep -n "SEED\|random_state\|default_rng" src/*.py
python src/step5B_evaluate.py > /dev/null && md5sum results/step5B_summary.csv
python src/step5B_evaluate.py > /dev/null && md5sum results/step5B_summary.csv   # même empreinte
rm -rf results/* && ./scripts/run_all.sh && git status                          # working tree clean
```

**2. Environnement figé**
```bash
python --version                                                         # Python 3.12.3
pip freeze | diff - requirements.txt && echo "ENVIRONNEMENT IDENTIQUE"
```

**3. Absence de fuite temporelle**
```bash
sed -n 8,12p src/common.py                                    # découpage par fichier : NORMAL / DEV / TEST
grep -n "\.fit" src/*.py                                      # fit sur le normal uniquement
grep -n "for p in DEV\|for p in TEST\|chosen" src/step*.py    # réglage sur DEV, test lit le réglage choisi
sed -n 65,67p src/common.py                                   # persistance : rolling aligné à droite
grep -n "shift\|interpol\|bfill\|center" src/*.py             # shift vers le passé, aucune interpolation
```

Test de causalité (couper la fin d'un fichier ne change pas les alertes avant la coupure) :
```bash
python - <<'EOF'
import sys, numpy as np; sys.path.insert(0, "src")
from common import *
normal, sensors, scaler, pca, cum = fit_normal()
ok = True
for p in TEST:
    d = load(p)
    full = alerts(spe_calibrated(d, sensors, scaler, pca, 300, "centre_echelle"), 9.0, 10)
    for t in (400, 700, len(d) // 2):
        cut = alerts(spe_calibrated(d.iloc[:t], sensors, scaler, pca, 300, "centre_echelle"), 9.0, 10)
        ok &= np.array_equal(cut, full[:t])
print("causal:", ok)   # causal: True
EOF
```

## Code partagé
`src/common.py` regroupe ce qui est commun aux étapes 2 à 5 : chemins et découpage dev/test, chargement des fichiers, apprentissage du normal (normalisation + ACP à 90 % de variance), scores T²/SPE, recalibrage par fichier, alertes avec persistance, comptage par événement, règle de choix (rappel ≥ 0,9 et ≤ 2 fausses alertes/h) et détecteur aléatoire.

## Points d'attention
- La persistance `k` est comptée en lignes, pas en secondes : avec ≈ 5 % de secondes manquantes, `k = 10` correspond en pratique à un peu plus de 10 s.
- Aucun réglage ne respecte la règle sur le dev-set, ni en A ni en B : les réglages retenus sont des replis (colonne `regle_respectee`).
