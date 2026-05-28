# async_fl_bench

Benchmark modulaire pour l'apprentissage fédéré décentralisé asynchrone.

## Architecture

```
async_fl_bench/
├── run.py                          # Point d'entrée CLI
├── configs/
│   ├── default.yaml                # Config de base
│   └── cifar100.yaml               # Exemple override
└── src/afl/
    ├── aggregation/strategies.py   # 9 méthodes d'agrégation
    ├── data/
    │   ├── datasets.py             # synthetic, mnist, cifar10/100, femnist, celeba
    │   └── partitioning.py        # IID et Dirichlet non-IID
    ├── gossip/sampler.py           # Thread background (vraiment async)
    ├── models/architectures.py    # MLP, CNN, GN-LeNet, ResNet-8, MobileLite
    ├── simulation/
    │   ├── events.py              # Types d'événements DES
    │   ├── node.py                # État d'un nœud (sans thread)
    │   └── simulator.py           # Boucle DES principale
    └── metrics/tracker.py         # Agrégation et sauvegarde
```

## Principe de simulation

### Exécution séquentielle avec gossip asynchrone

Le simulateur utilise une **simulation par événements discrets (DES)** :

- Un tas (`heapq`) contient les prochains événements `(temps, nœud, action)`
- À chaque itération, l'événement le plus tôt est traité, puis le suivant planifié
- L'hétérogénéité est modélisée par des intervalles différents : nœud rapide (speed=5) planifie 5× plus souvent qu'un nœud lent (speed=1)
- **Déterministe** : résultats reproductibles à seed fixé

Le `GossipSampler` de chaque nœud tourne dans un **thread background indépendant** et met à jour la vue gossip en wall-clock time réel. C'est la seule source d'asynchronisme véritable — quand un nœud choisit un pair, il consulte une vue qui peut avoir changé depuis son dernier événement.

### Comparaison avec v3 (multi-thread)

| | v3 (threads) | Ce projet (DES) |
|---|---|---|
| Exécution | N threads parallèles | Séquentielle, 1 thread |
| Reproductibilité | ✗ (OS scheduler) | ✓ (sauf gossip) |
| Gossip | Async ✓ | Async ✓ (thread background) |
| Modélisation async | Implicite (scheduling OS) | Explicite (temps simulé) |
| Performance CPU | Limitée par GIL | Meilleure (1 thread) |

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
# Expérience unique
python run.py

# Config personnalisée
python run.py --config configs/default.yaml \
    --set data.name=cifar10 \
    --set simulation.n_rounds=100 \
    --set aggregation.strategy=spga

# Toutes les stratégies
python run.py --all-strategies

# Sélection de stratégies
python run.py --strategies spga progressive simple

# Deux expériences en parallèle (deux processus indépendants)
python run.py --parallel \
    "configs/default.yaml:data.non_iid=true:output.results_dir=results/noniid" \
    "configs/default.yaml:data.non_iid=false:output.results_dir=results/iid"

python run.py --set output.results_dir=results/nb_10/async/mnist/with_dataset_size

python run.py --config configs/cifar100.yaml --set output.results_dir=results/nb_50/async/cifar100/with_dataset_size
```

## Comportement quasi-synchrone

Pour simuler un comportement proche du synchrone :
```yaml
simulation:
  min_speed: 1.0
  max_speed: 1.0   # tous les nœuds à la même vitesse
```

## Stratégies disponibles

| Nom | Description |
|---|---|
| `simple` | Moyenne pondérée par dataset (FedAvg-style) |
| `gossip` | Push-Pull Gossip (D-PSGD, Lian 2017) |
| `fedavg` | Async-FedAvg, décroissance linéaire w(τ)=1/(1+τ) |
| `staleness_exp` | Décroissance exponentielle w(τ)=λ^τ |
| `poly` | Poly-Staleness w(τ)=1/(1+τ)^β (FedBuff, β=0.5) |
| `adpsgd` | AD-PSGD Metropolis-Hastings (Lian 2018) |
| `d2` | D² avec correcteur de variance (Tang 2018) |
| `progressive` | Online Mean staleness-aware (méthode originale) |
| `spga` | Size-Polynomial Gossip Aggregation (méthode originale) |

## Datasets

| Nom | Téléchargement | Classes |
|---|---|---|
| `synthetic` | Automatique (sklearn) | 4 |
| `mnist` | Automatique | 10 |
| `cifar10` | Automatique | 10 |
| `cifar100` | Automatique | 100 |
| `femnist` | Automatique (EMNIST proxy) | 26 |
| `celeba` | Manuel requis | 2 (binaire) |
