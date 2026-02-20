# BLA Receptor Transcriptomics — O'Leary et al. (2020) Reanalysis

Reanalysis of scRNA-seq data from [O'Leary et al. (2020)](https://doi.org/10.1038/s41593-020-0706-1) (GSE148866) focusing on monoamine receptor expression in BLA neuron subpopulations.

## What this does

Compares expression of serotonin, adrenergic, and dopamine receptors between:
- **Rspo2+** neurons (fear-encoding population)
- **Ppp1r1b+** neurons (extinction-encoding population)

Generates a multi-panel figure with UMAP visualization and receptor expression comparisons.

## Usage

```bash
pip install scanpy pandas numpy matplotlib scipy
python bla_receptor_analysis.py
```

Output goes to `figures/`.

## Data

GEO accession: [GSE148866](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE148866)

- `GSE148866_combinedTables.txt.gz` — expression matrix
- `GSE148866_metadata.txt.gz` — cell metadata

## Key findings

| Receptor | Type | Enriched in | p-value |
|----------|------|-------------|---------|
| Htr5a | 5-HT5A (Gi) | Rspo2+ (fear) | < 0.001 |
| Htr7 | 5-HT7 (Gs) | Ppp1r1b+ (extinction) | 0.013 |
| Adrb2 | beta-2 adrenergic (Gs) | Ppp1r1b+ (extinction) | 0.011 |

See `figures/bla_receptor_stats.csv` for all 21 receptors analyzed.
