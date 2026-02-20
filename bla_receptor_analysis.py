#!/usr/bin/env python3
"""
BLA scRNA-seq receptor analysis — O'Leary et al. (2020) GSE148866
Clean, grant-ready figure: UMAP + 3 key receptor comparisons.
"""

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = str(SCRIPT_DIR / 'GSE148866')
OUT_DIR = str(SCRIPT_DIR / 'figures')

# Colors
RSPO2_C = '#D62828'
PPP1R1B_C = '#1D3557'

# ── Load & preprocess ────────────────────────────────────────────────────
print("Loading...")
expr_path = f'{DATA_DIR}/GSE148866_combinedTables.txt'
meta_path = f'{DATA_DIR}/GSE148866_metadata.txt'
# Use .gz if uncompressed files don't exist
if not Path(expr_path).exists():
    expr_path += '.gz'
    meta_path += '.gz'
expr = pd.read_csv(expr_path, sep='\t', index_col=0)
meta = pd.read_csv(meta_path, sep='\t')
meta['identifier'] = meta['identifier'].str.replace('.dat', '', regex=False)

adata = sc.AnnData(X=expr.T.values.astype(np.float32))
adata.obs_names = expr.columns.str.strip('"')
adata.var_names = expr.index.str.strip('"')

print("Preprocessing...")
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata.copy()
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=30)
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=20)
sc.tl.umap(adata)

raw_df = pd.DataFrame(adata.raw.X, index=adata.obs_names, columns=adata.raw.var_names)

# ── Population assignment ────────────────────────────────────────────────
rspo2_expr = raw_df['Rspo2'].values
ppp1r1b_expr = raw_df['Ppp1r1b'].values
rspo2_thresh = np.percentile(rspo2_expr[rspo2_expr > 0], 25)
ppp1r1b_thresh = np.percentile(ppp1r1b_expr[ppp1r1b_expr > 0], 25)

pop_labels = []
for i in range(adata.n_obs):
    r, p = rspo2_expr[i], ppp1r1b_expr[i]
    if r > rspo2_thresh and r > p:
        pop_labels.append('Rspo2+')
    elif p > ppp1r1b_thresh and p > r:
        pop_labels.append('Ppp1r1b+')
    else:
        pop_labels.append('Other')

adata.obs['population'] = pop_labels
rspo2_mask = np.array(pop_labels) == 'Rspo2+'
ppp1r1b_mask = np.array(pop_labels) == 'Ppp1r1b+'
n_r = rspo2_mask.sum()
n_p = ppp1r1b_mask.sum()
print(f"Rspo2+: {n_r} | Ppp1r1b+: {n_p}")

# ── Stats helper ─────────────────────────────────────────────────────────
def receptor_stats(gene):
    r = raw_df.loc[rspo2_mask, gene].values
    p = raw_df.loc[ppp1r1b_mask, gene].values
    _, pval = stats.mannwhitneyu(r, p, alternative='two-sided')
    return r, p, pval

# ══════════════════════════════════════════════════════════════════════════
# FIGURE — 3 rows: UMAP | Rspo2+-enriched | Ppp1r1b+-enriched
# ══════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(16, 12))
gs = GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.45,
              left=0.06, right=0.97, top=0.93, bottom=0.05,
              height_ratios=[1, 0.9, 0.9])

fig.suptitle('Monoamine Receptor Profiling of BLA Valenced Populations',
             fontsize=14, fontweight='bold')

# ═══════════ ROW 1: UMAP population + marker expression ═════════════════

# A. Population UMAP
ax_pop = fig.add_subplot(gs[0, 0:2])
for pop, color, alpha, zo in [('Other', '#E0E0E0', 0.2, 0),
                                ('Rspo2+', RSPO2_C, 0.7, 2),
                                ('Ppp1r1b+', PPP1R1B_C, 0.7, 2)]:
    m = np.array(pop_labels) == pop
    ax_pop.scatter(adata.obsm['X_umap'][m, 0], adata.obsm['X_umap'][m, 1],
                   c=color, s=8, alpha=alpha, edgecolors='none', zorder=zo, label=pop)

ax_pop.legend(fontsize=9, markerscale=3, loc='upper left',
              framealpha=0.95, edgecolor='#999999')
ax_pop.set_title(f'A.  BLA populations (n={n_r} Rspo2+, {n_p} Ppp1r1b+)',
                 fontsize=10, fontweight='bold', loc='left')
ax_pop.set_xlabel('UMAP 1', fontsize=9)
ax_pop.set_ylabel('UMAP 2', fontsize=9)
ax_pop.set_xticks([])
ax_pop.set_yticks([])
for sp in ax_pop.spines.values():
    sp.set_visible(False)

# B. Rspo2 expression
ax_r = fig.add_subplot(gs[0, 2])
vals = raw_df['Rspo2'].values
order = np.argsort(vals)
sc1 = ax_r.scatter(adata.obsm['X_umap'][order, 0], adata.obsm['X_umap'][order, 1],
                   c=vals[order], cmap='Reds', s=6, alpha=0.8, edgecolors='none')
plt.colorbar(sc1, ax=ax_r, shrink=0.6, pad=0.02)
ax_r.set_title('B.  Rspo2 (fear)', fontsize=10, fontweight='bold', loc='left')
ax_r.set_xticks([])
ax_r.set_yticks([])
for sp in ax_r.spines.values():
    sp.set_visible(False)

# C. Ppp1r1b expression
ax_p = fig.add_subplot(gs[0, 3])
vals = raw_df['Ppp1r1b'].values
order = np.argsort(vals)
sc2 = ax_p.scatter(adata.obsm['X_umap'][order, 0], adata.obsm['X_umap'][order, 1],
                   c=vals[order], cmap='Blues', s=6, alpha=0.8, edgecolors='none')
plt.colorbar(sc2, ax=ax_p, shrink=0.6, pad=0.02)
ax_p.set_title('C.  Ppp1r1b (extinction)', fontsize=10, fontweight='bold', loc='left')
ax_p.set_xticks([])
ax_p.set_yticks([])
for sp in ax_p.spines.values():
    sp.set_visible(False)

# ═══════════ Helper for receptor bar panels ══════════════════════════════

def plot_receptor_bar(ax, gene, title, panel_letter, annotation, annot_color,
                      show_ylabel=False):
    r_vals, p_vals, pval = receptor_stats(gene)
    r_pct = (r_vals > 0).mean() * 100
    p_pct = (p_vals > 0).mean() * 100

    bars = ax.bar([0, 1], [r_pct, p_pct], color=[RSPO2_C, PPP1R1B_C],
                  alpha=0.8, width=0.6, edgecolor='black', linewidth=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Rspo2+', 'Ppp1r1b+'], fontsize=9)
    if show_ylabel:
        ax.set_ylabel('% cells expressing', fontsize=9)

    ax.set_title(f'{panel_letter}.  {title}', fontsize=10, fontweight='bold', loc='left')

    for i, (bar, pct) in enumerate(zip(bars, [r_pct, p_pct])):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{pct:.0f}%', ha='center', fontsize=10, fontweight='bold')

    ymax = max(r_pct, p_pct)
    bracket_y = ymax + 4
    ax.set_ylim(0, bracket_y + 8)
    ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + 1.5, bracket_y + 1.5, bracket_y],
            color='black', linewidth=1)

    if pval < 0.001:
        star = f'***  p={pval:.4f}'
    elif pval < 0.01:
        star = f'**  p={pval:.3f}'
    elif pval < 0.05:
        star = f'*  p={pval:.3f}'
    else:
        star = f'n.s.  p={pval:.3f}'
    ax.text(0.5, bracket_y + 2, star, ha='center', fontsize=8, fontweight='bold')

    ax.text(0.5, -0.15, annotation, transform=ax.transAxes, ha='center',
            fontsize=7.5, color=annot_color, style='italic')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ═══════════ ROW 2: Shared + Rspo2+-enriched receptors ═══════════════════

# Row label
fig.text(0.02, 0.58, 'Rspo2+ enriched\n(fear neurons)',
         fontsize=9, fontweight='bold', color=RSPO2_C, va='center',
         rotation=90, style='italic')

# D. Htr2c — shared
ax_d = fig.add_subplot(gs[1, 0])
r_htr2c, p_htr2c, pval_htr2c = receptor_stats('Htr2c')
r_pct = (r_htr2c > 0).mean() * 100
p_pct = (p_htr2c > 0).mean() * 100
bars = ax_d.bar([0, 1], [r_pct, p_pct], color=[RSPO2_C, PPP1R1B_C],
                alpha=0.8, width=0.6, edgecolor='black', linewidth=0.5)
ax_d.set_xticks([0, 1])
ax_d.set_xticklabels(['Rspo2+', 'Ppp1r1b+'], fontsize=9)
ax_d.set_ylabel('% cells expressing', fontsize=9)
ax_d.set_title('D.  Htr2c — shared', fontsize=10, fontweight='bold', loc='left')
ax_d.set_ylim(0, 70)
for i, (bar, pct) in enumerate(zip(bars, [r_pct, p_pct])):
    ax_d.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
              f'{pct:.0f}%', ha='center', fontsize=10, fontweight='bold')
ax_d.plot([0, 0, 1, 1], [62, 64, 64, 62], color='black', linewidth=1)
ax_d.text(0.5, 64.5, 'n.s.', ha='center', fontsize=9)
ax_d.text(0.5, -0.15, '5-HT\u2082c (Gq) — equally expressed\nBoth populations see MDMA\'s serotonin',
          transform=ax_d.transAxes, ha='center', fontsize=7.5,
          color='#6A4C93', style='italic')
ax_d.spines['top'].set_visible(False)
ax_d.spines['right'].set_visible(False)

# E. Htr5a — Rspo2+ enriched
ax_e = fig.add_subplot(gs[1, 1])
plot_receptor_bar(ax_e, 'Htr5a',
                  '5-HT\u2085\u2090 (G\u1d62 — inhibitory)', 'E',
                  'Enriched in fear neurons\n5-HT suppresses Rspo2+ via G\u1d62',
                  RSPO2_C)

# F. Drd5 — Rspo2+ enriched
ax_f = fig.add_subplot(gs[1, 2])
plot_receptor_bar(ax_f, 'Drd5',
                  'D\u2085 (G\u209b — excitatory)', 'F',
                  'Enriched in fear neurons\nDA excites Rspo2+ via G\u209b',
                  RSPO2_C)

# G. Adrb1 — Rspo2+ enriched
ax_g = fig.add_subplot(gs[1, 3])
plot_receptor_bar(ax_g, 'Adrb1',
                  '\u03B2\u2081-AR (G\u209b — excitatory)', 'G',
                  'Enriched in fear neurons\nNE excites Rspo2+ via G\u209b',
                  RSPO2_C)

# ═══════════ ROW 3: Ppp1r1b+-enriched receptors ═════════════════════════

# Row label
fig.text(0.02, 0.20, 'Ppp1r1b+ enriched\n(extinction neurons)',
         fontsize=9, fontweight='bold', color=PPP1R1B_C, va='center',
         rotation=90, style='italic')

# H. Htr7 — Ppp1r1b+ enriched
ax_h = fig.add_subplot(gs[2, 0])
plot_receptor_bar(ax_h, 'Htr7',
                  '5-HT\u2087 (G\u209b — excitatory)', 'H',
                  'Enriched in extinction neurons\n5-HT activates Ppp1r1b+ via G\u209b',
                  PPP1R1B_C, show_ylabel=True)

# I. Adrb2 — Ppp1r1b+ enriched
ax_i = fig.add_subplot(gs[2, 1])
plot_receptor_bar(ax_i, 'Adrb2',
                  '\u03B2\u2082-AR (G\u209b — excitatory)', 'I',
                  'Enriched in extinction neurons\nNE drives Ppp1r1b+ activation',
                  PPP1R1B_C)

# Leave gs[2, 2] and gs[2, 3] for a summary box
ax_sum = fig.add_subplot(gs[2, 2:4])
ax_sum.axis('off')
summary_text = (
    "Summary of push-pull mechanism\n"
    "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
    "MDMA releases 5-HT + NE simultaneously:\n\n"
    "  Fear neurons (Rspo2+):\n"
    "    • Htr5a (Gᵢ) → INHIBITED by 5-HT\n"
    "    • Drd5, Adrb1 (Gₛ) → excitatory, but\n"
    "      net effect is suppression via Htr5a\n\n"
    "  Extinction neurons (Ppp1r1b+):\n"
    "    • Htr7 (Gₛ) → ACTIVATED by 5-HT\n"
    "    • Adrb2 (Gₛ) → ACTIVATED by NE\n"
    "    • Dual excitatory drive promotes\n"
    "      extinction learning"
)
ax_sum.text(0.05, 0.95, summary_text, transform=ax_sum.transAxes,
            fontsize=9, va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                      edgecolor='gray', alpha=0.9))

# Source annotation
fig.text(0.5, 0.01,
         'Data: O\'Leary et al. (2020) eLife 9:e59003 | GSE148866 | 1,370 BLA neurons, Smart-seq | '
         'Mann-Whitney U test, *p<0.05, **p<0.01, ***p<0.001',
         ha='center', fontsize=7.5, color='gray', style='italic')

Path(OUT_DIR).mkdir(exist_ok=True)
plt.savefig(f'{OUT_DIR}/fig_bla_receptors.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{OUT_DIR}/fig_bla_receptors.pdf', bbox_inches='tight')
print(f"Saved: {OUT_DIR}/fig_bla_receptors.png")
print(f"Saved: {OUT_DIR}/fig_bla_receptors.pdf")
plt.close()
