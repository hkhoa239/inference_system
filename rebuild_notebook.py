import nbformat as nbf

nb = nbf.v4.new_notebook()

text_1 = """# Batching Algorithm Comparison
Comparing AIMD, AccScale, Kalman (Ours), and INFaaS baseline across `weighted_low`, `uniform`, and `weighted_high` variants."""

code_1 = """import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ── Aesthetics ────────────────────────────────────────────────────────────────
PALETTE = {
    'aimd':     '#4C72B0',
    'accscale': '#55A868',
    'ours':     '#DD8452',
    'infaas':   '#C44E52',
}
ALGO_LABELS = {
    'aimd':     'AIMD',
    'accscale': 'AccScale',
    'ours':     'Ours (Kalman)',
    'infaas':   'INFaaS',
}
VARIANT_LABELS = {
    'weighted_low':  'Weighted Low',
    'uniform':       'Uniform',
    'weighted_high': 'Weighted High',
}

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "grid.linewidth":    0.6,
    "grid.alpha":        0.5,
    "lines.linewidth":   2.0,
    "lines.antialiased": True,
})

FONT_TITLE = dict(fontsize=13, fontweight="bold")
FONT_AXIS  = dict(fontsize=11)
FONT_TICK  = dict(labelsize=10)

print("Libraries loaded successfully!")
"""

code_2 = """base_path  = Path('.')
algorithms = ['aimd', 'accscale', 'ours', 'infaas']
variants   = ['weighted_low', 'uniform', 'weighted_high']

throughput_data = {}

def load_throughput_data(algorithm, variant):
    filename = f'{algorithm}_{variant}_medium-normal_load.csv'
    filepath = base_path / filename
    if filepath.exists():
        df   = pd.read_csv(filepath)
        mask = ~((df.index > 292) & (df['effective_accuracy'] == 0))
        return df[mask].reset_index(drop=True)
    return None

print("Loading data...")
for variant in variants:
    throughput_data[variant] = {}
    for algo in algorithms:
        df = load_throughput_data(algo, variant)
        throughput_data[variant][algo] = df
        status = f"{len(df)} rows" if df is not None else "NOT FOUND"
        print(f"  [{variant}] {algo:<10} → {status}")
"""

code_3 = """def calculate_algorithm_stats(throughput_df):
    if throughput_df is None or len(throughput_df) == 0:
        return None

    total = (
        throughput_df['successful'].sum()
        + throughput_df['dropped'].sum()
        + throughput_df['late'].sum()
    )
    successful = throughput_df['successful'].sum()
    dropped    = throughput_df['dropped'].sum()
    late       = throughput_df['late'].sum()
    failed     = dropped + late

    return {
        'total_requests':        total,
        'successful':            successful,
        'dropped':               dropped,
        'late':                  late,
        'failed':                failed,
        'success_rate':          (successful / total * 100) if total > 0 else 0,
        'avg_throughput':        throughput_df['throughput'].mean(),
        'max_throughput':        throughput_df['throughput'].max(),
        'avg_effective_accuracy':throughput_df['effective_accuracy'].mean(),
        'avg_demand':            throughput_df['demand'].mean(),
    }

all_stats = {
    variant: {
        algo: calculate_algorithm_stats(throughput_data[variant][algo])
        for algo in algorithms
    }
    for variant in variants
}

print("Statistics calculated successfully!")
"""

code_4 = """def create_comparison_table(scenario_name, stats_dict):
    print("\\n" + "="*120)
    print(f"COMPREHENSIVE COMPARISON: {scenario_name.upper().replace('_', ' ')}")
    print("="*120)

    rows = []
    for algo in algorithms:
        s = stats_dict[algo]
        if s is None:
            continue
        rows.append({
            'Algorithm':                   algo.upper(),
            'Success Rate (%)':            s['success_rate'],
            'Total Requests':              s['total_requests'],
            'Successful':                  s['successful'],
            'Dropped':                     s['dropped'],
            'Late':                        s['late'],
            'Failed':                      s['failed'],
            'Avg Throughput (req/s)':      s['avg_throughput'],
            'Max Throughput (req/s)':      s['max_throughput'],
            'Avg Effective Accuracy (%)':  s['avg_effective_accuracy'],
        })

    if not rows:
        print("No data available for this scenario.")
        return None

    df = pd.DataFrame(rows)
    print("\\nDetailed Comparison Table:")
    print(df.to_string(index=False))

    print("\\n" + "="*100)
    print("BEST PERFORMERS BY METRIC:")
    print("="*100)
    for metric, label, fmt in [
        ('Success Rate (%)',           'Highest Success Rate',   '{:.2f}%'),
        ('Avg Throughput (req/s)',      'Highest Throughput',     '{:.2f} req/s'),
        ('Avg Effective Accuracy (%)',  'Highest Accuracy',       '{:.2f}%'),
        ('Failed',                      'Lowest Failed Requests', None),
    ]:
        if metric == 'Failed':
            best = df.loc[df[metric].idxmin()]
            print(f"  - Lowest Failed Requests: {best['Algorithm']} ({int(best[metric]):,})")
        else:
            best = df.loc[df[metric].idxmax()]
            val  = fmt.format(best[metric])
            print(f"  - {label}: {best['Algorithm']} ({val})")

    return df

comparison_dfs = {}
for variant in variants:
    comparison_dfs[variant] = create_comparison_table(variant, all_stats[variant])
"""

code_5 = """# ── Time-series plots ────────────────────────────────────────────────────────
metric_cfg = [
    ('throughput',         'Throughput over Time',        'Throughput (req/s)', None),
    ('effective_accuracy', 'Effective Accuracy over Time', 'Accuracy (%)',       (80, 100)),
    ('dropped',            'Dropped Requests over Time',  'Dropped Count',      None),
]

for variant in variants:
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    fig.suptitle(
        f"Time-Series — {VARIANT_LABELS[variant]}",
        fontsize=15, fontweight='bold', y=1.03
    )

    for ax, (col, title, ylabel, ylim) in zip(axes, metric_cfg):
        for algo in algorithms:
            df = throughput_data[variant][algo]
            if df is None or col not in df.columns:
                continue
            color  = PALETTE[algo]
            rolled = df.set_index('simulation_time')[col].rolling(3, min_periods=1).mean()
            ax.plot(rolled.index, rolled.values,
                    label=ALGO_LABELS[algo], color=color, linewidth=2.2)
            ax.fill_between(rolled.index, rolled.values, alpha=0.10, color=color)

        ax.set_title(title, **FONT_TITLE)
        ax.set_ylabel(ylabel, **FONT_AXIS)
        ax.set_xlabel('Simulation Time (steps)', **FONT_AXIS)
        ax.tick_params(**FONT_TICK)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        if ylim:
            ax.set_ylim(*ylim)
        legend = ax.legend(title='Algorithm', title_fontsize=10,
                           fontsize=9, framealpha=0.7, loc='upper right')
        legend.get_frame().set_linewidth(0.5)

    plt.tight_layout()
    plt.savefig(f'timeseries_{variant}.png', dpi=150, bbox_inches='tight')
    plt.show()
"""

code_6 = """# ── Summary bar charts ───────────────────────────────────────────────────────
bar_cfg = [
    ('avg_effective_accuracy', 'Average Effective Accuracy', 'Accuracy (%)'),
    ('success_rate',           'Success Rate',               'Success Rate (%)'),
    ('avg_throughput',         'Average Throughput',         'Throughput (req/s)'),
]

# Flatten stats into a DataFrame
rows = []
for variant in variants:
    for algo in algorithms:
        s = all_stats[variant][algo]
        if s is None:
            continue
        rows.append({
            'variant':               variant,
            'algorithm':             algo,
            'avg_effective_accuracy':s['avg_effective_accuracy'],
            'success_rate':          s['success_rate'],
            'avg_throughput':        s['avg_throughput'],
            'drop_rate':             (s['dropped'] / s['total_requests'] * 100)
                                     if s['total_requests'] > 0 else 0,
        })
summary_df = pd.DataFrame(rows)

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle('Overall Summary Comparison', fontsize=15, fontweight='bold', y=1.03)

variant_order  = ['weighted_low', 'uniform', 'weighted_high']
algo_order     = ['aimd', 'accscale', 'ours', 'infaas']
palette_list   = [PALETTE[a] for a in algo_order]

for ax, (col, title, ylabel) in zip(axes, bar_cfg):
    sns.barplot(
        data=summary_df,
        x='variant', y=col,
        hue='algorithm',
        order=variant_order,
        hue_order=algo_order,
        palette=palette_list,
        ax=ax,
        edgecolor='white', linewidth=1.2,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f', label_type='edge', fontsize=8, padding=3)

    ax.set_title(title, **FONT_TITLE)
    ax.set_ylabel(ylabel, **FONT_AXIS)
    ax.set_xlabel('')
    ax.set_xticks(range(len(variant_order)))
    ax.set_xticklabels([VARIANT_LABELS[v] for v in variant_order], fontsize=10)
    ax.tick_params(**FONT_TICK)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.1f}'))

    if col == 'avg_effective_accuracy':
        ax.set_ylim(max(0, summary_df[col].min() - 5), 105)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, [ALGO_LABELS[a] for a in algo_order],
        title='Algorithm', title_fontsize=10,
        fontsize=9, framealpha=0.7,
    )

plt.tight_layout()
plt.savefig('summary_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
"""

code_7 = """# ── Styled summary table ─────────────────────────────────────────────────────
from IPython.display import display

display_rows = []
for variant in variants:
    for algo in algorithms:
        s = all_stats[variant][algo]
        if s is None:
            continue
        display_rows.append({
            'Variant':             VARIANT_LABELS[variant],
            'Algorithm':           ALGO_LABELS[algo],
            'Avg Accuracy (%)':    round(s['avg_effective_accuracy'], 2),
            'Success Rate (%)':    round(s['success_rate'], 2),
            'Drop Rate (%)':       round((s['dropped'] / s['total_requests'] * 100)
                                         if s['total_requests'] > 0 else 0, 2),
            'Avg Throughput':      round(s['avg_throughput'], 2),
            'Max Throughput':      round(s['max_throughput'], 2),
            'Total Requests':      int(s['total_requests']),
            'Successful':          int(s['successful']),
            'Dropped':             int(s['dropped']),
            'Late':                int(s['late']),
        })

display_df = pd.DataFrame(display_rows)
print("\\n─── Summary Statistics Table ───")
display(
    display_df.style
    .background_gradient(subset=['Avg Accuracy (%)'],  cmap='YlGn')
    .background_gradient(subset=['Success Rate (%)'],  cmap='YlGn')
    .background_gradient(subset=['Drop Rate (%)'],     cmap='YlOrRd')
    .format({
        'Avg Accuracy (%)':  '{:.2f}%',
        'Success Rate (%)':  '{:.2f}%',
        'Drop Rate (%)':     '{:.2f}%',
        'Avg Throughput':    '{:,.2f}',
        'Max Throughput':    '{:,.2f}',
        'Total Requests':    '{:,}',
        'Successful':        '{:,}',
        'Dropped':           '{:,}',
        'Late':              '{:,}',
    })
)
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(text_1),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_code_cell(code_6),
    nbf.v4.new_code_cell(code_7),
]

with open('logs/throughput/endtoend/metrics.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook rebuilt!")
