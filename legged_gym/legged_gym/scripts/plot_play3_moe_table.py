"""Summarize MoE gate weights near the six crossings of each Play3 terrain.

The crossing timestamps come from compose_play3_keyframes.py's manifest.
Each sample within 0.3 seconds of a crossing is counted once.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


TERRAINS = ('parkour', 'parkour_hurdle', 'parkour_step', 'parkour_gap')
NOTES = {
    'parkour': '跨石块时专家 3 上升；专家 2 也持续参与',
    'parkour_hurdle': '专家 0 较强；六次跨越中 0 与 3 的高峰交替出现',
    'parkour_step': '上下台阶的权重分布不同',
    'parkour_gap': '起跨阶段专家 3 显著上升',
}


def summarize(root, window_s):
    manifest = json.loads((root / 'keyframe_manifest.json').read_text())
    results = []
    for terrain in TERRAINS:
        events = manifest[f'moe/{terrain}']['events']
        if len(events) != 6:
            raise ValueError(f'{terrain}: expected six crossing events')
        event_times = np.array([event['time_s'] for event in events])
        with np.load(root / 'moe' / f'{terrain}_diagnostics.npz') as data:
            times = data['time_s']
            gates = data['gate_weights']
        if gates.ndim != 2 or gates.shape != (len(times), 4):
            raise ValueError(f'{terrain}: unexpected gate shape {gates.shape}')
        near_crossing = np.any(np.abs(times[:, None] - event_times) <= window_s,
                               axis=1)
        if not near_crossing.any():
            raise ValueError(f'{terrain}: no gate samples near crossings')
        means = gates[near_crossing].mean(axis=0)
        results.append(dict(terrain=terrain, expert_0=means[0],
                            expert_1=means[1], expert_2=means[2],
                            expert_3=means[3], samples=int(near_crossing.sum()),
                            observation=NOTES[terrain]))
    return results


def save_table(results, output, window_s, dpi):
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / 'moe_crossing_weights_table.csv'
    with csv_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    cjk_font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if not cjk_font.is_file():
        raise FileNotFoundError('A CJK font is required to render the Chinese table')
    font_manager.fontManager.addfont(str(cjk_font))
    plt.rcParams['font.family'] = font_manager.FontProperties(
        fname=str(cjk_font)).get_name()
    fig, axis = plt.subplots(figsize=(16, 4.4), layout='constrained')
    axis.axis('off')
    axis.set_title('MoE 专家在不同地形跨越阶段的平均权重',
                   fontsize=18, weight='bold', pad=16)
    labels = ['地形', '专家 0', '专家 1', '专家 2', '专家 3', '主要现象']
    body = [[r['terrain'], *(f'{r[f"expert_{i}"]:.3f}' for i in range(4)),
             r['observation']] for r in results]
    table = axis.table(cellText=body, colLabels=labels,
                       colWidths=[0.13, 0.09, 0.09, 0.09, 0.09, 0.51],
                       cellLoc='center', loc='center', bbox=[0.01, 0.18, 0.98, 0.72])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#d7dee5')
        cell.set_linewidth(0.7)
        if row == 0:
            cell.set_facecolor('#173b56')
            cell.get_text().set_color('white')
            cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor('#f2f6f8' if row % 2 else 'white')
            if col == 5:
                cell.get_text().set_ha('left')
    for row, record in enumerate(results, start=1):
        peak = int(np.argmax([record[f'expert_{i}'] for i in range(4)])) + 1
        cell = table[row, peak]
        cell.set_facecolor('#d8ece6')
        cell.get_text().set_weight('bold')
    axis.text(0.01, 0.11,
              f'统计口径：每种地形一次成功轨迹；以六次跨越时刻为中心，各取 ±{window_s:g} s；'
              '重叠窗口内样本只计一次。',
              transform=axis.transAxes, fontsize=10, color='#394b59')
    axis.text(0.01, 0.045,
              '数值是 Gate Weight 均值；专家编号不代表预先指定的地形类别。',
              transform=axis.transAxes, fontsize=10, color='#394b59')
    png_path = output / 'moe_crossing_weights_table.png'
    fig.savefig(png_path, dpi=dpi, facecolor='white')
    plt.close(fig)
    return png_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path,
                        help='Default: <input>/csv_curves/moe')
    parser.add_argument('--window-s', type=float, default=0.3)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    if args.window_s <= 0 or args.dpi < 100:
        parser.error('--window-s must be positive and --dpi at least 100')
    root = args.input.expanduser().resolve()
    output = (args.output.expanduser().resolve() if args.output
              else root / 'csv_curves' / 'moe')
    results = summarize(root, args.window_s)
    for path in save_table(results, output, args.window_s, args.dpi):
        print(path)


if __name__ == '__main__':
    main()
