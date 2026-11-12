"""Draw the configured 12 × 11 Go2 scandot sampling grid from above.

Run without Isaac Gym:
    python plot_scandot_layout.py
"""

import ast
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np


MODULE_ROOT = Path(__file__).resolve().parents[1]
CONFIG = MODULE_ROOT / 'envs' / 'base' / 'legged_robot_config.py'
OUTPUT = MODULE_ROOT.parent / 'evaluation' / 'figures'


def read_grid():
    """Read literal coordinates so the figure follows the repository config."""
    tree = ast.parse(CONFIG.read_text())
    values = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in (
                        'measured_points_x', 'measured_points_y',
                        'measure_horizontal_noise'):
                    values[target.id] = ast.literal_eval(node.value)
    x = np.asarray(values['measured_points_x'], dtype=float)
    y = np.asarray(values['measured_points_y'], dtype=float)
    if x.size != 12 or y.size != 11:
        raise ValueError(f'Expected a 12 × 11 grid, got {x.size} × {y.size}')
    return x, y, float(values['measure_horizontal_noise'])


def main():
    x, y, noise = read_grid()
    cjk = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if cjk.is_file():
        font_manager.fontManager.addfont(str(cjk))
        plt.rcParams['font.family'] = font_manager.FontProperties(
            fname=str(cjk)).get_name()

    fig, ax = plt.subplots(figsize=(10, 12))
    fig.subplots_adjust(left=0.19, right=0.86, top=0.88, bottom=0.12)
    fig.suptitle('Go2 Scandots 俯视采样布局', fontsize=22,
                 fontweight='bold', y=0.97)
    ax.set_title('12 个纵向 Token × 每个 Token 11 个横向采样点 = 132 个 Scandots',
                 fontsize=15, pad=28)

    dx = float(np.min(np.diff(x)))
    dy = float(np.min(np.diff(y)))
    for index, xi in enumerate(x):
        selected = index == 7
        background = '#fff0d6' if selected else (
            '#ecf4fb' if index % 2 == 0 else '#f6f9fc')
        ax.add_patch(Rectangle((-y[-1] - dy * 0.45, xi - dx * 0.46),
                               (y[-1] - y[0]) + dy * 0.9, dx * 0.92,
                               facecolor=background,
                               edgecolor='#e2a447' if selected else '#c8d5df',
                               linewidth=1.4 if selected else 0.8, zorder=0))

    # Rotate the previous (x, y) layout counterclockwise: (-y, x).
    # The body is a schematic reference, not a measured robot footprint.
    ax.add_patch(FancyBboxPatch((-0.17, -0.27), 0.34, 0.53,
                                boxstyle='round,pad=0.02,rounding_size=0.07',
                                facecolor='#aebbc6', edgecolor='#516678',
                                linewidth=1.4, alpha=0.55, zorder=1))
    ax.plot(0, 0, marker='+', color='#273746', markersize=13,
            markeredgewidth=2, zorder=4)

    for index, xi in enumerate(x):
        selected = index == 7
        ax.scatter(-y, np.full_like(y, xi), s=65 if selected else 52,
                   facecolor='#e77921' if selected else '#1878a8',
                   edgecolor='white', linewidth=0.8, zorder=3)
        ax.text(0.91, xi, f'T{index}', ha='left', va='center',
                fontsize=11, color='#aa4a0c' if selected else '#234357',
                fontweight='bold' if selected else 'normal')

    ax.annotate('', xy=(1.17, 1.11), xytext=(1.17, 0.35),
                arrowprops=dict(arrowstyle='->', lw=2.4, color='#bf3434'))
    ax.text(1.17, 0.27, '前进方向 +X', rotation=90, ha='center', va='top',
            color='#bf3434', fontsize=13)
    ax.text(-0.01, 1.29, '橙色示例：T7 位于 X = 0.60 m',
            ha='center', fontsize=11, color='#a25513')

    ax.set_xlim(-0.97, 1.28)
    ax.set_ylim(-0.59, 1.36)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks(x)
    ax.set_yticklabels([f'{value:g}' for value in x])
    ax.set_ylabel('机身坐标 X / m（前方为正）', fontsize=13)
    ax.grid(axis='x', color='#9eafba', alpha=0.28, linewidth=0.7)
    ax.spines[['top', 'right', 'bottom']].set_visible(False)
    fig.text(0.5, 0.045,
             f'按配置中的标称位置绘制；水平采样噪声 = {noise:g} m。'
             '同一行的 11 个高度值组成一个地形 Token。十字标出机身中心。',
             ha='center', fontsize=10, color='#405461')

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        path = OUTPUT / f'scandots_12x11_top_view.{extension}'
        fig.savefig(path, dpi=300, facecolor='white')
        print(path)
    plt.close(fig)


if __name__ == '__main__':
    main()
