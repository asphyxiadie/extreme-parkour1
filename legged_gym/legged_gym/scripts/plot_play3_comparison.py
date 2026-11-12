"""Overlay Play3 teacher and MoE success trajectories for each terrain.

Uses only episodes.csv and steps.csv. Each time axis starts at that episode's
beginning; trajectories are not aligned by obstacle position.

Example::

    python plot_play3_comparison.py --input ~/gpufree-data/parkour-data/play3-run3
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_play3_csv import TERRAINS, column, read_trajectories


COLORS = {'teacher': '#1672a4', 'moe': '#d76920'}
LABELS = {'teacher': 'Teacher', 'moe': 'MoE student'}


def load_successes(root, model):
    model_dir = root / model
    groups = read_trajectories(model_dir / 'steps.csv')
    with (model_dir / 'episodes.csv').open(newline='') as file:
        successful = [row for row in csv.DictReader(file) if row['success'] == '1']
    selected = {}
    for episode in successful:
        terrain = episode['terrain']
        if terrain in selected:
            raise ValueError(f'{model}/{terrain}: multiple successful episodes')
        key = (terrain, episode['episode_id'])
        if key not in groups:
            raise ValueError(f'{model}/{terrain}: episode {key[1]} missing in steps.csv')
        rows = groups[key]
        time = column(rows, 'time_s')
        if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
            raise ValueError(f'{model}/{terrain}: invalid time axis')
        selected[terrain] = (episode, rows, time)
    return selected


def draw(terrain, tracks, output, dpi):
    fig, axes = plt.subplots(6, 1, figsize=(13, 16), sharex=True,
                            layout='constrained')
    teacher_s = float(tracks['teacher'][0]['elapsed_s'])
    moe_s = float(tracks['moe'][0]['elapsed_s'])
    fig.suptitle(f'{terrain}: Teacher vs MoE student | '
                 f'completion {teacher_s:.2f} s / {moe_s:.2f} s', fontsize=16)

    for model in ('teacher', 'moe'):
        episode, rows, time = tracks[model]
        color, label = COLORS[model], LABELS[model]
        distance = column(rows, 'final_goal_distance_m')
        axes[0].plot(time, distance, color=color, lw=1.6, label=label)
        axes[0].plot(time[-1], distance[-1], marker='o', color=color, ms=5)

        axes[1].plot(time, column(rows, 'command_vx'), color=color,
                     ls='--', lw=1.25, alpha=0.8, label=f'{label} command')
        axes[1].plot(time, column(rows, 'actual_vx'), color=color,
                     lw=1.35, label=f'{label} actual')

        axes[2].plot(time, np.rad2deg(column(rows, 'roll_rad')),
                     color=color, lw=1.1, label=f'{label} roll')
        axes[2].plot(time, np.rad2deg(column(rows, 'pitch_rad')),
                     color=color, ls='--', lw=1.1, label=f'{label} pitch')

        axes[3].plot(time, column(rows, 'ang_vel_x'), color=color,
                     lw=1.0, label=f'{label} angular x')
        axes[3].plot(time, column(rows, 'ang_vel_y'), color=color,
                     ls='--', lw=1.0, label=f'{label} angular y')

        axes[4].plot(time, column(rows, 'action_delta_abs_mean'),
                     color=color, lw=1.0, label=label)
        axes[5].plot(time, column(rows, 'body_contact_force_n'),
                     color=color, lw=1.2, label=label)

    ylabel = ('Final goal distance (m)', 'Forward speed (m/s)',
              'Body angle (deg)', 'Body angular speed (rad/s)',
              'Mean |action change|', 'Body contact force (N)')
    for axis, name in zip(axes, ylabel):
        axis.set_ylabel(name)
        axis.grid(alpha=0.2)
        axis.legend(loc='upper right', ncol=4, fontsize=9)
    axes[0].set_ylim(bottom=0)
    axes[5].set_xlim(left=0)
    forces = [column(tracks[model][1], 'body_contact_force_n')
              for model in ('teacher', 'moe')]
    if all(np.nanmax(force) == 0 for force in forces):
        axes[5].set_ylim(-0.05, 1.0)
        axes[5].text(0.01, 0.82, 'No detected body contact in either trajectory',
                     transform=axes[5].transAxes, color='#555555')
    axes[-1].set_xlabel('Time since episode start (s)')
    if terrain == 'parkour_hurdle':
        axes[5].text(0.01, 0.64,
                     'MoE success was attempt 2; command vx differs '
                     '(Teacher 0.571, MoE 0.511 m/s).',
                     transform=axes[5].transAxes, fontsize=9, color='#555555')

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor='white')
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path,
                        help='Default: <input>/csv_curves/comparison')
    parser.add_argument('--dpi', type=int, default=240)
    args = parser.parse_args()
    if args.dpi < 100:
        parser.error('--dpi must be at least 100')
    root = args.input.expanduser().resolve()
    output = (args.output.expanduser().resolve() if args.output
              else root / 'csv_curves' / 'comparison')
    successes = {model: load_successes(root, model)
                 for model in ('teacher', 'moe')}
    for terrain in TERRAINS:
        if any(terrain not in successes[model] for model in successes):
            raise ValueError(f'{terrain}: need successful teacher and MoE trajectories')
        tracks = {model: successes[model][terrain] for model in successes}
        print(draw(terrain, tracks, output / f'{terrain}_teacher_vs_moe.png',
                   args.dpi))


if __name__ == '__main__':
    main()
