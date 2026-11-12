"""Plot Play3 control-step CSV metrics without reading diagnostic NPZ files.

Example::

    python legged_gym/legged_gym/scripts/plot_play3_csv.py \
        --input ~/gpufree-data/parkour-data/play3-run3
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


MODELS = ('teacher', 'moe')
TERRAINS = ('parkour', 'parkour_hurdle', 'parkour_step', 'parkour_gap')
REQUIRED = ('terrain', 'episode_id', 'time_s', 'command_vx', 'actual_vx',
            'final_goal_distance_m', 'roll_rad', 'pitch_rad', 'ang_vel_x',
            'ang_vel_y', 'action_delta_abs_mean', 'body_contact_force_n')


def read_trajectories(path):
    grouped = defaultdict(list)
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        missing = set(REQUIRED) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f'{path}: missing CSV columns {sorted(missing)}')
        for row in reader:
            grouped[(row['terrain'], row['episode_id'])].append(row)
    return grouped


def column(rows, name):
    return np.asarray([float(row[name]) if row[name] else np.nan
                       for row in rows], dtype=float)


def plot_trajectory(model, terrain, episode_id, rows, output, dpi):
    time = column(rows, 'time_s')
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError(f'{model}/{terrain} episode {episode_id}: invalid time axis')

    fig, axes = plt.subplots(6, 1, figsize=(12, 15), sharex=True,
                            layout='constrained')
    fig.suptitle(f'{model.upper()} | {terrain} | episode {episode_id} | '
                 f'{time[-1]:.2f} s', fontsize=16)

    axes[0].plot(time, column(rows, 'final_goal_distance_m'),
                 color='#2a9d8f', lw=1.4)
    axes[0].set_ylabel('Final goal distance (m)')

    axes[1].plot(time, column(rows, 'command_vx'), color='#555555',
                 lw=1.7, label='Command vx')
    axes[1].plot(time, column(rows, 'actual_vx'), color='#0077b6',
                 lw=1.15, label='Actual vx (body frame)')
    axes[1].set_ylabel('Forward speed (m/s)')
    axes[1].legend(loc='upper right', ncol=2)

    axes[2].plot(time, np.rad2deg(column(rows, 'roll_rad')),
                 color='#d55e00', lw=1.1, label='Roll')
    axes[2].plot(time, np.rad2deg(column(rows, 'pitch_rad')),
                 color='#7b2cbf', lw=1.1, label='Pitch')
    axes[2].set_ylabel('Body angle (deg)')
    axes[2].legend(loc='upper right', ncol=2)

    axes[3].plot(time, column(rows, 'ang_vel_x'), color='#d55e00',
                 lw=1.0, label='Angular vx')
    axes[3].plot(time, column(rows, 'ang_vel_y'), color='#7b2cbf',
                 lw=1.0, label='Angular vy')
    axes[3].set_ylabel('Body angular speed (rad/s)')
    axes[3].legend(loc='upper right', ncol=2)

    axes[4].plot(time, column(rows, 'action_delta_abs_mean'),
                 color='#e9a100', lw=1.0)
    axes[4].set_ylabel('Mean |action change|')

    force = column(rows, 'body_contact_force_n')
    axes[5].plot(time, force, color='#c1121f', lw=1.1)
    axes[5].set_ylabel('Body contact force (N)')
    if np.nanmax(force) == 0:
        axes[5].set_ylim(-0.05, 1.0)
        axes[5].text(0.99, 0.80, 'No detected body contact',
                     ha='right', transform=axes[5].transAxes, color='#555555')

    for axis in axes:
        axis.grid(alpha=0.2)
        axis.set_xlim(time[0], time[-1])
    axes[-1].set_xlabel('Time (s)')

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor='white')
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path,
                        help='Play3 result root containing teacher/ and moe/ steps.csv')
    parser.add_argument('--output', type=Path,
                        help='Output root; default: <input>/csv_curves')
    parser.add_argument('--dpi', type=int, default=240)
    args = parser.parse_args()
    if args.dpi < 100:
        parser.error('--dpi must be at least 100')
    root = args.input.expanduser().resolve()
    output = (args.output.expanduser().resolve() if args.output
              else root / 'csv_curves')
    plotted = 0
    for model in MODELS:
        path = root / model / 'steps.csv'
        if not path.is_file():
            raise FileNotFoundError(path)
        groups = read_trajectories(path)
        for terrain in TERRAINS:
            episodes = [(episode_id, rows) for (name, episode_id), rows
                        in groups.items() if name == terrain]
            for episode_id, rows in sorted(episodes, key=lambda pair: int(pair[0])):
                suffix = f'_episode{episode_id}' if len(episodes) > 1 else ''
                target = output / model / f'{terrain}{suffix}_time_curves.png'
                print(plot_trajectory(model, terrain, episode_id, rows,
                                      target, args.dpi))
                plotted += 1
    if not plotted:
        raise ValueError(f'No known terrain trajectories found in {root}')
    print(f'Wrote {plotted} figures to {output}')


if __name__ == '__main__':
    main()
