"""Combine Play3 success videos with attention and MoE time plots.

This tool reads an existing play3 result directory; Isaac Gym is not required.
It writes new PNGs beside the original diagnostic plots by default.

Example::

    python compose_play3_keyframes.py \
        --input ~/gpufree-data/parkour-data/play3-run3
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


TERRAINS = ('parkour', 'parkour_hurdle', 'parkour_step', 'parkour_gap')
COLORS = ('#d62728', '#ff7f0e', '#2ca02c', '#17becf', '#9467bd', '#8c564b')


def load_rows(path, terrain, episode_id):
    with path.open(newline='') as file:
        rows = [row for row in csv.DictReader(file)
                if row['terrain'] == terrain and int(row['episode_id']) == episode_id]
    if not rows:
        raise ValueError(f'No steps for {terrain} episode {episode_id}: {path}')
    return rows


def crossing_events(rows, terrain):
    """Select the approach phase: front legs over the edge, hind legs behind.

    The CSV contains base position, not foot contacts. These offsets were
    checked against the four run3 videos from both policies. The step terrain
    has three rising edges, a level section, and three descending edges.
    """
    goals = {int(row['goal_index']): float(row['target_x']) for row in rows}
    if any(index not in goals for index in range(8)):
        raise ValueError(f'Missing waypoint positions for {terrain}')
    if terrain == 'parkour':
        obstacle_x = [goals[index] for index in range(1, 7)]
        approach_offset_m = -0.45
    elif terrain == 'parkour_step':
        # The fourth segment keeps the same height, so skip that boundary.
        # The final edge lowers the robot from the last raised segment.
        boundaries = (0, 1, 2, 4, 5, 6)
        obstacle_x = [(goals[index] + goals[index + 1]) / 2
                      for index in boundaries]
        approach_offset_m = 0.0
    elif terrain == 'parkour_gap':
        obstacle_x = [(goals[index] + goals[index + 1]) / 2
                      for index in range(1, 7)]
        approach_offset_m = -0.40
    else:
        obstacle_x = [(goals[index] + goals[index + 1]) / 2
                      for index in range(1, 7)]
        approach_offset_m = -0.30
    events = []
    start = 0
    for number, obstacle_position in enumerate(obstacle_x, start=1):
        position = obstacle_position + approach_offset_m
        matches = [index for index in range(start, len(rows))
                   if float(rows[index]['position_x']) >= position]
        if not matches:
            raise ValueError(f'{terrain}: robot never reached approach {number} at x={position:.2f} m')
        index = matches[0]
        row = rows[index]
        events.append(dict(number=number, obstacle_x_m=obstacle_position,
                           base_x_m=float(row['position_x']),
                           approach_offset_m=approach_offset_m,
                           step=int(row['step']), time_s=float(row['time_s'])))
        start = index + 1
    return events


def read_keyframes(video, events, metadata):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f'Cannot open video: {video}')
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            raise ValueError(f'Video has no frames: {video}')
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        expected_fps = 1.0 / (metadata['control_dt_s'] * metadata['video_stride'])
        if abs(fps - expected_fps) > 0.6:
            raise ValueError(f'Video FPS {fps} does not match control-step metadata {expected_fps}')
        images = []
        for event in events:
            # VideoRecorder captures BEFORE steps 1, 1+stride, ... . The saved
            # step state is AFTER that action, so seek by absolute video time.
            frame_index = min(count - 1, max(0, round(event['time_s'] * fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, image = capture.read()
            if not ok:
                raise RuntimeError(f'Cannot read frame {frame_index} from {video}')
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            event['video_frame'] = frame_index
            event['frame_time_s'] = frame_index / fps
        return images
    finally:
        capture.release()


def draw_plot(fig, grid, model, diagnostic, events, terrain):
    with np.load(diagnostic) as data:
        times = data['time_s'].copy()
        if model == 'teacher':
            attention = data['attention'].copy()
            scan_x = data['scan_x_m'].copy()
        else:
            gates = data['gate_weights'].copy()
    if model == 'teacher':
        if attention.ndim != 3 or attention.shape[1:] != (4, 12):
            raise ValueError(f'Unexpected attention shape {attention.shape}: {diagnostic}')
        axes = grid[2, :].subgridspec(4, 1, hspace=0.08).subplots(sharex=True)
        for head, axis in enumerate(axes):
            image = axis.imshow(attention[:, head, :].T, origin='lower',
                                aspect='auto', vmin=0, vmax=1, cmap='viridis',
                                extent=(times[0], times[-1], scan_x[0], scan_x[-1]))
            for event, color in zip(events, COLORS):
                axis.axvline(event['time_s'], color=color, linewidth=1.2,
                             linestyle='--', alpha=0.9)
            axis.set_ylabel(f'Head {head}\nscan x (m)', fontsize=9)
            axis.tick_params(labelsize=8)
        axes[-1].set_xlabel('Decision time (s)')
        fig.colorbar(image, ax=axes, label='Attention weight', fraction=0.018,
                     pad=0.015)
    else:
        if gates.ndim != 2 or gates.shape[1] != 4:
            raise ValueError(f'Unexpected MoE gate shape {gates.shape}: {diagnostic}')
        axis = fig.add_subplot(grid[2, :])
        for expert in range(4):
            axis.plot(times, gates[:, expert], label=f'Expert {expert}', linewidth=1.3)
        for event, color in zip(events, COLORS):
            axis.axvline(event['time_s'], color=color, linewidth=1.2,
                         linestyle='--', alpha=0.9)
        axis.set(xlim=(times[0], times[-1]), ylim=(0, 1),
                 xlabel='Decision time (s)', ylabel='Gate weight',
                 title=f'{terrain}: MoE expert weights (fresh depth frames)')
        axis.grid(alpha=0.18)
        axis.legend(ncol=4, loc='upper right')


def compose_one(root, output, model, episode, metadata, dpi):
    terrain = episode['terrain']
    episode_id = int(episode['episode_id'])
    run_dir = root / model
    rows = load_rows(run_dir / 'steps.csv', terrain, episode_id)
    events = crossing_events(rows, terrain)
    video = run_dir / episode['video']
    frames = read_keyframes(video, events, metadata)
    diagnostic = run_dir / f'{terrain}_diagnostics.npz'

    # Each frame has its own label and color, matching a vertical line below.
    frame_ratio = frames[0].shape[0] / frames[0].shape[1]
    top_row_height = 4.8 * frame_ratio + 0.45
    plot_height = 7.4 if model == 'teacher' else 4.3
    fig = plt.figure(figsize=(16, 2 * top_row_height + plot_height + 0.8),
                     layout='constrained')
    grid = fig.add_gridspec(3, 3, height_ratios=[top_row_height, top_row_height,
                                                plot_height])
    for index, (frame, event) in enumerate(zip(frames, events)):
        axis = fig.add_subplot(grid[index // 3, index % 3])
        axis.imshow(frame)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f'Crossing {event["number"]} · {event["time_s"]:.2f} s '
                       f'· base x={event["base_x_m"]:.2f} m',
                       color=COLORS[index], fontsize=11, pad=5)
        for spine in axis.spines.values():
            spine.set(color=COLORS[index], linewidth=2.5)
    draw_plot(fig, grid, model, diagnostic, events, terrain)
    fig.suptitle(f'{model.upper()} · {terrain} · six obstacle crossings',
                 fontsize=16, fontweight='bold')
    output.mkdir(parents=True, exist_ok=True)
    suffix = 'attention' if model == 'teacher' else 'moe_weights'
    target = output / f'{terrain}_{suffix}_keyframes.png'
    fig.savefig(target, dpi=dpi, facecolor='white')
    plt.close(fig)
    return target, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path,
                        help='play3 result root containing teacher/ and moe/')
    parser.add_argument('--output', type=Path,
                        help='Output root; defaults to <input>/<model>/plots/')
    parser.add_argument('--dpi', type=int, default=240)
    args = parser.parse_args()
    root = args.input.expanduser().resolve()
    if args.dpi < 100:
        parser.error('--dpi must be at least 100')
    manifest = {}
    for model in ('teacher', 'moe'):
        run_dir = root / model
        if not run_dir.is_dir():
            continue
        metadata = json.loads((run_dir / 'metadata.json').read_text())
        with (run_dir / 'episodes.csv').open(newline='') as file:
            episodes = {row['terrain']: row for row in csv.DictReader(file)
                        if row['success'] == '1'}
        output = (args.output.expanduser().resolve() / model
                  if args.output else run_dir / 'plots')
        for terrain in TERRAINS:
            if terrain not in episodes:
                print(f'Skipping {model}/{terrain}: no successful episode')
                continue
            target, events = compose_one(root, output, model,
                                         episodes[terrain], metadata, args.dpi)
            manifest[f'{model}/{terrain}'] = dict(
                image=str(target), source_video=episodes[terrain]['video'],
                crossing_method=('pre-crossing base position relative to stone center'
                                 if terrain == 'parkour' else
                                 'pre-crossing base position at six actual height edges'
                                 if terrain == 'parkour_step' else
                                 'pre-crossing base position before waypoint midpoint'),
                events=events)
            print(target)
    if args.output:
        manifest_path = args.output.expanduser().resolve() / 'keyframe_manifest.json'
    else:
        manifest_path = root / 'keyframe_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(manifest_path)


if __name__ == '__main__':
    main()
