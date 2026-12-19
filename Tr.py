"""Repeat training in fixed-size blocks until test mIoU reaches a target.

Each training block uses the original training pipeline and writes to its own
timestamped directory under ``results/``. After a block finishes, the best
validation checkpoint is tested once. The process stops when test mIoU is
strictly greater than ``config.repeat_stop_miou``.
"""

import os
from datetime import datetime

from configs.config_setting import setting_config
from train import main as train_main


def _new_work_dir(config, run_index):
    """Create a unique result directory name for one repeated run."""
    timestamp = datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss')
    return os.path.join(
        'results',
        f'{config.network}_{config.datasets}_repeat_{run_index:03d}_{timestamp}',
        '',
    )


def main(config=setting_config):
    block_epochs = int(getattr(config, 'repeat_train_epochs', 40))
    stop_miou = float(getattr(config, 'repeat_stop_miou', 0.80))
    max_runs = getattr(config, 'repeat_max_runs', None)

    if block_epochs <= 0:
        raise ValueError('repeat_train_epochs 必须大于 0')
    if not 0 <= stop_miou <= 1:
        raise ValueError('repeat_stop_miou 必须在 [0, 1] 范围内')
    if max_runs is not None and int(max_runs) <= 0:
        raise ValueError('repeat_max_runs 必须大于 0，或设为 None')

    original_epochs = config.epochs
    original_work_dir = config.work_dir
    original_only_test = config.only_test_and_save_figs
    config.only_test_and_save_figs = False

    try:
        run_index = 1
        while max_runs is None or run_index <= int(max_runs):
            config.epochs = block_epochs
            config.work_dir = _new_work_dir(config, run_index)

            print(
                f'\n#----------Repeated training {run_index}----------#\n'
                f'epochs: {block_epochs}, target test mIoU: {stop_miou:.4f}\n'
                f'result directory: {config.work_dir}'
            )

            metrics = train_main(config, return_test_metrics=True)
            if not isinstance(metrics, dict) or 'miou' not in metrics:
                raise RuntimeError(
                    'train.py 未返回测试 mIoU，请确认使用的是当前版本的 train.py 和 engine.py'
                )

            miou = float(metrics['miou'])
            print(
                f'repeated training {run_index} finished: '
                f'test mIoU={miou:.6f}, target={stop_miou:.6f}'
            )

            if miou > stop_miou:
                print(
                    f'#----------Stop: test mIoU {miou:.6f} > '
                    f'{stop_miou:.6f}----------#'
                )
                return metrics

            run_index += 1

        print(f'#----------Reached repeat_max_runs={max_runs}----------#')
        return metrics
    finally:
        config.epochs = original_epochs
        config.work_dir = original_work_dir
        config.only_test_and_save_figs = original_only_test


if __name__ == '__main__':
    main(setting_config)
