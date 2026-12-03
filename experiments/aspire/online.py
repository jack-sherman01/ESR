"""Explicit setup and durable execution of paired online ESR experiments."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main(args):
    from esrb.runtime import online_natural as online
    root = args.root.resolve()
    # All physical/model calls use the isolated implementation, not a live checkout.
    if args.action != 'init' and Path(online.__file__).resolve() != root / 'implementation/esrb/runtime/online_natural.py':
        env = dict(os.environ, ESR_PROJECT_ROOT=str(root / 'implementation'))
        command = [sys.executable, '-B', '-m', 'esrb', 'aspire', 'online', args.action, '--root', str(root)]
        return subprocess.run(command, cwd=root / 'implementation', env=env).returncode
    if args.action == 'init':
        from .scenes import get_scene
        result = online.freeze(root, scene_specs={task: get_scene(task) for task in online.TASKS},
                               pairs=args.pairs, candidates=args.candidates, model=args.model,
                               gpus=args.gpus, workers=args.workers, ik_urls=args.ik_urls)
    elif args.action == 'preflight':
        result = online.preflight(root)
    elif args.action in {'drive', 'resume'}:
        result = online.run(root)
    elif args.action == 'report':
        from esrb.tools.analysis.online_natural import report
        result = report(root)
    else:
        result = online.campaign_status(root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(result.get('status') == 'BLOCKED')


def add_parser(tasks):
    actions = tasks.add_parser('online', help='Matched task-only / online ESR evolution').add_subparsers(dest='action', required=True)
    for action in ['init', 'preflight', 'drive', 'resume', 'status', 'report']:
        leaf = actions.add_parser(action)
        leaf.set_defaults(_module='experiments.aspire.online', _route=['aspire', 'online', action], _leaf=leaf)
        leaf.add_argument('--root', type=Path, required=True)
        if action == 'init':
            leaf.add_argument('--pairs', type=int, default=3)
            leaf.add_argument('--candidates', type=int, default=50)
            leaf.add_argument('--model', default='gpt-6.1-sol')
            leaf.add_argument('--workers', type=int, default=8)
            leaf.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
            leaf.add_argument('--ik-urls', nargs='+', default=['http://127.0.0.1:8140', 'http://127.0.0.1:8141'])
