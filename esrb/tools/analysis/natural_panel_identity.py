"""Independent, phase-separated model and initial-state expectations.

TwoArmHandover randomizes the native hammer model with the reset seed. It is
incorrect to compare every hidden seed to the development seed-1 XML hash.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

from esrb.runtime.io import digest, fingerprint, read


def model_family(xml, task):
    tree = ET.fromstring(xml)
    if task == 'two-arm-handover':
        body = tree.find(".//body[@name='hammer_root']")
        # Robosuite names the hammer body "hammer_root" in this frozen model.
        if body is None:
            raise ValueError('Frozen hammer body absent')
        names = {f'hammer_{part}{suffix}' for part in ['handle', 'head', 'neck', 'face', 'claw']
                 for suffix in ['', '_vis']}
        geoms = [g for g in body.findall('geom') if g.get('name') in names]
        if {g.get('name') for g in geoms} != names:
            raise ValueError('Frozen hammer geometry set changed')
        for geom in geoms:
            for name in ['size', 'pos', 'friction', 'density']:
                if name in geom.attrib:
                    geom.set(name, 'NATIVE_SEED_RANDOMIZED')
    elif task == 'wipe':
        names = {f'contact{i}_main' for i in range(100)}
        bodies = [b for b in tree.iter('body') if b.get('name') in names]
        if {b.get('name') for b in bodies} != names:
            raise ValueError('Frozen Wipe stain bodies changed')
        for body in bodies:
            position = body.get('pos', '').split()
            if len(position) != 3:
                raise ValueError('Invalid Wipe stain position')
            # Native stain XY placement belongs to the sampled initial state;
            # preserve height, geometry, contact masks and robot identity.
            body.set('pos', 'NATIVE_SEED_X NATIVE_SEED_Y ' + position[2])
    return fingerprint(ET.tostring(tree, encoding='unicode'))


def expected_identity(root, job, config):
    root = Path(root)
    protocol = read(root / 'protocol.json')
    if protocol.get('initial_identity_policy') != 'independent-per-seed-probe-v1':
        return dict(model_sha256=config['expected_model_sha256'], initial_state_id=None)
    if job['phase'] == 'reference':
        seal = read(root / 'decisions-seal.json')
        if digest(root / 'decisions.json') != seal['decisions_sha256'] or digest(root / 'freeze.json') != seal['freeze_sha256']:
            raise ValueError('Reference probe requires sealed gate decisions')
    path = root / 'initial-probes' / job['phase'] / config['scene']['key'] / str(job['seed']) / 'probe-seal.json'
    value = read(path)
    if (value['freeze_sha256'] != digest(root / 'freeze.json') or value['phase'] != job['phase']
            or value['seed'] != job['seed'] or value['task'] != config['scene']['key']):
        raise ValueError('Initial probe identity mismatch')
    for name, expected in value['evidence'].items():
        p = root / name
        if not p.resolve().is_relative_to(root.resolve()) or digest(p) != expected:
            raise ValueError('Initial probe evidence changed: ' + name)
    return dict(model_sha256=value['model_sha256'], initial_state_id=value['initial_state_id'],
                probe_sha256=digest(path))
