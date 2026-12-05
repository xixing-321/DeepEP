"""Pinned P1 EP32 reproduction; host verification does not import Torch."""
import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

TOOLS = Path(__file__).resolve().parents[4]
SOURCE_SHA = '0e43d83936c1eb87cc5f3594281e37ff4d828bda'
DOCUMENT = 'docs/train-w8a8-notes/P1-EP32训练性能复现.md'
DOCUMENT_HASH = '9cf1594746a5140b7d07420b66700d4b38e9e2822a137a3a3a1eb7d6909c9356'
RESULT = TOOLS / 'experiments/megamoe/docs/ep32_doc_forward_merged_backward_result.json'
OUTPUTS = {'y', 'counts', 'dx', 'dtopk_weights', 'dw1', 'dw2', 'shared_dw1', 'shared_dw2'}
POLICY = dict(INDEPENDENT_SCALE=1, WEIGHT_PREFETCH=1, WEIGHT_ORDER=0,
              FORWARD_ORDER=0, PERSISTENT_WGRAD=0, DATA_STAGES=3,
              SCALE_K_BLOCKS=16, EP16_B7=0, EP16_B7_TRANSPORT_MASK=-1,
              EP16_B7_UNPERMUTE=0, EP16_B7_DW1_OWNER_ROTATE=0, EP32_B7=1,
              EP32_B7_TRANSPORT_MASK=22, EP32_B7_UNPERMUTE=1,
              EP32_B7_DW1_OWNER_ROTATE=1)
IMAGES = dict(forward='mega_moe_w8a8_training_forward',
              backward='mega_moe_w8a8_backward_tuned')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()


def file_id(path):
    path = Path(path).resolve(strict=True)
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)


def check_source(source):
    require(git(source, 'rev-parse', 'HEAD') == SOURCE_SHA, 'checkout the measured SHA, not PR tip/latest upstream')
    require(not git(source, 'status', '--porcelain', '--untracked-files=no'), 'tracked source changes')


def identity(source):
    """CPU imports/provenance only; no set_device or SHMEM initialization."""
    check_source(source)
    import torch
    import torch_npu
    import deep_ep
    from deep_ep._native import require_native
    from deep_ep_experimental.megamoe.api import _extension
    core, native = require_native('EP32 reproduction identity'), _extension()
    info_path = Path(deep_ep.__file__).parent / '_build_info.json'
    info = json.loads(info_path.read_text())
    tree = ast.parse((source / 'build_support.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'source_fingerprint')
    scope = dict(ROOT=source, hashlib=hashlib)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'source_fingerprint', 'exec'), scope)
    require(info['source_sha256'] == scope['source_fingerprint'](), 'installed wheel/source fingerprint mismatch')
    require(torch.__version__ == '2.10.0+cpu' and torch_npu.__version__ == '2.10.0.post7', 'use the measured Torch/NPU stack')
    require(sys.version_info[:2] == (3, 12), 'use Python3.12')
    m = info['megamoe']
    require(m['torch'] == torch.__version__ and m['torch_npu'] == torch_npu.__version__, 'framework/build mismatch')
    require(native.api_protocol == 12 and not native.timer_enabled, 'wrong protocol/Timer image')
    require(m['enabled'] and m['udma'] and m['bench_launch_barrier'] and
            not m['timer'] and not m['timer_detail'] and
            str(m.get('bf16_forward_schedule', 0)) == '0', 'wrong compiled capabilities')
    require({k: int(v) for k, v in m['w8a8_tuning'].items()} == POLICY and
            str(m['w8a8_pipelined_unpermute']) == '0', 'wrong compiled EP32 policy')
    lock = json.loads((source / 'dependencies.lock.json').read_text())
    require(info['shmem']['revision'] == lock['shmem']['revision'] and
            m['catlass'] == lock['megamoe']['catlass_revision'], 'dependency lock mismatch')
    cann = Path(os.environ['ASCEND_HOME_PATH']).resolve(strict=True)
    versions = dict(x.split('=', 1) for x in (cann / 'compiler/version.info').read_text().splitlines() if '=' in x)
    require(info['cann']['version'] == versions['Version'] == '9.2.0', 'CANN9.2.0 required')
    value = dict(source_sha=SOURCE_SHA, source_fingerprint=info['source_sha256'],
                 torch=torch.__version__, torch_npu=torch_npu.__version__, cann='9.2.0',
                 build=info, native=file_id(native.__file__), core=file_id(core.__file__),
                 kernel=file_id(Path(native.__file__).with_name('libmegamoe_kernel.so')),
                 build_info=file_id(info_path), python_sources={})
    maps = Path('/proc/self/maps').read_text()
    for name in ('native', 'core', 'kernel'):
        require(value[name]['path'] in maps, 'expected library is not actually mapped: ' + name)
        require(Path(value[name]['path']).is_relative_to(Path(sys.prefix).resolve()), 'use the private installed venv')
    kernels = {line.split()[-1] for line in maps.splitlines() if line.split()[-1].endswith('/libmegamoe_kernel.so')}
    require(kernels == {value['kernel']['path']}, 'duplicate device library')
    for name, rel in {
        'deep_ep._runtime': 'deep_ep/_runtime.py', 'deep_ep._store': 'deep_ep/_store.py',
        'deep_ep_experimental.megamoe.api': 'experiments/megamoe/python/deep_ep_experimental/megamoe/api.py',
        'deep_ep_experimental.megamoe._w8a8': 'experiments/megamoe/python/deep_ep_experimental/megamoe/_w8a8.py',
    }.items():
        path = Path(importlib.import_module(name).__file__)
        require(path.read_bytes().replace(b'\r\n', b'\n') ==
                (source / rel).read_bytes().replace(b'\r\n', b'\n'), 'installed Python/source mismatch: ' + name)
        value['python_sources'][name] = file_id(path)
    return value


def document_body(source):
    raw = (source / DOCUMENT).read_bytes().replace(b'\r\n', b'\n')
    require(hashlib.sha256(raw).hexdigest() == DOCUMENT_HASH, 'frozen document mismatch')
    return raw.decode().split('<summary>p1_ep32_repro.py</summary>', 1)[1].split('```python\n', 1)[1].split('\n```', 1)[0] + '\n'


def script(source):
    text = document_body(source)
    patches = [
        ("dtype = sys.argv[1]", "require(__debug__, 'do not use python -O')\nrequire(sys.argv[1:] == ['w8a8','20'], 'explicit w8a8 mask20 required')\ndtype = sys.argv[1]"),
        ("assert (C.bf16_default_udma_stages, C.w8a8_default_udma_stages) == (19, 16)",
         "assert (C.bf16_default_udma_stages, C.w8a8_default_udma_stages) == (19, 16)\n_ep32_ctx = _ep32_preflight(repo)"),
        ("names = dict(forward='mega_moe_bf16_forward' if bf16 else 'mega_moe_w8a8_training_forward',\n                     backward='mega_moe_bf16_backward' if bf16 else 'mega_moe_w8a8_backward')",
         "names = dict(forward='mega_moe_w8a8_training_forward',\n                     backward='mega_moe_w8a8_backward_tuned')"),
        ("        profile = root / f'rank-{rank}-profiler.json'",
         "        _ep32_reference(_ep32_ctx, world, rank, hashes)\n\n        profile = root / f'rank-{rank}-profiler.json'"),
        ('        measured = bench.profile_calls(forward, backward, names, args, profile, cpu_group)',
         '        measured = bench.profile_calls(forward, backward, names, args, profile, cpu_group)\n        _ep32_trace(profile)'),
        ('        row = dict(rank=rank, sha256=hashes, kernel_ms=measured, event_ms=events)',
         '        _ep32_postflight(_ep32_ctx)\n        row = dict(rank=rank, sha256=hashes, kernel_ms=measured, event_ms=events)'),
    ]
    for before, after in patches:
        require(text.count(before) == 1, 'ambiguous document insertion: ' + before)
        text = text.replace(before, after)
    return text


def preflight(source):
    rank, local, node = (int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'NODE_RANK'))
    require(os.environ['WORLD_SIZE'] == '32' and os.environ['LOCAL_WORLD_SIZE'] == '8' and
            0 <= node < 4 and 0 <= local < 8 and rank == node * 8 + local, 'rank mapping mismatch')
    value = identity(source)
    value.update(rank=rank, local_rank=local, node_rank=node, runtime_mask=20,
                 backward_kernel_mask=22, tools=file_id(__file__), reference=file_id(RESULT))
    root = Path(os.environ['P1_OUTPUT'])
    write_new(root / 'identity' / f'rank-{rank}-pre.json', value)
    return dict(source=source, root=root, rank=rank, identity=value)


def reference_gate(context, world, rank, hashes):
    golden = json.loads(RESULT.read_text())['ranks']
    expected = next(row['sha256'] for row in golden if row['rank'] == rank)
    require(set(hashes) == OUTPUTS, 'eight output digests required')
    rows = world.all_gather(dict(rank=rank, equal=hashes == expected), 'portable_hybrid_bitwise')
    require(sorted(r['rank'] for r in rows) == list(range(32)) and all(r['equal'] for r in rows),
            '256 bitwise comparisons failed; timing must not be accepted')
    write_new(context['root'] / 'identity' / f'rank-{rank}-bitwise.json', dict(ranks=32, hashes=256, passed=True))


def trace_gate(path, source=None):
    trace = json.loads(Path(path).read_bytes())
    events = trace if isinstance(trace, list) else trace['traceEvents']
    kernels = [e for e in events if e.get('ph') == 'X' and e.get('args', {}).get('Task Type', '').startswith('KERNEL')]
    for scope, image in IMAGES.items():
        rows = [e for e in kernels if image.removesuffix('_tuned') in e.get('name', '')]
        require(len(rows) == 14 and all(image in e['name'] and
                ('_tuned' in e['name']) == image.endswith('_tuned') for e in rows), scope + ': wrong image/fallback/call count')
    intervals = json.loads(Path(path).with_suffix('.intervals.json').read_text())
    require(all(len(intervals[k]) == 12 for s in IMAGES for k in (s, s + '_barrier_gap_us')), '12 intervals/barrier gaps required')
    source = Path(source or os.environ['DEEPEP_REPO'])
    spec = importlib.util.spec_from_file_location('pinned_ep32_bench', source / 'experiments/megamoe/tests/training_kernel_benchmark.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.extract_intervals(trace, IMAGES, 2, 12, 'device') == intervals, 'raw profiler/interval mismatch')
    return intervals


def postflight(context):
    before = context['identity']
    after = identity(context['source'])
    require(all(after[k] == before[k] for k in after), 'identity changed during execution')
    require(file_id(__file__) == before['tools'] and file_id(RESULT) == before['reference'], 'reproduction tools/reference changed')
    write_new(context['root'] / 'identity' / f"rank-{context['rank']}-post.json", before)


def verify_report(report, golden):
    require(report['ep'] == 32 and report['dtype'] == 'w8a8' and report['mask'] == 20, 'wrong shape/dtype/mask')
    rows = sorted(report['ranks'], key=lambda r: r['rank'])
    refs = {r['rank']: r['sha256'] for r in golden['ranks']}
    require([r['rank'] for r in rows] == list(range(32)), '32 ranks required')
    require(all(set(r['sha256']) == OUTPUTS and r['sha256'] == refs[r['rank']] for r in rows), '256 output digests mismatch')
    result = dict(bitwise_hashes=256, ranks=32, shared_expert=True, metrics={})
    for kind in ('kernel_ms', 'event_ms'):
        result['metrics'][kind] = {}
        for scope in IMAGES:
            require(all(len(r[kind][scope]) == 12 and all(math.isfinite(v) and v > 0 for v in r[kind][scope]) for r in rows), '12 finite positive samples required')
            maxima = [max(r[kind][scope][i] for r in rows) for i in range(12)]
            p50 = median(maxima)
            require(math.isclose(p50, report[kind][scope], rel_tol=1e-12), 'report/max32 P50 mismatch')
            result['metrics'][kind][scope] = dict(p50_ms=p50, p95_ms=sorted(maxima)[math.ceil(.95 * 12) - 1], per_call_max_ms=maxima)
    flops = 6 * 4096 * 7168 * 2560 * 9
    result['mfu_pct'] = {s: 100 * flops * n / (864e12 * result['metrics']['kernel_ms'][s]['p50_ms'] / 1000)
                         for s, n in (('forward', 1), ('backward', 2))}
    require(all(math.isclose(result['mfu_pct'][s], report['mfu_pct'][s], rel_tol=1e-12) for s in IMAGES), 'report MFU mismatch')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'identity', 'verify', 'verify-published'))
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    require(__debug__, 'do not use Python optimization')
    if args.action == 'verify-published':
        x = json.loads(RESULT.read_text())
        report = dict(ep=32, dtype='w8a8', mask=20, ranks=x['ranks'], mfu_pct=x['mfu_pct'],
                      **{k: {s: x['metrics'][k][s]['p50_ms'] for s in IMAGES} for k in ('kernel_ms', 'event_ms')})
        print(json.dumps(dict(scope='published historical samples only; no new device run', **verify_report(report, x))))
    elif args.action == 'verify':
        require(args.output is not None, '--output must point to a completed RUN directory')
        require(args.source is not None, '--source required for pinned raw-trace replay')
        check_source(args.source.resolve())
        root = args.output / 'document'
        report = json.loads((root / 'report.json').read_text())
        result = verify_report(report, json.loads(RESULT.read_text()))
        for rank in range(32):
            pre = json.loads((root / 'identity' / f'rank-{rank}-pre.json').read_text())
            post = json.loads((root / 'identity' / f'rank-{rank}-post.json').read_text())
            require(pre == post and pre['source_sha'] == SOURCE_SHA and pre['rank'] == rank, 'pre/post/source mismatch')
            require(json.loads((root / 'identity' / f'rank-{rank}-bitwise.json').read_text())['passed'], 'bitwise gate missing')
            intervals = trace_gate(root / f'rank-{rank}-profiler.json', args.source)
            row = next(r for r in report['ranks'] if r['rank'] == rank)
            require(all(row['kernel_ms'][s] == [duration / 1000 for _, duration in intervals[s]] for s in IMAGES), 'raw profiler/report samples mismatch')
            for name in ('native', 'core', 'kernel', 'build_info'):
                require(pre[name]['sha256'] == json.loads((root / 'identity' / 'rank-0-pre.json').read_text())[name]['sha256'], 'rank library mismatch')
        for node in range(4):
            require((args.output / f'node-{node}/exitcode').read_text().strip() == '0', 'four successful node exits required')
        write_new(args.output / 'verified.json', dict(source_sha=SOURCE_SHA, full_regression='NOT_RUN', formal_ABBA='NOT_RUN', **result))
        print(json.dumps(result))
    else:
        require(args.source is not None, '--source required')
        source = args.source.resolve(strict=True)
        if args.action == 'identity':
            value = identity(source)
            if args.output:
                write_new(args.output, value)
            print(json.dumps({k: value[k] for k in ('source_sha', 'source_fingerprint', 'native', 'kernel')}))
        else:
            require(args.output is not None, '--output required')
            os.environ['DEEPEP_REPO'] = str(source)
            os.environ['P1_OUTPUT'] = str(args.output.resolve() / 'document')
            sys.argv = ['p1_ep32_hybrid.py', 'w8a8', '20']
            namespace = dict(__name__='__main__', require=require, _ep32_preflight=preflight,
                             _ep32_reference=reference_gate, _ep32_trace=trace_gate, _ep32_postflight=postflight)
            exec(compile(script(source), 'frozen_p1_ep32_hybrid', 'exec'), namespace)


if __name__ == '__main__':
    main()
