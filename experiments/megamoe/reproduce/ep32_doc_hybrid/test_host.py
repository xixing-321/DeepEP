"""Host-only tests; optional replay of the immutable historical32-rank archive."""
import argparse
import ast
import copy
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

import repro

SOURCE = None
ARCHIVE = None


def published_report():
    x = json.loads(repro.RESULT.read_text())
    return dict(ep=32, dtype='w8a8', mask=20, ranks=x['ranks'], mfu_pct=x['mfu_pct'],
                **{k: {s: x['metrics'][k][s]['p50_ms'] for s in repro.IMAGES} for k in ('kernel_ms', 'event_ms')})


class HostTests(unittest.TestCase):
    def test_published_samples_and_negative_cases(self):
        golden = json.loads(repro.RESULT.read_text())
        report = published_report()
        x = repro.verify_report(report, golden)
        self.assertAlmostEqual(x['mfu_pct']['forward'], 82.50454869852084)
        self.assertAlmostEqual(x['mfu_pct']['backward'], 89.38833294297304)
        for fault in ('rank', 'digest', 'sample', 'mfu'):
            bad = copy.deepcopy(report)
            if fault == 'rank': bad['ranks'].pop()
            if fault == 'digest': bad['ranks'][0]['sha256']['y'] = '0' * 64
            if fault == 'sample': bad['ranks'][0]['kernel_ms']['forward'].pop()
            if fault == 'mfu': bad['mfu_pct']['forward'] = 90.0
            with self.assertRaises(RuntimeError, msg=fault):
                repro.verify_report(bad, golden)

    def test_frozen_closures_and_actual_names(self):
        if SOURCE is None:
            self.skipTest('--source needed for frozen-document tests')
        repro.check_source(SOURCE)
        original, generated = repro.document_body(SOURCE), repro.script(SOURCE)
        def functions(text):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(text))
                    if isinstance(n, ast.FunctionDef)}
        self.assertEqual(functions(original), functions(generated))
        self.assertIn("backward='mega_moe_w8a8_backward_tuned'", generated)
        self.assertNotIn("forward='mega_moe_w8a8_training_forward_tuned'", generated)
        self.assertIn('SimpleNamespace(warmup=2, loops=12', generated)
        self.assertLess(generated.index('_ep32_reference(_ep32_ctx'), generated.index('measured = bench.profile_calls'))
        compile(generated, 'generated_p1', 'exec')

    def test_real32_rank_raw_replay_and_fallback_rejection(self):
        if SOURCE is None or ARCHIVE is None:
            self.skipTest('--source and --archive needed for real raw replay')
        with tarfile.open(ARCHIVE) as tar, tempfile.TemporaryDirectory() as temp:
            prefix = 'observations/ep32-doc-hybrid-mask20-r02/document/'
            report = json.load(tar.extractfile(prefix + 'report.json'))
            rows = {r['rank']: r for r in report['ranks']}
            for rank in range(32):
                path = Path(temp) / f'rank-{rank}-profiler.json'
                path.write_bytes(tar.extractfile(prefix + path.name).read())
                path.with_suffix('.intervals.json').write_bytes(tar.extractfile(prefix + path.with_suffix('.intervals.json').name).read())
                intervals = repro.trace_gate(path, SOURCE)
                for scope in repro.IMAGES:
                    self.assertEqual(rows[rank]['kernel_ms'][scope], [d / 1000 for _, d in intervals[scope]])
            trace = json.loads(path.read_bytes())
            events = trace if isinstance(trace, list) else trace['traceEvents']
            event = next(e for e in events if 'mega_moe_w8a8_training_forward' in e.get('name', '') and
                         e.get('args', {}).get('Task Type', '').startswith('KERNEL'))
            event['name'] += '_tuned'
            path.write_text(json.dumps(trace))
            with self.assertRaisesRegex(RuntimeError, 'wrong image'):
                repro.trace_gate(path, SOURCE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args()
    SOURCE, ARCHIVE = args.source, args.archive
    unittest.main(argv=['test_host'], verbosity=2)
