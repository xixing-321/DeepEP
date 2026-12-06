"""Exercise the launcher's embedded loader without Torch, an SDK or devices."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import pytest


SCRIPT = Path(__file__).resolve().parents[2] / 'experiments/megamoe/scripts/run_p1_ep64.sh'


def embedded(name):
    return SCRIPT.read_text(encoding='utf-8').split(
        f'cat > "$local_work/{name}.py" <<\'PY\'\n', 1)[1].split('\nPY\n', 1)[0]


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    prefix = tmp_path / 'venv'
    repo = tmp_path / 'source'

    def module(name, relative):
        result = ModuleType(name)
        path = prefix / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        result.__file__ = str(path)
        return result

    deep_ep = module('deep_ep', 'deep_ep/__init__.py')
    core = module('deep_ep._C', 'deep_ep/_C.so')
    native = ModuleType('deep_ep._native')
    mega = ModuleType('deep_ep_experimental.megamoe')
    ext = module('megamoe', 'deep_ep_experimental/megamoe/_C.so')
    ext.w8a8_dispatch_pair = False
    ext.timer_enabled = False
    kernel = Path(ext.__file__).with_name('libmegamoe_kernel.so')
    kernel.write_bytes(b'device kernel')
    state = SimpleNamespace(prefix=prefix, repo=repo, deep_ep=deep_ep, core=core,
                            ext=ext, kernel=kernel, events=[],
                            maps=f'0-1 r-xp 0 00:00 1 {kernel.as_posix()}\n')

    def require_native(operation):
        assert str(repo) not in sys.path, 'core must load before adding source paths'
        state.events.append('core')
        return core

    def get_extension(name):
        if name != '_C':
            raise AttributeError(name)
        assert 'core' in state.events, 'core must load before MegaMoE'
        state.events.append('megamoe')
        return ext

    native.require_native = require_native
    mega.__getattr__ = get_extension
    for name, value in {'torch_npu': ModuleType('torch_npu'), 'deep_ep': deep_ep,
                        'deep_ep._native': native, 'deep_ep_experimental': ModuleType('deep_ep_experimental'),
                        'deep_ep_experimental.megamoe': mega}.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(sys, 'prefix', str(prefix))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.delenv('P1_EXPECT_PAIR', raising=False)
    read_text = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda path, *a, **kw:
                        state.maps if path.as_posix() == '/proc/self/maps' else read_text(path, *a, **kw))
    loader = ModuleType('p1_identity')
    exec(compile(embedded('p1_identity'), str(SCRIPT), 'exec'), loader.__dict__)
    monkeypatch.setitem(sys.modules, 'p1_identity', loader)
    state.load = loader.load_wheel
    return state


@pytest.mark.parametrize('expected,actual,mode', [(None, False, 'perf'), ('0', False, 'perf'),
                                               ('1', True, 'perf'), ('1', True, 'timer')])
def test_valid_identity(wheel, monkeypatch, capsys, expected, actual, mode):
    if expected is not None:
        monkeypatch.setenv('P1_EXPECT_PAIR', expected)
    wheel.ext.w8a8_dispatch_pair = actual
    wheel.ext.timer_enabled = mode == 'timer'
    assert wheel.load(mode) is wheel.ext
    identity = json.loads(capsys.readouterr().out.split('P1_NATIVE_IDENTITY ', 1)[1])
    assert identity['expected_pair'] == expected
    assert identity['megamoe_kernel']['sha256'] == hashlib.sha256(b'device kernel').hexdigest()
    assert wheel.events[0] == 'core'


def test_unset_pair_accepts_older_wheel(wheel):
    del wheel.ext.w8a8_dispatch_pair
    assert wheel.load('perf') is wheel.ext


@pytest.mark.parametrize('expected', ['', '2', '1'])
def test_bad_pair_rejected(wheel, monkeypatch, expected):
    monkeypatch.setenv('P1_EXPECT_PAIR', expected)
    with pytest.raises(RuntimeError, match='P1_EXPECT_PAIR|Wrong dispatch_pair'):
        wheel.load('perf')


def test_requested_pair_requires_capability(wheel, monkeypatch):
    del wheel.ext.w8a8_dispatch_pair
    monkeypatch.setenv('P1_EXPECT_PAIR', '0')
    with pytest.raises(RuntimeError, match='Wrong dispatch_pair'):
        wheel.load('perf')


@pytest.mark.parametrize('mode,timer', [('perf', True), ('timer', False), ('unknown', False)])
def test_timer_mismatch_rejected(wheel, mode, timer):
    wheel.ext.timer_enabled = timer
    with pytest.raises(RuntimeError, match='Wrong Timer'):
        wheel.load(mode)


@pytest.mark.parametrize('name', ['deep_ep', 'core', 'ext'])
def test_source_package_or_native_path_rejected(wheel, name):
    getattr(wheel, name).__file__ = str(wheel.repo / 'wrong.so')
    with pytest.raises(RuntimeError, match='Wrong installed'):
        wheel.load('perf')
    if name == 'deep_ep':
        assert not wheel.events  # Reject a source package before loading its core.


@pytest.mark.parametrize('kind', ['missing', 'external', 'duplicate', 'deleted'])
def test_loaded_device_library_rejected(wheel, kind):
    external = f'0-1 r-xp 0 00:00 1 {(wheel.repo / wheel.kernel.name).as_posix()}\n'
    wheel.maps = {'missing': '', 'external': external, 'duplicate': wheel.maps + external,
                  'deleted': wheel.maps.rstrip() + ' (deleted)\n'}[kind]
    with pytest.raises(RuntimeError, match='MegaMoE kernel'):
        wheel.load('perf')


def test_worker_preloads_before_training_changes_sys_path(wheel, monkeypatch):
    for key, value in {'WORLD_SIZE': '64', 'LOCAL_WORLD_SIZE': '8', 'RANK': '0',
                       'P1_DEEPEP_REPO': str(wheel.repo), 'P1_WHEEL_MODE': 'perf'}.items():
        monkeypatch.setenv(key, value)

    def training(path, run_name):
        assert wheel.events[0] == 'core' and 'megamoe' in wheel.events
        assert str(wheel.repo) in sys.path
        assert path.endswith('run_training.py') and run_name == '__main__'
        sys.path.insert(0, str(wheel.repo))
        import deep_ep
        assert Path(deep_ep.__file__).is_relative_to(wheel.prefix)
        wheel.events.append('training')

    monkeypatch.setattr(runpy, 'run_path', training)
    exec(compile(embedded('worker'), str(SCRIPT), 'exec'), {})
    assert wheel.events[-1] == 'training'
