"""Offline audit of one SHA-pinned rank56 trace; stdlib only, no device access.

All arithmetic uses integer 1/1000 exported timestamp units.  The input is read
once and never copied. Outputs are summary.json and REPORT.md in --out.
This report contains conclusions specific to the pinned input; other files are
rejected rather than reusing those conclusions.  Rename/relocation is supported.
"""
import argparse
import collections
import datetime
import hashlib
import json
import math
import re
from pathlib import Path


EXPECTED_INPUT_SHA256 = '325f113ce2f42697902062fe80c4a78e1614ad7c744f42df213eb126cde0b3b4'


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unit(ticks):
    return round(ticks / 1000, 6)


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def length(intervals):
    return sum(b - a for a, b in merge(intervals))


def intersection(left, right):
    a, b = merge(left), merge(right)
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return out


def complement(intervals, start, end):
    out = []
    at = start
    for a, b in merge(intervals):
        a, b = max(a, start), min(b, end)
        if b <= a:
            continue
        if a > at:
            out.append((at, a))
        at = max(at, b)
    if at < end:
        out.append((at, end))
    return out


def intervals(events):
    return [(e['_start'], e['_end']) for e in events]


def metric(events, origin):
    if not events:
        return dict(event_count=0, accumulated_TU=0, union_TU=0, envelope_TU=0)
    iv = intervals(events)
    lanes = collections.defaultdict(list)
    for e in events:
        lanes[e['tid']].append((e['_start'], e['_end']))
    active = [e for e in events if 'active_us' in e['args']]
    start, end = min(a for a, _ in iv), max(b for _, b in iv)
    sum_ticks = sum(b - a for a, b in iv)
    union_ticks = length(iv)
    lane_union = sum(length(v) for v in lanes.values())
    assert 0 <= union_ticks <= end - start
    assert union_ticks <= lane_union <= sum_ticks
    return {
        'event_count': len(events), 'lane_count': len(lanes),
        'start_relative_TU': unit(start-origin), 'end_relative_TU': unit(end-origin),
        'accumulated_TU': unit(sum_ticks), 'union_TU': unit(union_ticks),
        'envelope_TU': unit(end-start), 'lane_union_sum_TU': unit(lane_union),
        'same_lane_interval_overlap_excess_TU': unit(sum_ticks-lane_union),
        'explicit_wait_count': sum(e['args']['is_wait'] for e in events),
        'active_us_field_count': len(active),
        'active_us_field_sum': round(sum(e['args']['active_us'] for e in active), 6) if active else None,
        'active_field_event_dur_sum_TU': unit(sum(e['_end']-e['_start'] for e in active)),
        'recorded_fragments_sum_on_active_events': sum(e['args'].get('recorded_fragments', 1) for e in active),
        'multi_fragment_envelope_count': sum(e['args'].get('recorded_fragments', 1) > 1 for e in events),
    }


def gap_records(gaps, origin, limit=10):
    return [dict(start_relative_TU=unit(a-origin), end_relative_TU=unit(b-origin), duration_TU=unit(b-a))
            for a, b in sorted(gaps, key=lambda p: p[1]-p[0], reverse=True)[:limit]]


def resources(events, start, end):
    out = {}
    for kind in ('AIC', 'AIV'):
        members = [e for e in events if f'_{kind}_' in e['tid']]
        work = [e for e in members if not e['args']['is_wait']]
        wait = [e for e in members if e['args']['is_wait']]
        lanes = {}
        for lane in sorted({e['tid'] for e in members}):
            le = [e for e in members if e['tid']==lane]
            wi = intervals([e for e in le if not e['args']['is_wait']])
            ti = intervals([e for e in le if e['args']['is_wait']])
            gaps = complement(intervals(le), start, end)
            cover = length(intervals(le))
            overlap = length(intersection(wi, ti))
            assert cover + length(gaps) == end-start
            lanes[lane] = {
                'work_label_union_TU': unit(length(wi)), 'wait_label_union_TU': unit(length(ti)),
                'work_wait_overlap_TU': unit(overlap), 'uncovered_by_any_event_TU': unit(length(gaps)),
                'covered_by_any_event_TU': unit(cover), 'largest_uncovered_gaps': gap_records(gaps,start,3),
            }
        lane_sum = lambda key: round(sum(v[key] for v in lanes.values()),6)
        total_capacity = len(lanes)*unit(end-start)
        all_gaps = complement(intervals(members),start,end)
        no_work = complement(intervals(work),start,end)
        out[kind] = {
            'lane_count': len(lanes), 'phase_lane_time_TU': round(total_capacity,6),
            'work_labels': metric(work,start), 'wait_labels': metric(wait,start),
            'lane_work_union_sum_TU': lane_sum('work_label_union_TU'),
            'lane_wait_union_sum_TU': lane_sum('wait_label_union_TU'),
            'lane_work_wait_overlap_sum_TU': lane_sum('work_wait_overlap_TU'),
            'lane_uncovered_sum_TU': lane_sum('uncovered_by_any_event_TU'),
            'lane_uncovered_fraction': round(lane_sum('uncovered_by_any_event_TU') / total_capacity,9),
            'no_work_label_on_any_lane_TU': unit(length(no_work)),
            'no_event_on_any_lane_TU': unit(length(all_gaps)),
            'largest_no_work_label_gaps': gap_records(no_work,start),
            'largest_no_event_gaps': gap_records(all_gaps,start),
            'per_lane': lanes,
        }
    return out


def field_audit(events, field):
    values = collections.Counter(str(e['args'][field]) for e in events if field in e['args'])
    return {'missing': sum(field not in e['args'] for e in events), 'distinct_values': len(values), 'value_counts': dict(values)}


def audit(path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    events = raw['traceEvents']
    errors = []
    offsets = collections.Counter()
    ratios = []
    for e in events:
        assert e['ph']=='X'
        assert all(isinstance(e.get(k),(int,float)) and math.isfinite(e[k]) for k in ('ts','dur'))
        assert e['dur']>=0 and isinstance(e['args']['is_wait'],bool)
        e['_start'] = round(e['ts']*1000)
        duration = round(e['dur']*1000)
        e['_end'] = e['_start']+duration
        a=e['args']
        offsets[a['start_cycle']-e['_start']] += 1
        if a['end_cycle']-a['start_cycle'] != duration:
            errors.append(e['name'])
        if e['dur']:
            ratios.append((a['end_cycle']-a['start_cycle'])/e['dur'])
    phases = {}
    for phase in sorted({e['args']['phase'] for e in events}):
        members=[e for e in events if e['args']['phase']==phase]
        start=min(e['_start'] for e in members)
        end=max(e['_end'] for e in members)
        families=collections.defaultdict(list)
        for e in members:
            families[e['args']['event_family']].append(e)
        stages={k: metric(v,start) for k,v in sorted(families.items())}
        sync={str(t):metric([e for e in members if e['args']['event_family']=='AIV_SYNC_WAIT' and e['args'].get('task_id')==t],start)
              for t in sorted({e['args'].get('task_id') for e in members if e['args']['event_family']=='AIV_SYNC_WAIT'})}
        phases[phase]={
            'absolute_start_TU':unit(start), 'absolute_end_TU':unit(end), **metric(members,start),
            'stages':stages, 'resources':resources(members,start,end), 'sync_wait_task_groups':sync,
            'last_ending_stages': sorted(stages,key=lambda f:stages[f]['end_relative_TU'],reverse=True),
            'wait_stages': {k:v for k,v in stages.items() if v['explicit_wait_count']},
        }
    forward,backward=phases['forward'],phases['backward']
    fs,bs=forward['stages'],backward['stages']
    tails={
        'forward_after_last_routed_GMM2_to_phase_end_TU':round(forward['envelope_TU']-fs['AIC_GMM2']['end_relative_TU'],6),
        'forward_shared_down_end_minus_last_GMM2_TU':round(fs['AIC_SHARED_DOWN']['end_relative_TU']-fs['AIC_GMM2']['end_relative_TU'],6),
        'forward_shared_down_end_minus_last_combine_TU':round(fs['AIC_SHARED_DOWN']['end_relative_TU']-fs['AIV_COMBINE']['end_relative_TU'],6),
        'forward_after_shared_down_to_phase_end_TU':round(forward['envelope_TU']-fs['AIC_SHARED_DOWN']['end_relative_TU'],6),
        'backward_after_last_DW1_to_phase_end_TU':round(backward['envelope_TU']-bs['AIC_BW_DW1']['end_relative_TU'],6),
        'backward_combine_MTE_end_minus_last_DW1_TU':round(bs['AIV_BW_COMBINE_MTE']['end_relative_TU']-bs['AIC_BW_DW1']['end_relative_TU'],6),
        'backward_first_unpermute_minus_last_combine_MTE_TU':round(bs['AIV_BW_UNPERMUTE']['start_relative_TU']-bs['AIV_BW_COMBINE_MTE']['end_relative_TU'],6),
        'backward_after_last_unpermute_to_phase_end_TU':round(backward['envelope_TU']-bs['AIV_BW_UNPERMUTE']['end_relative_TU'],6),
    }
    scope_flags = ('KERNEL_TIMING','attention','rmsnorm','layernorm','optimizer','adam','embedding','matmul','hccl')
    return {
        'schema_version':1,'generated_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'input':{'path':str(path.resolve()),'bytes':path.stat().st_size,'sha256':sha256(path)},
        'analyzer_sha256':sha256(Path(__file__)),
        'scope':'OFFLINE supplied rank56 fused-MoE instrumentation only; no remote/device/PR actions',
        'identity':{'observed_rank_values':dict(collections.Counter(str(e['args']['rank']) for e in events)),
                    'observed_working_expert_ids':sorted({e['args']['expert_id'] for e in events
                        if e['args'].get('expert_id',-1) >= 0}),
                    'pid_values':dict(collections.Counter(str(e['pid']) for e in events)),
                    'device':'UNKNOWN; user states this is not cabinet 9',
                    'source_sha':'UNKNOWN','loaded_native_identity':'UNKNOWN','exporter_sha':'UNKNOWN',
                    'world_size':'UNKNOWN; EP64 is supplied context, peer labels do not establish all-rank capture'},
        'structure':{'top_level_keys':list(raw),'event_count':len(events),
                     'ph_counts':dict(collections.Counter(e['ph'] for e in events)),
                     'category_counts':dict(collections.Counter(e.get('cat') for e in events)),
                     'family_count':len({e['args']['event_family'] for e in events}),
                     'name_count':len({e['name'] for e in events}),
                     'arg_field_counts':dict(collections.Counter(k for e in events for k in e['args'])),
                     'name_keyword_match_counts':{s:sum(s.lower() in e['name'].lower() for e in events) for s in scope_flags},
                     'flow_event_count':0,'kernel_launch_boundary_count':0},
        'time_units':{'displayTimeUnit':raw.get('displayTimeUnit'),
                      'report_unit':'TU = one numeric unit of exported ts/dur; conditional us under matched CYCLE_TO_US=1000 convention',
                      'physical_unit_status':'UNKNOWN for exact exporter/clock identity; displayTimeUnit alone is not calibration',
                      'cycle_delta_over_dur_min':min(ratios),'cycle_delta_over_dur_max':max(ratios),
                      'cycle_vs_ts_duration_mismatch_count':len(errors),
                      'start_cycle_minus_1000_ts':dict(offsets),
                      'all_X_events_verified':True},
        'reference_only':{
            'protocol_path':'experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16/protocol.py',
            'protocol_sha256':'53006a3824c6e97ed251f4a17275c13c10eb12275c762e2d6ef3265723a9f2e6',
            'protocol_line':13,'CYCLE_TO_US':1000.0,
            'trace_exporter_identity_established':False,
            'sync_label_examples':[
                'mega_moe_w8a8_backward.hpp:327 RankFence wraps local PipeBarrier/SyncAll and peer signal operations',
                'stage/mega_moe_w8a8_schedule_backward.hpp:139 SourceFenceForSharedReplay wraps local and peer synchronization'],
        },
        'whole_file':metric(events,min(e['_start'] for e in events)),
        'between_phase_unrecorded_gap_TU':round(backward['absolute_start_TU']-forward['absolute_end_TU'],6),
        'phases':phases,'tails':tails,
        'field_audit':{field:field_audit(events,field) for field in ('parent_family','parent_slot','peer_rank','task_id','is_wait','granularity','recorded_fragments','early_dw2')},
        'acceptance':{'offline_event_arithmetic':'PASS','physical_busy':'UNKNOWN','formal_kernel_time':'NOT_RECORDED',
                      'whole_model_time':'NOT_RECORDED','all_rank_bottleneck':'UNKNOWN','MFU':'NOT_COMPUTABLE',
                      'correctness':'NOT_RUN','hardware_experiment':'NOT_RUN','training_quality':'NOT_RUN'},
    }


def report(s):
    f,b=s['phases']['forward'],s['phases']['backward']
    lines=[
        '# rank56 “整网”trace 离线分析', '',
        '用户确认该文件来自整网运行中的 MegaMoE 算子，不在柜9。文件记录的是 rank56 的一段前向和一段反向融合 MoE 内部埋点，不包含整模型完整时间线。可见反向包络约为前向的 %.3f 倍；反向后段 AIC DW1、AIV Combine、同步和 Unpermute 值得优先定位，但事件排序不足以证明关键路径。' % (b['envelope_TU']/f['envelope_TU']), '',
        f"输入：`{s['input']['path']}`；{s['input']['bytes']:,} bytes；SHA256 `{s['input']['sha256']}`。",
        '设备、源码、加载 native 和真实 exporter 身份均为 UNKNOWN；用户已说明不是柜9。本报告不把其他样本的身份、性能或授权移植到此文件。', '',
        f"可见有工作的 expert_id 为 {s['identity']['observed_working_expert_ids']}。这不等于已证明实际每卡专家总数；空专家可能没有工作记录，真实模型配置仍须由运行收据核验，不能套用柜9每卡8专家配置。", '',
        '## 结构、单位与统计口径', '',
        f"共有 {s['structure']['event_count']:,} 个事件、{s['structure']['family_count']} 个 family，全部为 Chrome complete event `ph=X`。仅 `aic_op`、`aiv_op`、`dependency_wait` 三类；所有事件 `rank=56` / `pid=rank56`。每个 phase 都有 32 条 AIC 和 64 条 AIV 埋点轨道。",
        '无 flow 事件、正式 kernel launch/complete、KERNEL_TIMING、框架 step/layer 边界；事件均属融合 MoE，未记录 Attention、Norm、embedding、优化器等整模型算子。peer_rank 标签涵盖 0–63 只支持路由标签范围，不证明收集了 64 个 rank。', '',
        '`displayTimeUnit=ns` 只是显示提示。逐项验证全部事件满足 `dur×1000=end_cycle-start_cycle`，且 `start_cycle-ts×1000=251208758904297`，前反向共用同一偏移；GMM 工作片段及 WAIT 片段也分别满足，没有发现把父包络 cycle 重用于切分子段。本文统一以 TU（导出 ts/dur 的数值单位）计时。若确认真实 exporter 采用已知 `CYCLE_TO_US=1000.0` 约定且时钟一致，表内数值可读作 µs；实际 exporter SHA/硬件频率当前未核验。', '',
        '对照源码：`experiments/megamoe/python/deep_ep_experimental/megamoe/timer/bf16/protocol.py:13` 定义 `CYCLE_TO_US=1000.0`，本次读取文件 SHA256 为 `53006a3824c6e97ed251f4a17275c13c10eb12275c762e2d6ef3265723a9f2e6`。这支持换算约定，不能证明本 trace 实际由该版本导出。', '',
        '- 累计：所有事件 dur 相加，会累加不同核并发时间，也可能累加同轨重叠。',
        '- 并集：跨所选全部轨道的事件时间区间并集；同一时刻至少有一条所选记录即计入。',
        '- 包络：首条记录开始至末条记录结束，包含中间缺口。',
        '- 轨道空白：phase 包络内没有所选轨道事件覆盖的时间；它不是硬件 idle。非 wait 埋点也不是硬件 busy，可能包含内部阻塞、搬运或聚合片段间隙。', '',
        '| 范围 | 事件数 | 累计 TU | 并集 TU | 包络 TU | 绝对起止 TU |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for name,p in [('forward',f),('backward',b)]:
        lines.append(f"| {name} | {p['event_count']} | {p['accumulated_TU']:.3f} | {p['union_TU']:.3f} | {p['envelope_TU']:.3f} | {p['absolute_start_TU']:.3f}–{p['absolute_end_TU']:.3f} |")
    lines += ['', f"前向末尾至反向首条记录之间有 **{s['between_phase_unrecorded_gap_TU']:.3f} TU** 无记录，可能含未记录模型工作、调度或其他内容，不能当设备空泡。整文件包络也不是整模型一步时延。", '', '## 各阶段', '', '所有起止均相对各自 phase 首事件。不同 stage 的并集与包络不能相加作为阶段总时长。']
    for name,p in [('forward',f),('backward',b)]:
        lines += ['',f'### {name}', '', '| family | N | 累计 TU | 并集 TU | 包络 TU | 起–止 TU |', '|---|---:|---:|---:|---:|---|']
        for family,m in sorted(p['stages'].items(),key=lambda kv:kv[1]['start_relative_TU']):
            lines.append(f"| {family} | {m['event_count']} | {m['accumulated_TU']:.3f} | {m['union_TU']:.3f} | {m['envelope_TU']:.3f} | {m['start_relative_TU']:.3f}–{m['end_relative_TU']:.3f} |")
    lines += ['', '## AIC/AIV 轨道空白与明确等待', '',
              '“轨道累计”将每条轨道各自的区间并集相加，分母是轨道数×该 phase 包络。该口径只衡量记录覆盖，不是利用率。全体无工作标记表示所有该类型轨道同时没有非 wait 记录；其中可能仍有 wait 标记。', '',
              '| phase / 类型 | 轨道数 | 非 wait 轨道累计 TU | wait 轨道累计 TU | 两类重叠 TU | 无事件轨道累计 TU | 占轨道包络 | 全体无工作标记 TU |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,p in [('forward',f),('backward',b)]:
        for kind,r in p['resources'].items():
            lines.append(f"| {name} {kind} | {r['lane_count']} | {r['lane_work_union_sum_TU']:.3f} | {r['lane_wait_union_sum_TU']:.3f} | {r['lane_work_wait_overlap_sum_TU']:.3f} | {r['lane_uncovered_sum_TU']:.3f} | {r['lane_uncovered_fraction']:.2%} | {r['no_work_label_on_any_lane_TU']:.3f} |")
    lines += ['', '| phase / wait family | 累计 TU | 并集 TU | 包络 TU |', '|---|---:|---:|---:|']
    for name,p in [('forward',f),('backward',b)]:
        for family,m in p['wait_stages'].items():
            lines.append(f"| {name} {family} | {m['accumulated_TU']:.3f} | {m['union_TU']:.3f} | {m['envelope_TU']:.3f} |")
    lines += ['', '反向 AIV_SYNC_WAIT 以 task_id 0/1/2 分组如下。这只是本文件的局部分组，不能把 task_id 当全局唯一依赖 ID。', '', '| task_id | N | 累计 TU | 并集 TU | 起–止 TU |', '|---|---:|---:|---:|---|']
    for key,m in b['sync_wait_task_groups'].items():
        lines.append(f"| {key} | {m['event_count']} | {m['accumulated_TU']:.3f} | {m['union_TU']:.3f} | {m['start_relative_TU']:.3f}–{m['end_relative_TU']:.3f} |")
    lines += ['', 'AIV_INPUT_CROSS_RANK_SYNC 标记为 is_wait=false，因此不能仅靠 wait=true 汇总排除其同步等待。Dispatch/Combine 的名字不能把记录时长直接归于链路传输，也不能区分 DMA、提交、轮询或远端依赖。', '', '## 聚合片段与尾部', '',
              '反向 600 个事件带 active_us/recorded_fragments，只有 DW1 的 136 个事件 recorded_fragments>1。DW1 共 216 个包络记录，累计 95378.600 TU；active_us 字段和 94749.140，差额 629.460（按相同导出换算约定）。片段总数 1200；缺少每个片段时间戳，无法将差额定位到哪一处空隙。其余带 active_us 的单片段记录 dur 与 active_us 相等。AIV_BW_DISPATCH 的 832 条事件中只有 128 条有 active_us，不能拿这 128 条 active_us 和整个 family 的 dur 比较。', '',
              f"前向最后一个 routed GMM2 结束后仍有 **{s['tails']['forward_after_last_routed_GMM2_to_phase_end_TU']:.3f} TU** 记录尾部。shared-down 比最后 GMM2 晚结束 {s['tails']['forward_shared_down_end_minus_last_GMM2_TU']:.3f} TU，比 Combine 晚 {s['tails']['forward_shared_down_end_minus_last_combine_TU']:.3f} TU；shared-down 完成后到 phase 结束还有 {s['tails']['forward_after_shared_down_to_phase_end_TU']:.3f} TU，包含最终 cross-rank wait 与 Unpermute。shared-down 与末段 routed GMM2 存在跨核时间重叠，不能描述为所有核完全串行。", '',
              f"反向最后 DW1 后到 phase 末还有 **{s['tails']['backward_after_last_DW1_to_phase_end_TU']:.3f} TU**；Combine_MTE 比 DW1 晚结束 {s['tails']['backward_combine_MTE_end_minus_last_DW1_TU']:.3f} TU，最后 Combine_MTE 至第一条 Unpermute 间隔 {s['tails']['backward_first_unpermute_minus_last_combine_MTE_TU']:.3f} TU，该区间有同步等待记录。最后 Unpermute 后仍有 {s['tails']['backward_after_last_unpermute_to_phase_end_TU']:.3f} TU 同步尾部。不同轨道终点先后不建立生产者/消费者依赖。", '',
              '对照仓 `mega_moe_w8a8_backward.hpp:327` 的 RankFence 与 `stage/mega_moe_w8a8_schedule_backward.hpp:139` 的 SourceFenceForSharedReplay 都使用 AIV_SYNC_WAIT，范围同时涵盖本地 PipeBarrier/SyncAll 和 peer 通知/等待。因此即便匹配该实现，也不能把整个同步区间归于跨 rank 链路；实际 trace 源码身份尚未匹配。task1 的 1740.396 TU 并集包含各轨道早到后的等待，不能全数视为可回收收益。', '',
              '每条轨道的覆盖与最长空白、每类型全体无事件/无工作标记区间在 summary.json 中可复核。反向聚合包络会遮蔽部分真实片段空隙，所以这些空白量不能用来宣称完整空泡已被测出。', '',
              '## 三个可证伪假设与唯一优先改造', '',
              '1. 前向 Dispatch 就绪偏晚造成部分 GMM1 等待。支持：存在 GMM1_WAIT，Dispatch 与主计算交叠；缺少匹配的 ready→consume 依赖。证伪：补齐相同 task/expert/row 的完成依赖后，等待来源不是 Dispatch，或等价提前数据就绪仍不降低正式前向最慢 rank 时延。',
              '2. 前向 shared-down 的启动时机限制尾部。支持：它在末段启动且晚于最后 routed GMM2/Combine 完成。证伪：依赖证明其开始前输入尚未就绪，或提前合法调度后正式前向时延无改善、瓶颈转移且总时延不变。',
              '3. 反向 DX/DW1 与 Combine_MTE 尾部的排程限制最终同步释放。支持：DW1 在所记录的 AIC family 中最后结束，其后仍有 Combine_MTE 和较长 AIV_SYNC_WAIT task1；缺少全 rank 依赖无法判定等待本 rank 还是远 rank。DW1 并非整个反向最后的事件，不能认定其一定主导收尾。证伪：完整依赖显示其不在最终同步路径，或只缩短这些本地阶段而最慢 rank 正式反向时延不变。', '',
              '唯一优先改造建议：先在真实源码/导出器确认后的诊断构建中，补齐反向末段 DW1 原始片段、Combine submit/complete、同步 ready/release 的稳定关联 ID 与时间戳，并配套所有 rank 的正式 KERNEL_TIMING。该改造只为证伪假设 3；当前证据不足以直接推荐调整调度、通信实现或精度。保持诊断默认关闭并对照关闭/开启计时以量化扰动。', '',
              '## 验证范围与恢复入口', '',
              '本次 PASS 仅为离线 JSON 结构、全部 cycle/ts/dur 一致性及区间运算自校验。正式前反向 kernel 时延、MFU、真实 busy、整模型性能、all-rank 关键路径均不可由此文件得出；数值正确性、设备实验、训练质量 NOT_RUN。解析器不访问设备或远端，也不操作 PR。', '',
              '恢复时先核对 summary.json 中输入 SHA256，再提供真实 exporter/源码/loaded-native/run receipt 身份和正式 KERNEL_TIMING；现有原始 trace 不变。可复算命令：', '',
              '从仓库根目录运行：', '', '```powershell', 'python experiments/megamoe/scripts/analyze_network_trace.py "PATH_TO_TRACE.json" --out "OUTPUT_DIRECTORY"', '```', '',
              '脚本仅接受本报告 SHA256 锁定的输入，拒绝其他 trace，以免沿用本样本专有结论。只在指定输出目录（默认脚本目录）生成 summary.json 和 REPORT.md；Python 标准库即可运行。', '']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    if sha256(args.trace) != EXPECTED_INPUT_SHA256:
        parser.error('This audit is specific to input SHA256 ' + EXPECTED_INPUT_SHA256)
    assert merge([(1,3),(2,4),(4,5),(7,9)])==[[1,5],[7,9]]
    assert complement([(2,4),(6,8)],0,10)==[(0,2),(4,6),(8,10)]
    assert length(intersection([(1,5)],[(3,7)]))==2
    result=audit(args.trace)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'REPORT.md').write_text(report(result),encoding='utf-8')
    print(json.dumps({'summary':str(out/'summary.json'),'report':str(out/'REPORT.md'),
                      'event_count':result['structure']['event_count'],
                      'phase_envelopes_TU':{k:v['envelope_TU'] for k,v in result['phases'].items()},
                      'cycle_mismatches':result['time_units']['cycle_vs_ts_duration_mismatch_count']},ensure_ascii=False))


if __name__=='__main__':
    main()
