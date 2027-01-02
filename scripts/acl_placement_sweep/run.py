"""One array element: a shared warm start, then paired local probes."""
import argparse
import copy
import hashlib
import itertools
import math
import os
import sys
import traceback
from pathlib import Path

from collect import (ROOT, R, METHODS, atomic, read, digest, check_protocol,
                     task_spec, lock_candidate, valid, job_info, write_status)

sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def best_v(scores, client, values, k, feasible):
    best = None
    for mask in itertools.combinations(values, k):
        ok, memory, delay = feasible(mask, client)
        if ok:
            score = float(scores[list(mask)].sum())
            if best is None or score > best[0]:
                best = score, mask, memory, delay
    return best


def eligible(sizes, group):
    rows, selected = [], []
    for i, n in enumerate(sizes):
        v = max(1, n // 10)
        if group != 1 and i >= 5:
            why = 'outside fixed D1 IDs'
        elif n-v < 16:
            why = 'training pool below 16'
        elif group == 1 and v < 16:
            why = 'D0.1 holdout below 16'
        elif len(selected) >= 5:
            why = 'first five already selected'
        else:
            why = 'selected'
            selected.append(i)
        rows.append(dict(client=i, n=n, v=v, selected=why == 'selected',
                         small_holdout=v < 16, reason=why))
    return rows, selected


def fingerprint(model):
    h = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(stage, spec, protocol, info):
    import numpy as np
    import torch
    from run_sst2_scoring_ablation_20261025 import (
        args_parser, seed_all, get_model_and_tokenizer, load_and_preprocess_data,
        custom_collate_fn_for_generation as collate, FedEnv)
    from models.lora_utils import apply_lora_to_model, find_lora_candidates
    from run_matrix_granularity_p2 import best_matrix, best_layer, candidate_groups, feasible

    group, seed, ks = spec['group'], spec['seed'], spec['ks']
    root = R / stage / f'g{group}_s{seed}'
    prep = root / ('prep_' + '_'.join(map(str, ks)))
    saved = sys.argv
    try:
        sys.argv = saved[:1]
        a = args_parser()
    finally:
        sys.argv = saved
    vars(a).update(**protocol['args'], dataset=spec['dataset'],
                   distribution=spec['distribution'], seed=seed)
    assert a.num_clients == 10 and a.fixed_t_max == 200
    seed_all(seed)
    base, tok = get_model_and_tokenizer(a, share_memory=False)
    names = find_lora_candidates(base)
    groups = candidate_groups(names)
    a.total_lora_layers = a.client_l_max = len(names)
    assert len(names) == 36
    train, test, _ = load_and_preprocess_data(a, tok)
    order = np.random.default_rng(seed+1025).permutation(len(train))
    env = FedEnv(args=a, tokenizer=tok, train_dataset=train.select(order[1600:]),
                 test_dataset=test, val_loader=None, small_val_loader=None,
                 val_text_labels=None, global_model=base, allocation_strategy='Random_FIM')
    env._setup_server()
    model = apply_lora_to_model(copy.deepcopy(base), [1]*36).cuda()
    for n, p in model.named_parameters():
        p.requires_grad_('lora_' in n or 'classifier' in n)
    assert any('classifier' in n and p.requires_grad for n, p in model.named_parameters())

    def batch(idx):
        return {k: v.cuda() for k, v in collate([train[int(i)] for i in idx]).items()}

    def fit(m, ids, rng):
        seed_all(rng)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr)
        m.train()
        for chunk in ids.reshape(-1, 16):
            opt.zero_grad(set_to_none=True)
            m(**batch(chunk)).loss.backward()
            opt.step()

    @torch.no_grad()
    def loss(m, ids):
        m.eval()
        return sum(m(**batch(ids[i:i+32])).loss.item()*len(ids[i:i+32])
                   for i in range(0, len(ids), 32))/len(ids)

    fit(model, order[:1600], seed)
    model.cpu()
    start_hash = fingerprint(model)
    clients = env.server.clients
    audit, ids_used = eligible([len(clients[i].data_indices) for i in range(10)], group)
    audit_data = dict(start=start_hash, warmup=digest(order[:1600].tolist()),
                      clients=audit, protocol=protocol['id'], mem_levels=a.mem_levels_gb)
    def freeze(path, obj):
        if path.exists():
            if read(path) != obj:
                raise RuntimeError('resume fingerprint mismatch: '+str(path))
        else:
            atomic(path, obj)

    freeze(prep/'clients.json', audit_data)
    print('Client selection', audit, flush=True)
    splits, errors, plans = {}, {}, {}
    for i in ids_used:
        c = clients[i]
        try:
            ids = np.random.default_rng(seed*100+i).permutation(list(c.data_indices))
            v = audit[i]['v']
            c.data_indices = ids[v:].tolist()
            val = order[1600:][ids[:v]]
            seq = order[1600:][np.resize(ids[v:], 320)]
            assert len(set(ids)) == len(ids) and min(ids) >= 0
            assert not set(val).intersection(seq) and not set(order[:1600]).intersection(val)
            c.update_scores(model.state_dict(), scoring_method='fim')
            if len(c.scores) != 36 or not np.isfinite(c.scores).all() or max(c.scores) <= 0:
                raise ValueError('invalid scores')
            splits[i] = val, seq
        except OSError:
            raise
        except Exception as exc:
            traceback.print_exc()
            errors[i] = repr(exc)
    # If one score is invalid, the common normalization cannot be certified.
    g = max((max(clients[i].scores) for i in splits), default=0)
    for k in ks:
        for i in ids_used:
            c = clients[i]
            common = dict(stage=stage, group=group, dataset=a.dataset, distribution=a.distribution,
                          seed=seed, client=i, K=k, protocol=protocol['id'], start=start_hash,
                          limit=float(c.M_max), targets=names, rng=seed*100+i,
                          depth_power=1.0+1.5*(a.dataset == 'qnli')+c._depth_power_extra())
            rows = []
            try:
                if i in errors:
                    raise ValueError(errors[i])
                val, seq = splits[i]
                scores = 1+9*np.asarray(c.scores)/g
                common.update(train_hash=digest(seq.tolist()), holdout_hash=digest(val.tolist()),
                              train_n=len(seq), train_unique=len(set(seq)), holdout_n=len(val),
                              scores=scores.tolist(), raw_scores=np.asarray(c.scores).tolist(),
                              scale=float(g), score_hash=digest(scores.tolist()))
                kinds = [m['module_type'] for m in c.candidate_metadata]
                values = tuple(j for j, kind in enumerate(kinds) if kind == 'v')
                assert len(values) == 12
                masks = [best_matrix(scores, c, k), best_layer(scores, c, groups, k),
                         best_v(scores, c, values, k, feasible)]
                for method, item in zip(METHODS, masks):
                    row = dict(common, method=method, feasible=False, status='infeasible')
                    if method == 'V-only':
                        row['v_rule'] = 'all_v' if k == 12 else 'scored_subset'
                    if item is not None:
                        _, mask, _, _ = item
                        ok, mem, delay = feasible(mask, c)
                        assert ok and len(mask) == len(set(mask)) == k
                        blocks = [b for b, js in groups.items() if set(js).intersection(mask)]
                        counts = {t: sum(kinds[j] == t for j in mask) for t in 'qkv'}
                        assert sum(counts.values()) == k
                        if method == 'Layer':
                            assert len(blocks)*3 == k
                        row.update(mask=list(mask), feasible=True, status='ready',
                                   memory=float(mem), delay=float(delay), blocks=len(blocks), **counts)
                    rows.append(row)
                if masks[0] and masks[2]:
                    overlap = len(set(rows[0]['mask']) & set(rows[2]['mask']))
                    for row in rows:
                        row.update(overlap=overlap, identical=overlap == k)
            except OSError:
                raise
            except Exception as exc:
                traceback.print_exc()
                rows = [dict(common, method=m, status='error', error=repr(exc)) for m in METHODS]
            plans[k, i] = rows
    freeze(prep/'plans.json', list(plans.values()))

    def train_one(row, val, seq):
        m = copy.deepcopy(model).cuda()
        for n, p in m.named_parameters():
            if 'lora_' in n:
                p.requires_grad_(any(f'.{names[j]}.' in n for j in row['mask']))
        assert sum('lora_' in n and p.requires_grad for n,p in m.named_parameters()) == 2*row['K']
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        before = loss(m, val)
        fit(m, seq, row['rng'])
        after = loss(m, val)
        if not all(map(math.isfinite, (before, after))):
            raise ValueError('nonfinite CE')
        return dict(before=before, after=after, gain=before-after, params=params, status='ok')

    failed = len(ids_used) != 5
    for k in ks:
        done = 0
        for i in ids_used:
            path = root / f'k{k}' / f'{i}.json'
            if path.exists():
                existing = read(path)
                if any(r['protocol'] != protocol['id'] for r in existing):
                    raise RuntimeError('stale result')
                done += int(valid(existing))
                continue
            cache = {}
            rows = copy.deepcopy(plans[k, i])
            for row in rows:
                row.update(info, raw_result_path=str(path.relative_to(ROOT)),
                           config_path=str((R/'protocol.json').relative_to(ROOT)),
                           metric='held_out_CE_decrease')
                if row['status'] != 'ready':
                    continue
                mask = tuple(row['mask'])
                try:
                    if mask in cache:
                        source, result = cache[mask]
                        row['reused_from'] = source
                    else:
                        result = train_one(row, *splits[i])
                        cache[mask] = row['method'], result
                    row.update(result)
                except OSError:
                    raise
                except Exception as exc:
                    traceback.print_exc()
                    row.update(status='error', error=repr(exc))
                    torch.cuda.empty_cache()
            if not valid(rows) and all(r['status'] == 'ok' for r in rows):
                for row in rows:
                    row.update(status='error', error='pair contract mismatch')
            atomic(path, rows)
            done += int(valid(rows))
            print(k, i, [r['status'] for r in rows], flush=True)
        failed |= done != 5
        write_status(stage, info, 'K_complete', K=k, valid_pairs=done)
    return 1 if failed else 0


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['search', 'confirm'])
    stage = p.parse_args().stage
    info = job_info()
    os.chdir(ROOT)
    write_status(stage, info, 'start')
    try:
        protocol = check_protocol()
        chosen = lock_candidate() if stage == 'confirm' else None
        spec = task_spec(stage, info['task'], protocol['split'], chosen)
        result = 0 if spec is None else run(stage, spec, protocol, info)
    except OSError as exc:
        import errno
        traceback.print_exc()
        result = 75 if exc.errno in (errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN) else 1
    except Exception:
        traceback.print_exc()
        result = 1
    write_status(stage, info, 'exit', code=result)
    sys.exit(result)
