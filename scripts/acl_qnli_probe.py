"""Single preregistered QNLI placement diagnostic, one seed per job."""
import copy
import json
import os
from pathlib import Path
import numpy as np
import torch
from run_sst2_scoring_ablation_20261025 import (
    args_parser, seed_all, get_model_and_tokenizer, load_and_preprocess_data,
    custom_collate_fn_for_generation as collate, FedEnv)
from models.lora_utils import apply_lora_to_model, find_lora_candidates
from run_matrix_granularity_p2 import best_matrix, best_layer, candidate_groups, feasible

seed = 2024 + int(os.environ['SLURM_ARRAY_TASK_ID'])
assert 2024 <= seed <= 2026
out = Path('paper_assets/04_manuscript/acl2027/author') / f'qnli_{seed}'
out.mkdir(exist_ok=False)
a = args_parser()
vars(a).update(dataset='qnli', distribution='dirichlet:1.0', seed=seed, local_bs=16,
               local_ep=1, total_budget=4800, max_rounds=80, lr=1e-5, optimizer='adamw',
               memory_model='position', gpu=0, position_calibration_mode='legacy',
               score_utility_mode='raw', lambda_prime=0.05)
seed_all(seed)
base, tok = get_model_and_tokenizer(a, share_memory=False)
names = find_lora_candidates(base)
groups = candidate_groups(names)
a.total_lora_layers = a.client_l_max = len(names)
assert a.fixed_t_max == 200 and len(names) == 36
train, test, _ = load_and_preprocess_data(a, tok)
order = np.random.default_rng(seed+1025).permutation(len(train))
private = train.select(order[1600:])
env = FedEnv(args=a, tokenizer=tok, train_dataset=private, test_dataset=test,
             val_loader=None, small_val_loader=None, val_text_labels=None,
             global_model=base, allocation_strategy='Random_FIM')
env._setup_server()
model = apply_lora_to_model(copy.deepcopy(base), [1]*36).cuda()
for n,p in model.named_parameters():
    p.requires_grad_('lora_' in n or 'classifier' in n)
assert any('classifier' in n and p.requires_grad for n,p in model.named_parameters())

def batch(idx):
    return {k:v.cuda() for k,v in collate([train[int(i)] for i in idx]).items()}

def fit(m, ids, rng):
    seed_all(rng)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=a.lr)
    m.train()
    for chunk in ids.reshape(-1,16):
        opt.zero_grad(set_to_none=True)
        m(**batch(chunk)).loss.backward()
        opt.step()

@torch.no_grad()
def loss(m, ids):
    m.eval()
    return sum(m(**batch(ids[i:i+32])).loss.item()*len(ids[i:i+32])
               for i in range(0,len(ids),32))/len(ids)

fit(model, order[:1600], seed)
model.cpu()
clients = [env.server.clients[i] for i in range(5)]
splits = []
for i,c in enumerate(clients):
    rng = np.random.default_rng(seed*100+i)
    ids = rng.permutation(list(c.data_indices))
    v = max(1,len(ids)//10)
    assert len(ids)-v >= 16
    c.data_indices = ids[v:].tolist()
    c.update_scores(model.state_dict(), scoring_method='fim')
    assert np.isfinite(c.scores).all() and max(c.scores)>0
    splits.append((order[1600:][ids[:v]], order[1600:][np.resize(ids[v:],320)]))
g = max(max(c.scores) for c in clients)
for i,c in enumerate(clients):
    scores = 1+9*np.asarray(c.scores)/g
    values = tuple(j for j,m in enumerate(c.candidate_metadata) if m['module_type']=='v')
    assert len(values)==12
    ok,mem,delay = feasible(values,c)
    masks = dict(Matrix=best_matrix(scores,c,12),Layer=best_layer(scores,c,groups,12),
                 V=(sum(scores[list(values)]),values,mem,delay) if ok else None)
    val, seq = splits[i]
    record = dict(seed=seed,client=i,targets=names,scores=scores.tolist(),
                  validation=val.tolist(),train=seq.tolist(),limit=float(c.M_max))
    for key,item in masks.items():
        record[key]=None
        if item is None:
            continue
        _,mask,mem,delay=item
        blocks = {b for b,indices in groups.items() if set(indices)&set(mask)}
        m = copy.deepcopy(model).cuda()
        for n,p in m.named_parameters():
            if 'lora_' in n:
                p.requires_grad_(any(f'.{names[j]}.' in n for j in mask))
        assert sum('lora_' in n and p.requires_grad for n,p in m.named_parameters())==24
        start = loss(m,val)
        fit(m,seq,seed*100+i)
        end = loss(m,val)
        record[key]=dict(mask=mask,V=len(set(mask)&set(values)),blocks=len(blocks),
                         first=min(blocks),memory=float(mem),delay=float(delay),
                         before=start,after=end,gain=start-end)
        del m
    (out/f'{i}.json').write_text(json.dumps(record,allow_nan=False))
