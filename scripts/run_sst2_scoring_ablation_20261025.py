#!/usr/bin/env python3
"""GLUE scoring/granularity ablation without altering the main methods.

All four variants use the existing FedEnv, training, aggregation and MCKP.
Only the isolated proxy score source or physical-layer menu generator is
substituted in this experiment-specific entry point.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import FedEnv as fed_env_module
from FedEnv import FedEnv
from baselines.budget_schedule_strategy import BudgetScheduleStrategy
from main_drl import get_model_and_tokenizer
from models.client import Client
from models.scheduling import Configuration
from models.server import Server
from utils.data_utils import custom_collate_fn_for_generation, load_and_preprocess_data
from utils.evaluation_runner import EvaluationRunner
from utils.options import args_parser


VARIANTS = ("Full", "Server-Proxy", "Layer-Level", "No-Depth",
            "Greedy-Schedule", "Random-Schedule", "Local-Norm")


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--seed", required=True, type=int, choices=[2024, 2025, 2026])
    parser.add_argument("--dataset", choices=["sst2", "qnli", "qqp", "mnli"], default="sst2")
    parser.add_argument("--distribution", choices=["iid", "dirichlet:1.0", "dirichlet:0.1"], default="dirichlet:1.0")
    parser.add_argument("--budget", type=int, default=7200)
    parser.add_argument("--rounds", type=int, default=80)
    parser.add_argument("--proxy-batches-per-refresh", type=int, default=10)
    parser.add_argument("--experiment-prefix", default="SCORE_ABL_20261025")
    parser.add_argument("--pilot", action="store_true")
    cli = parser.parse_args()
    if cli.budget <= 0 or cli.rounds <= 0 or not 1 <= cli.proxy_batches_per_refresh <= 16:
        parser.error("budget/rounds must be positive; proxy batches must be 1..16")
    return cli


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def physical_layer_menus(client: Client, deadline: float):
    """Generate exact additive-utility options over whole physical layers."""
    groups = defaultdict(list)
    for index, meta in enumerate(client.candidate_metadata[:client.total_layers]):
        groups[int(meta["block_id"])].append(index)
    if len(groups) != 12 or any(len(indices) != 3 for indices in groups.values()):
        raise RuntimeError("Layer-Level requires 12 RoBERTa blocks with exactly three QKV matrices each")
    blocks = sorted(groups)
    block_score = {block: float(sum(client.scores[index] for index in groups[block])) for block in blocks}
    options = []
    checked = rejected = 0
    for first_position, first_block in enumerate(blocks):
        suffix = sorted(blocks[first_position + 1:], key=lambda block: (-block_score[block], block))
        for extra in range(len(suffix) + 1):
            chosen = [first_block] + suffix[:extra]
            assignment = [0] * client.total_layers
            for block in chosen:
                for index in groups[block]:
                    assignment[index] = 1
            cost = sum(assignment)
            if not (client.L_min <= cost <= client.L_max):
                continue
            checked += 1
            memory = client.calculate_memory(assignment)
            delay = client.calculate_latency_components(assignment)[2]
            if memory > client.M_max or delay > deadline:
                rejected += 1
                continue
            options.append(Configuration(
                client_id=client.client_id,
                value=float(sum(client.scores[index] for index, selected in enumerate(assignment) if selected)),
                cost=float(cost), delay=delay, memory=memory, assignment=tuple(assignment),
            ))
    result = client._prune_configurations(options)
    client.last_config_generation_summary = {
        "generated_configs": len(options), "pruned_configs": len(result),
        "memory_rejects": rejected, "transition_checks": checked,
        "c_time_max": int(deadline // client.T_layer_avg),
        "c_max_global": min(client.L_max, client.total_layers),
        "physical_layer_only": True,
    }
    return result


class AblationServer(Server):
    variant = "Full"
    proxy_dataset = None
    proxy_batches_per_refresh = 10

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.proxy_scores = None
        self.proxy_profile_sec = 0.0
        if self.variant == "Layer-Level":
            for client in self.clients.values():
                client.generate_configurations = MethodType(physical_layer_menus, client)
        if self.variant == "Server-Proxy":
            if self.proxy_dataset is None or len(self.proxy_dataset) < 16 * self.proxy_batches_per_refresh:
                raise RuntimeError("Independent server proxy split is missing")
            for client in self.clients.values():
                client.calculate_local_gradients = MethodType(
                    lambda _client, *_args, **_kwargs: self.proxy_scores.copy(), client)

    def _write_score_trace(self, method, clients, source, scoring_method="", global_max=""):
        if self.variant == "Server-Proxy":
            source = "independent_train_server_proxy"
        return super()._write_score_trace(method, clients, source, scoring_method, global_max)

    def _build_client_utility_scores(self, client, base_scores, global_max,
                                     agreement_scores, allocation_strategy=""):
        if self.variant == "Local-Norm":
            local_max = float(np.max(np.asarray(base_scores, dtype=float)))
            global_max = local_max if np.isfinite(local_max) and local_max > 1e-9 else 1.0
        return super()._build_client_utility_scores(
            client, base_scores, global_max, agreement_scores, allocation_strategy)

    def integrated_scheduling(self, all_configs, budget):
        if self.variant == "Greedy-Schedule":
            chosen, delay = self._greedy_schedule(all_configs, budget, mode="value_cost")
        elif self.variant == "Random-Schedule":
            groups = defaultdict(list)
            for config in all_configs:
                groups[config.client_id].append(config)
            rng = random.Random(self.args.seed + 10007 * self.round_k)
            client_ids = list(groups)
            rng.shuffle(client_ids)
            chosen = []
            remaining = float(budget)
            for client_id in client_ids:
                feasible_options = [config for config in groups[client_id]
                                    if config.cost <= remaining]
                if feasible_options:
                    config = rng.choice(feasible_options)
                    chosen.append(config)
                    remaining -= config.cost
            delay = max((config.delay for config in chosen), default=0.0)
        else:
            return super().integrated_scheduling(all_configs, budget)
        if (sum(config.cost for config in chosen) > budget + 1e-9 or
                len({config.client_id for config in chosen}) != len(chosen)):
            raise RuntimeError("Scheduling ablation violated a hard constraint")
        return chosen, delay

    def run_federated_round(self, C_k, T_max, current_performance, do_evaluate=True, allocation_strategy="Random_FIM"):
        next_round = self.round_k + 1
        self.proxy_profile_sec = 0.0
        if self.variant == "Server-Proxy" and (self.proxy_scores is None or next_round % 2 == 1):
            reference = self.clients[0]
            old_dataset, old_indices = reference.dataset, reference.data_indices
            try:
                start = time.perf_counter()
                proxy_parts = []
                for part in range(self.proxy_batches_per_refresh):
                    reference.dataset = self.proxy_dataset
                    reference.data_indices = list(range(part * 16, (part + 1) * 16))
                    # Use disjoint proxy mini-batches, averaged into one shared score.
                    proxy_parts.append(Client.calculate_local_gradients(
                        reference, self.global_lora_weights,
                        scoring_method="fim", apply_depth_scaling=True))
                self.proxy_scores = np.mean(proxy_parts, axis=0)
                self.proxy_profile_sec = time.perf_counter() - start
            finally:
                reference.dataset, reference.data_indices = old_dataset, old_indices
            if not np.isfinite(self.proxy_scores).all() or max(self.proxy_scores) <= 0:
                raise RuntimeError("Server proxy produced invalid FIM scores")
        result = super().run_federated_round(
            C_k, T_max, current_performance, do_evaluate=do_evaluate,
            allocation_strategy=allocation_strategy)
        if self.variant == "Server-Proxy":
            os.makedirs(self.trace_dir, exist_ok=True)
            path = Path(self.trace_dir) / "proxy_profile_overhead.csv"
            with path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["run_id", "round", "proxy_profile_sec", "profile_refresh"])
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow({"run_id": self.args.run_id, "round": self.round_k,
                                 "proxy_profile_sec": self.proxy_profile_sec,
                                 "profile_refresh": int(self.proxy_profile_sec > 0)})
        return result


def main():
    cli = parse()
    import sys
    original_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        args = args_parser()
    finally:
        sys.argv = original_argv
    seed_all(cli.seed)
    args.dataset = cli.dataset
    args.distribution = cli.distribution
    args.total_budget = cli.budget
    args.max_rounds = 2 if cli.pilot else cli.rounds
    args.local_bs = 16
    args.local_ep = 1
    args.lr = 1e-5
    args.optimizer = "adamw"
    args.lambda_prime = 0.05
    args.memory_model = "position"
    args.seed = cli.seed
    args.gpu = 0 if torch.cuda.is_available() else -1
    if args.gpu < 0 and not cli.pilot:
        raise RuntimeError("Full ablation requires a GPU")
    args.dataloader_num_workers = 0
    args.max_client_train_workers = 2
    args.enable_trace = True
    args.log_selection_analysis = True
    args.position_calibration_mode = "legacy"
    args.score_utility_mode = "raw"
    distribution_tag = {"iid": "IID", "dirichlet:1.0": "D1", "dirichlet:0.1": "D01"}[cli.distribution]
    args.experiment_id = (
        f"{cli.experiment_prefix}_{cli.dataset.upper()}_{distribution_tag}"
        f"_B{cli.budget}_R{cli.rounds}_{cli.variant.replace('-', '')}_seed{cli.seed}"
    )
    suffix = f"_{os.environ.get('SLURM_JOB_ID', datetime.now().strftime('%Y%m%d_%H%M%S'))}"
    if cli.pilot:
        args.experiment_id += "_PILOT"
    args.run_id = args.experiment_id + suffix
    output = ROOT / "evaluation_results" / cli.dataset / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    args.trace_dir = str(output / "traces")

    model, tokenizer = get_model_and_tokenizer(args, share_memory=False)
    from models.lora_utils import find_lora_candidates
    args.total_lora_layers = len(find_lora_candidates(model))
    args.client_l_max = args.total_lora_layers
    train, test, labels = load_and_preprocess_data(args, tokenizer)
    permutation = np.random.default_rng(cli.seed + 1025).permutation(len(train))
    proxy_indices = permutation[:256].tolist()
    private_indices = permutation[256:].tolist()
    if set(proxy_indices) & set(private_indices):
        raise RuntimeError("Proxy overlaps private training samples")
    proxy = train.select(proxy_indices)
    private = train.select(private_indices)
    proxy_loader = DataLoader(proxy.select(range(16)), batch_size=16, shuffle=False,
                              collate_fn=custom_collate_fn_for_generation, num_workers=0)
    val = test.select(range(min(500, len(test))))
    val_loader = DataLoader(val, batch_size=16, shuffle=False,
                            collate_fn=custom_collate_fn_for_generation, num_workers=0)
    AblationServer.variant = cli.variant
    AblationServer.proxy_dataset = proxy
    AblationServer.proxy_batches_per_refresh = cli.proxy_batches_per_refresh
    fed_env_module.Server = AblationServer
    strategy = "Random_FIM_NoDepth" if cli.variant == "No-Depth" else "Random_FIM"
    env = FedEnv(
        args=args, tokenizer=tokenizer, train_dataset=private, test_dataset=test,
        val_loader=val_loader, small_val_loader=proxy_loader, val_text_labels=None,
        global_model=model, allocation_strategy=strategy)
    if env.allocation_strategy != strategy:
        raise RuntimeError("Ablation strategy was not connected to FedEnv")
    schedule = BudgetScheduleStrategy(total_budget=args.total_budget,
                                      max_rounds=args.max_rounds,
                                      per_round_cap=args.num_clients * args.client_l_max,
                                      min_ratio=0.1, max_ratio=1.0)
    metadata = {
        "run_id": args.run_id, "experiment_id": args.experiment_id, "dataset": cli.dataset,
        "distribution": args.distribution, "method": cli.variant, "method_raw": strategy,
        "seed": cli.seed, "metric": "validation_accuracy",
        "config_path": "scripts/run_sst2_scoring_ablation_20261025.py",
        "raw_result_path": str((output / f"eval_{strategy}.csv").relative_to(ROOT)),
        "trace_dir": str((output / "traces").relative_to(ROOT)),
        "proxy_indices_sha256": hashlib.sha256(np.asarray(proxy_indices, dtype=np.int64).tobytes()).hexdigest(),
        "private_indices_sha256": hashlib.sha256(np.asarray(private_indices, dtype=np.int64).tobytes()).hexdigest(),
        "proxy_pool_size": len(proxy), "proxy_profile_size_per_batch": 16,
        "proxy_batches_per_refresh": cli.proxy_batches_per_refresh,
        "proxy_source": f"{cli.dataset.upper()} training split only; disjoint from all client private samples and validation",
        "effective_allocation_strategy": env.allocation_strategy,
        "data_subsample_ratio": args.data_subsample_ratio,
        "rounds": args.max_rounds, "budget": args.total_budget, "rank": 8,
        "local_bs": args.local_bs, "local_ep": args.local_ep, "lr": args.lr,
        "memory_model": args.memory_model, "lambda_prime": args.lambda_prime,
        "scheduler_variant": cli.variant if cli.variant.endswith("-Schedule") else "MCKP",
        "normalization_scope": "client" if cli.variant == "Local-Norm" else "global",
        "max_client_train_workers": args.max_client_train_workers,
        "pilot": cli.pilot,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    runner = EvaluationRunner(env, args, run_id=args.run_id)
    runner.run(schedule, strategy, seed=cli.seed)
    env.close()
    print("FINISHED", output)


if __name__ == "__main__":
    main()
