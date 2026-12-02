"""Multi-GPU (DDP) version of cathode_finetune/train.py for SLURM clusters.

Same model, data, objective, optimizer groups and schedule as train.py; the differences are:
  * runs under torchrun (one process per GPU, any number of nodes), Hugging Face Trainer does the DDP;
  * only rank 0 writes run_spec.json, environment.txt, the final model and the copied metadata;
  * gradient accumulation is re-derived so the global batch stays close to the single-GPU one
    (micro_batch_size x gradient_accumulation_steps from config.json = 2 x 16 = 32 CIFs/step);
  * an optional wall-clock deadline (--deadline, Unix seconds) makes every rank stop together,
    save a resumable checkpoint and exit cleanly (no final/), so the SLURM job can be resubmitted.

The output layout is identical to train.py, so cathode_finetune/run_full.py, evaluate.py and
generate.py read these runs unchanged.
"""
import argparse
import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINETUNE = Path(os.environ.get('CATHODE_FINETUNE_DIR', HERE.parent / 'cathode_finetune')).resolve()
sys.path.insert(0, str(FINETUNE))

from core import encode_conditions, sha256, write_json  # noqa: E402
from pi_bridge import setup, tokenizer, load_model, resolve_runtime  # noqa: E402
from train import collate  # noqa: E402

RESTARTABLE = {'run_spec.json', 'environment.txt'}  # left behind by a run killed before its 1st checkpoint


def dist_info():
    return (int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0)),
            int(os.environ.get('WORLD_SIZE', 1)))


def log(rank, *msg):
    if rank == 0:
        print('[train_ddp]', *msg, flush=True)


def run(data_dir, output_dir, mode='prefix', seed=None, resume=False, deadline=None,
        global_batch=None, micro_batch=None, num_workers=4, find_unused=False):
    import pandas as pd
    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from transformers import (EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments,
                              set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    rank, local_rank, world = dist_info()
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()

    # ---- read-only checks, done by every rank before anybody writes -------------------------
    cfg = json.loads((data_dir / 'resolved_config.json').read_text())
    cfg = resolve_runtime(cfg, data_dir)
    manifest = json.loads((data_dir / 'dataset_manifest.json').read_text())
    for name, checksum in manifest['files'].items():
        if sha256(data_dir / name) != checksum:
            raise ValueError(f'Dataset changed: {name}')
    existing = {p.name for p in output_dir.iterdir()} if output_dir.exists() else set()
    if existing and not resume and not existing <= RESTARTABLE:
        raise FileExistsError(f'{output_dir} is not empty. Use a fresh output directory or --resume.')
    checkpoint = get_last_checkpoint(str(output_dir)) if resume else None
    if resume and checkpoint is None:
        raise ValueError(f'No resumable checkpoint found in {output_dir}.')

    conditional = mode == 'prefix'
    seed = cfg['seed'] if seed is None else seed

    # ---- batch geometry ----------------------------------------------------------------------
    micro = micro_batch or cfg['micro_batch_size']
    target = global_batch or cfg['micro_batch_size'] * cfg['gradient_accumulation_steps']
    accumulation = max(1, round(target / (micro * world)))
    effective = micro * world * accumulation

    cuda = torch.cuda.is_available()
    if not cuda:
        raise RuntimeError('train_ddp.py needs CUDA GPUs.')
    bf16 = torch.cuda.is_bf16_supported()
    # Creating TrainingArguments initialises torch.distributed (NCCL) from the torchrun env.
    args = TrainingArguments(
        output_dir=str(output_dir), num_train_epochs=cfg['epochs'],
        per_device_train_batch_size=micro, per_device_eval_batch_size=micro,
        gradient_accumulation_steps=accumulation,
        learning_rate=cfg['backbone_lr'], warmup_ratio=cfg['warmup_ratio'], lr_scheduler_type='cosine',
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        bf16=bf16, fp16=not bf16, report_to='none', remove_unused_columns=False,
        seed=seed, data_seed=seed, dataloader_num_workers=num_workers, dataloader_pin_memory=True,
        logging_steps=10, max_grad_norm=1.0,
        ddp_backend='nccl', ddp_find_unused_parameters=find_unused, ddp_timeout=3600,
        save_on_each_node=False)
    distributed = dist.is_available() and dist.is_initialized()

    def barrier():
        if distributed:
            dist.barrier()

    barrier()  # every rank has finished the read-only checks above
    log(rank, f'world_size={world} micro_batch={micro} grad_accum={accumulation} '
              f'global_batch={effective} (single-GPU reference {target}) mode={mode} seed={seed}')

    set_seed(seed)
    repo = setup(cfg['pi_repo'])
    model = load_model(repo, cfg['base_snapshot'], cfg, conditional)
    tok = tokenizer(repo, model.config.vocab_size)
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.eos_token_id
    model.config.bos_token_id = tok.bos_token_id
    model.config.use_cache = True  # Prefix uses past K/V for differentiable conditioning.

    scaler = json.loads((data_dir / 'scaler.json').read_text())
    tokenized = {}
    for split in ('train', 'validation'):
        examples = []
        for r in pd.read_parquet(data_dir / f'{split}.parquet').to_dict('records'):
            ids = tok(f"{tok.bos_token}\n{r['CIF']}\n{tok.eos_token}", truncation=False)['input_ids']
            if len(ids) > cfg['context_length'] or tok.unk_token_id in ids:
                raise ValueError('Prepared data incompatible with model/tokenizer; regenerate dataset.')
            example = {'input_ids': ids}
            if conditional:
                example['condition_values'] = encode_conditions(r, scaler, cfg)
            examples.append(example)
        tokenized[split] = Dataset.from_list(examples)
    log(rank, f"train={len(tokenized['train'])} validation={len(tokenized['validation'])} CIFs")

    class CathodeTrainer(Trainer):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # Per-CIF mean NLL, identical to train.py. DDP averages the gradients over ranks.
            result = model(**inputs)
            target_ids = inputs['labels'][:, 1:]
            loss = torch.nn.functional.cross_entropy(
                result.logits[:, :-1].float().transpose(1, 2), target_ids, ignore_index=-100,
                reduction='none')
            loss = (loss.sum(1) / (target_ids != -100).sum(1).clamp(min=1)).mean()
            return (loss, result) if return_outputs else loss

    class Deadline(TrainerCallback):
        """Stop all ranks at the same optimizer step once the wall-clock deadline is reached."""
        hit = False

        def on_step_end(self, args_, state, control, **kw):
            if deadline is None:
                return control
            flag = torch.tensor([1.0 if time.time() >= deadline else 0.0], device=f'cuda:{local_rank}')
            if distributed:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item() > 0:
                Deadline.hit = True
                control.should_save = True
                control.should_training_stop = True
                log(rank, f'deadline reached at step {state.global_step}: saving checkpoint and stopping')
            return control

    parameters = []
    for cond in (False, True):
        for decay in (False, True):
            ps = [p for n, p in model.named_parameters() if p.requires_grad
                  and n.startswith('conditioning.') == cond and (p.ndim >= 2) == decay]
            if ps:
                parameters.append({'params': ps, 'lr': cfg['condition_lr'] if cond else cfg['backbone_lr'],
                                   'weight_decay': cfg['weight_decay'] if decay else 0.})
    optimizer = torch.optim.AdamW(parameters, betas=(0.9, 0.999))

    spec = {**cfg, 'mode': mode, 'seed': seed,
            'dataset_manifest_sha256': sha256(data_dir / 'dataset_manifest.json'),
            'objective': 'mean per-CIF next-token cross entropy', 'packing': False,
            'distributed': {'world_size': world, 'per_device_batch': micro,
                            'gradient_accumulation_steps': accumulation, 'global_batch': effective}}
    if rank == 0:
        if resume and (output_dir / 'run_spec.json').exists():
            if json.loads((output_dir / 'run_spec.json').read_text()) != json.loads(json.dumps(spec, default=str)):
                raise ValueError('Resume specification differs from the original run '
                                 '(same GPU count, batch and config are required to resume).')
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / 'run_spec.json', spec)
        freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
        (output_dir / 'environment.txt').write_text(freeze)
    barrier()

    trainer = CathodeTrainer(
        model=model, args=args, train_dataset=tokenized['train'], eval_dataset=tokenized['validation'],
        data_collator=functools.partial(collate, pad_id=tok.pad_token_id), optimizers=(optimizer, None),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg['early_stopping_patience']), Deadline()])
    trainer.train(resume_from_checkpoint=checkpoint)

    if Deadline.hit:
        barrier()
        log(rank, f'incomplete: resubmit the job to resume from {get_last_checkpoint(str(output_dir))}')
        return 0  # torchrun hides child exit codes; the driver re-reads the run state instead

    # best checkpoint is loaded (load_best_model_at_end); save_model writes on rank 0 only
    trainer.save_model(str(output_dir / 'final'))
    metrics = trainer.evaluate()  # distributed evaluation, every rank must call it
    if rank == 0:
        tok.save_pretrained(str(output_dir / 'final'))
        write_json(output_dir / 'validation_metrics.json', metrics)
        for filename in ('scaler.json', 'dataset_manifest.json'):
            (output_dir / filename).write_bytes((data_dir / filename).read_bytes())
    barrier()
    log(rank, f'finished {output_dir}: eval_loss={metrics.get("eval_loss")}')
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--mode', choices=['prefix', 'domain'], default='prefix')
    p.add_argument('--seed', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--deadline', type=float, help='Unix time at which to checkpoint and stop')
    p.add_argument('--global-batch', type=int,
                   help='Target CIFs per optimizer step (default: config micro_batch x grad_accum = 32)')
    p.add_argument('--micro-batch', type=int, help='Per-GPU batch (default: config micro_batch_size)')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--find-unused', action='store_true',
                   help='DDP find_unused_parameters (only needed if DDP reports unused parameters)')
    code = run(**vars(p.parse_args()))
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass
    sys.exit(code)


if __name__ == '__main__':
    main()
