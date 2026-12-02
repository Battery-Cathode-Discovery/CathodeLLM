"""Local-data cathode-only and Prefix fine-tuning, with no condition-mixing packing."""
import argparse
import json
import math
import os
from pathlib import Path

from core import CONDITIONS, encode_conditions, sha256, write_json
from pi_bridge import setup, tokenizer, load_model, resolve_runtime


def collate(features, pad_id):
    import torch
    width = max(len(f['input_ids']) for f in features)
    ids, masks, labels = [], [], []
    for f in features:
        x = f['input_ids']; pad = width - len(x)
        ids.append(x + [pad_id] * pad)
        masks.append([1] * len(x) + [0] * pad)
        labels.append(x + [-100] * pad)
    batch = {'input_ids': torch.tensor(ids), 'attention_mask': torch.tensor(masks),
             'labels': torch.tensor(labels)}
    if 'condition_values' in features[0]:
        batch['condition_values'] = torch.tensor([f['condition_values'] for f in features], dtype=torch.float32)
    return batch


def run(data_dir, output_dir, mode='prefix', seed=None, resume=False):
    import functools
    import subprocess
    import pandas as pd
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    cfg = json.loads((Path(data_dir) / 'resolved_config.json').read_text())
    cfg = resolve_runtime(cfg, data_dir)
    manifest = json.loads((Path(data_dir) / 'dataset_manifest.json').read_text())
    for name, checksum in manifest['files'].items():
        if sha256(Path(data_dir) / name) != checksum:
            raise ValueError(f'Dataset changed: {name}')
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise FileExistsError('Use a fresh output directory or explicitly resume this run.')
    conditional = mode == 'prefix'
    seed = cfg['seed'] if seed is None else seed
    set_seed(seed)
    repo = setup(cfg['pi_repo'])
    model = load_model(repo, cfg['base_snapshot'], cfg, conditional)
    tok = tokenizer(repo, model.config.vocab_size)
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.eos_token_id
    model.config.bos_token_id = tok.bos_token_id
    model.config.use_cache = True  # Prefix uses past K/V for differentiable conditioning.
    frames = {s: pd.read_parquet(Path(data_dir) / f'{s}.parquet') for s in ('train', 'validation')}
    tokenized = {}
    scaler = json.loads((Path(data_dir) / 'scaler.json').read_text())
    for split, frame in frames.items():
        examples = []
        for r in frame.to_dict('records'):
            ids = tok(f"{tok.bos_token}\n{r['CIF']}\n{tok.eos_token}", truncation=False)['input_ids']
            if len(ids) > cfg['context_length'] or tok.unk_token_id in ids:
                raise ValueError('Prepared data incompatible with model/tokenizer; regenerate dataset.')
            example = {'input_ids': ids}
            if conditional:
                example['condition_values'] = encode_conditions(r, scaler, cfg)
            examples.append(example)
        tokenized[split] = Dataset.from_list(examples)
    class CathodeTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # Per-CIF mean NLL; comparable across batches and modes. No CIF truncation,
            # cross-CIF attention or inherited format loss in this fine-tuning objective.
            result = model(**inputs)
            target = inputs['labels'][:, 1:]
            loss = torch.nn.functional.cross_entropy(result.logits[:, :-1].float().transpose(1, 2),
                target, ignore_index=-100, reduction='none')
            loss = (loss.sum(1) / (target != -100).sum(1).clamp(min=1)).mean()
            return (loss, result) if return_outputs else loss
    parameters = []
    for cond in (False, True):
        for decay in (False, True):
            ps = [p for n, p in model.named_parameters() if p.requires_grad
                  and n.startswith('conditioning.') == cond and (p.ndim >= 2) == decay]
            if ps:
                parameters.append({'params': ps, 'lr': cfg['condition_lr'] if cond else cfg['backbone_lr'],
                    'weight_decay': cfg['weight_decay'] if decay else 0.})
    optimizer = torch.optim.AdamW(parameters, betas=(0.9, 0.999))
    cuda = torch.cuda.is_available()
    args = TrainingArguments(output_dir=str(output_dir), num_train_epochs=cfg['epochs'],
        per_device_train_batch_size=cfg['micro_batch_size'], per_device_eval_batch_size=cfg['micro_batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        learning_rate=cfg['backbone_lr'], warmup_ratio=cfg['warmup_ratio'], lr_scheduler_type='cosine',
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        bf16=cuda and torch.cuda.is_bf16_supported(), fp16=cuda and not torch.cuda.is_bf16_supported(),
        report_to='none', remove_unused_columns=False, seed=seed, data_seed=seed,
        dataloader_num_workers=0, logging_steps=10, max_grad_norm=1.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    spec = {**cfg, 'mode': mode, 'seed': seed, 'dataset_manifest_sha256': sha256(Path(data_dir) / 'dataset_manifest.json'),
            'objective': 'mean per-CIF next-token cross entropy', 'packing': False}
    if resume and (output_dir / 'run_spec.json').exists():
        if json.loads((output_dir / 'run_spec.json').read_text()) != spec:
            raise ValueError('Resume specification differs from original run.')
    write_json(output_dir / 'run_spec.json', spec)
    freeze = subprocess.check_output([os.sys.executable, '-m', 'pip', 'freeze'], text=True)
    (output_dir / 'environment.txt').write_text(freeze)
    trainer = CathodeTrainer(model=model, args=args, train_dataset=tokenized['train'],
        eval_dataset=tokenized['validation'], data_collator=functools.partial(collate, pad_id=tok.pad_token_id),
        optimizers=(optimizer, None), callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg['early_stopping_patience'])])
    checkpoint = get_last_checkpoint(str(output_dir)) if resume else None
    if resume and checkpoint is None:
        raise ValueError('No resumable checkpoint found.')
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(output_dir / 'final'))
    tok.save_pretrained(str(output_dir / 'final'))
    write_json(output_dir / 'validation_metrics.json', trainer.evaluate())
    for filename in ('scaler.json', 'dataset_manifest.json'):
        (output_dir / filename).write_bytes((Path(data_dir) / filename).read_bytes())

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True); p.add_argument('--output-dir', required=True)
    p.add_argument('--mode', choices=['prefix', 'domain'], default='prefix')
    p.add_argument('--seed', type=int); p.add_argument('--resume', action='store_true')
    run(**vars(p.parse_args()))
