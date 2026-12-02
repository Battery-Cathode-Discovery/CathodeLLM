"""Use actual pi modules without importing its eager, optional-dependency _utils package."""
import importlib.util
import sys
from pathlib import Path

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m

def setup(repo):
    repo = Path(repo).resolve()
    if not (repo / '_models/Prefix_model.py').exists():
        raise FileNotFoundError(f'CrystaLLM-pi repository not found: {repo}')
    sys.path.insert(0, str(repo))
    return repo

def tokenizer(repo, vocab_size):
    from _tokenizer import CustomCIFTokenizer
    return CustomCIFTokenizer.from_pretrained(
        pretrained_dir=str(repo / '_utils/HF-cif-tokenizer'),
        pad_token='<pad>', max_vocab_size=vocab_size)

def preparation_tokenizer(cfg, config_path):
    from huggingface_hub import snapshot_download
    from transformers import GPT2Config

    repo = setup(Path(config_path).resolve().parent / cfg['pi_repo'])
    snapshot = Path(snapshot_download(cfg['base_model'], revision=cfg['base_revision'],
                                      allow_patterns=['config.json']))
    base = GPT2Config.from_pretrained(snapshot)
    if cfg['context_length'] > base.n_positions:
        raise ValueError('Requested context exceeds the pretrained text context.')
    return repo, snapshot, tokenizer(repo, base.vocab_size)

def prepare_cif(raw, repo, tok, context_length):
    processed = augment(raw, repo)
    ids = tok(f'{tok.bos_token}\n{processed}\n{tok.eos_token}', truncation=False)['input_ids']
    if len(ids) > context_length:
        raise ValueError('CIF exceeds text context; never silently truncate')
    if tok.unk_token_id in ids:
        raise ValueError('CIF contains unknown tokenizer symbols')
    return processed, len(ids)

def augment(raw, repo):
    """Mirror pi cleaning.py's CIF transformations; normalization is done separately."""
    import re
    p = sys.modules.get('cathode_pi_processing') or module(repo / '_utils/processing.py', 'cathode_pi_processing')
    if p.extract_formula_units(raw) == 0:
        raise ValueError('No formula units')
    s = p.replace_data_formula_with_nonreduced_formula(raw)
    s = p.semisymmetrize_cif(s)
    s = p.add_atomic_props_block(s, False)
    s = p.round_numbers(s, decimal_places=4)
    # Upstream full-occupancy and wrapped-boundary conventions.
    s = re.sub(r'^(\s*\S+\s+\S+\s+\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+-?\d+\.\d+\s+)1$', r'\g<1>1.0', s, flags=re.M)
    lines = []
    for line in s.splitlines():
        parts = line.split()
        if len(parts) == 7 and parts[2].isdigit() and all(re.fullmatch(r'-?\d+\.\d+', x) for x in parts[3:6]):
            parts[3:6] = ['0.0000' if x == '1.0000' else x for x in parts[3:6]]
            line = '  ' + '  '.join(parts)
        lines.append(line)
    return p.add_variable_brackets_to_cif(p.remove_comments('\n'.join(lines)))

def prefix_classes(repo):
    m = module(repo / '_models/Prefix_model.py', 'cathode_pi_prefix')
    return m.PrefixGPT2Config, m.PrefixGPT

def load_model(repo, snapshot, cfg, conditional=True):
    """Transfer every backbone weight; shift text positions to preserve alignment."""
    import torch
    from transformers import GPT2LMHeadModel
    base = GPT2LMHeadModel.from_pretrained(str(snapshot), attn_implementation='eager')
    if not conditional:
        return base
    Config, Model = prefix_classes(repo)
    raw = base.config.to_dict()
    for key in ('model_type', 'architectures', 'n_input_vector', 'n_prefix_tokens', 'n_hidden_cond', 'dropout'):
        raw.pop(key, None)
    prefix = cfg['n_prefix_tokens']
    if cfg['context_length'] > base.config.n_positions:
        raise ValueError('Protocol does not permit extending pretrained text context.')
    raw['n_positions'] = base.config.n_positions + prefix
    raw['n_ctx'] = raw['n_positions']
    conf = Config(n_input_vector=len(cfg['conditions']), n_prefix_tokens=prefix,
                  n_hidden_cond=cfg['n_hidden_cond'], dropout=0.1, **raw)
    conf._attn_implementation = 'eager'
    model = Model(conf)
    state = base.state_dict()
    positions = state.pop('transformer.wpe.weight')
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(k != 'transformer.wpe.weight' and not k.startswith('conditioning.') for k in missing):
        raise ValueError(f'Unexpected backbone transfer: {missing}, {unexpected}')
    with torch.no_grad():
        model.transformer.wpe.weight[:prefix].copy_(positions[:prefix])
        model.transformer.wpe.weight[prefix:].copy_(positions)
    return model


def resolve_runtime(cfg, data_dir=None):
    """Prepared datasets can move from a Mac to a GPU host without losing pins."""
    cfg = dict(cfg)
    from core import CONDITIONS, GNOME_PROTOCOL, MP_PROTOCOL
    if (tuple(cfg.get('conditions', [])) != CONDITIONS or cfg.get('condition_input_width') != 3
            or cfg.get('protocol_version') not in (GNOME_PROTOCOL, MP_PROTOCOL)):
        raise ValueError('Use a prepared three-condition cathode dataset.')
    repo = Path(cfg['pi_repo'])
    if not repo.exists():
        repo = Path(__file__).resolve().parents[1] / 'CrystaLLM-pi'
    cfg['pi_repo'] = str(setup(repo))
    snapshot = Path(cfg['base_snapshot'])
    if not any(path.is_file() for pattern in ('model*.safetensors', 'pytorch_model*.bin')
               for path in snapshot.glob(pattern)):
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(cfg['base_model'], revision=cfg['base_commit'],
            allow_patterns=['*.json', '*.safetensors', '*.bin', '*.txt']))
    cfg['base_snapshot'] = str(snapshot)
    if data_dir is not None:
        cfg['data_dir'] = str(Path(data_dir).resolve())
    return cfg
