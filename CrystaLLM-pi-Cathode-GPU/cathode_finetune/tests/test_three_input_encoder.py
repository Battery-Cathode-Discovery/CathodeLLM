"""Forward-only interface test: no fitting, gradients, downloaded weights or training."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def test_native_pi_encoder_takes_exactly_three_numeric_properties():
    import torch
    from core import CONDITIONS,encode_conditions
    from pi_bridge import setup,module
    repo=setup(Path(__file__).resolve().parents[2]/'CrystaLLM-pi')
    native=module(repo/'_models/Prefix_model.py','cathode_encoder_interface_test')
    config=native.PrefixGPT2Config(n_input_vector=3,n_prefix_tokens=2,n_hidden_cond=8,
                                  n_embd=16,n_layer=2,n_head=2,n_positions=64)
    encoder=native.PrefixEncoder(config).eval()
    scaler={c:{'min':0.,'max':10.} for c in CONDITIONS}
    values=dict.fromkeys(CONDITIONS,5.)
    a=encode_conditions(dict(values,working_ion='Li'),scaler)
    b=encode_conditions(dict(values,working_ion='Mg'),scaler)
    assert a==b
    with torch.no_grad():
        kv=encoder(torch.tensor([a],dtype=torch.float32))
    assert len(kv)==2
    assert kv[0][0].shape==(1,2,2,8)
