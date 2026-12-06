"""One authoritative adapter-only scope, optimizer coverage and frozen-state audit."""
from __future__ import annotations
import hashlib
import json
import torch


def adapter_prefix(model, adapter):
    names=[name for name,module in model.named_modules() if module is adapter]
    if len(names)!=1:
        raise ValueError('adapter must be registered exactly once on the model')
    return names[0]+'.' if names[0] else ''


def validate_control_structure(adapter):
    mode=adapter.control_mode
    if mode=='top2':
        valid=adapter.router is not None and len(adapter.experts)==4
    elif mode=='uniform_all':
        valid=adapter.router is None and len(adapter.experts)==4
    elif mode=='shared_only':
        valid=(adapter.router is None and not len(adapter.experts)
               and adapter.peer_aggregator is None and adapter.view_bank is None)
    else:
        valid=False
    if not valid:
        raise ValueError('model control structure differs from its declared control mode')


def validate_scope(model, adapter):
    adapter_prefix(model,adapter)
    validate_control_structure(adapter)
    expected={id(p) for p in adapter.parameters()}
    actual={id(p) for p in model.parameters() if p.requires_grad}
    if not expected or expected!=actual:
        raise ValueError('trainable scope does not equal the declared adapter parameter set')
    return {'control_mode':adapter.control_mode,
            'trainable_parameter_count':sum(p.numel() for p in adapter.parameters()),
            'trainable_parameter_names':[n for n,p in model.named_parameters() if p.requires_grad]}


def configure_trainable_scope(model, adapter):
    adapter_prefix(model,adapter)
    validate_control_structure(adapter)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        parameter.grad=None
    for parameter in adapter.parameters():
        parameter.requires_grad_(True)
    return validate_scope(model,adapter)


def build_optimizer(model, adapter, *, learning_rate, weight_decay=1e-4):
    validate_scope(model,adapter)
    if learning_rate<=0 or weight_decay<0:
        raise ValueError('invalid optimizer learning rate or weight decay')
    optimizer=torch.optim.AdamW(list(adapter.parameters()),lr=learning_rate,
                                weight_decay=weight_decay,betas=(.9,.999),eps=1e-8)
    def finite_after_step(_optimizer,_args,_kwargs):
        invalid=[name for name,p in adapter.named_parameters() if not torch.isfinite(p).all().item()]
        if invalid:
            raise FloatingPointError(f'nonfinite parameters after optimizer step: {invalid}')
    optimizer.register_step_post_hook(finite_after_step)
    return optimizer


def validate_gradients(model, adapter):
    validate_scope(model,adapter)
    norms={};missing=[]
    for name,parameter in model.named_parameters():
        if parameter.grad is None:
            if parameter.requires_grad:missing.append(name)
            continue
        if not parameter.requires_grad:
            raise RuntimeError(f'frozen parameter received a gradient: {name}')
        if not torch.isfinite(parameter.grad).all().item():
            raise FloatingPointError(f'nonfinite gradient: {name}')
        norms[name]=float(parameter.grad.detach().float().norm().cpu())
    return {'norms':norms,'parameters_without_gradient':missing,
            'control_mode':adapter.control_mode,'scope_pass':True,'finite_pass':True}


def frozen_state_fingerprint(model, adapter):
    """Hash all non-adapter parameters AND buffers, rather than trainable snapshots."""
    prefix=adapter_prefix(model,adapter)
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        if not prefix or name.startswith(prefix):
            continue
        tensor=value.detach().cpu().contiguous()
        digest.update(json.dumps([name,str(tensor.dtype),list(tensor.shape)],separators=(',',':')).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
