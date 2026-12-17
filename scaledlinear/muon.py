import torch
from torch.optim import Optimizer


def use_muon(name, param):
    if "emb" in name or "head" in name:
        return False
    return param.ndim == 2


def use_weight_decay(name, param):
    return use_muon(name, param) or "norm.weight" in name


def route_params(named_params):
    adamw, adam, muon = [], [], []
    for name, param in named_params:
        if use_muon(name, param):
            muon.append(param)
        elif use_weight_decay(name, param):
            adamw.append(param)
        else:
            adam.append(param)
    return adam, adamw, muon


class MuonAdamW(Optimizer):
    def __init__(
        self,
        named_params,
        adam_lr=3e-4,
        adam_betas=(0.9, 0.999),
        muon_lr=3e-3,
        muon_momentum=0.95,
        weight_decay=0.01,
    ):
        named_params = list(named_params)
        super().__init__([p for n, p in named_params], defaults={})
        adam_params, adamw_params, muon_params = route_params(named_params)
        adamw_groups = [
            {"params": adamw_params, "weight_decay": weight_decay},
            {"params": adam_params, "weight_decay": 0.0},
        ]
        self.adamw = torch.optim.AdamW(
            adamw_groups,
            lr=adam_lr,
            betas=adam_betas,
            fused=True,
        )
        self.muon = torch.optim.Muon(
            muon_params,
            lr=muon_lr,
            momentum=muon_momentum,
            weight_decay=weight_decay,
        )

        self.param_groups = self.adamw.param_groups + self.muon.param_groups

    def step(self, closure=None):
        self.muon.step()
        self.adamw.step()

    def zero_grad(self, set_to_none=True):
        self.muon.zero_grad(set_to_none)
        self.adamw.zero_grad(set_to_none)

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state_dict):
        self.adamw.load_state_dict(state_dict["adamw"])
        self.muon.load_state_dict(state_dict["muon"])
        self.param_groups = self.adamw.param_groups + self.muon.param_groups
