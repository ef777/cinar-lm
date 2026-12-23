"""Control experiment v2.6 training loss. No change to evaluation or inference.
Attach to the first LieTarama module; pass only the packed training batch as X.
"""
import torch
import torch.nn.functional as F


def groups(states, tokens, equal=64001, first_label=64010, num_classes=6):
    """Class centers over final states in this batch only. Never use labels as input."""
    y = tokens[:,1:] - first_label
    mask = (tokens[:,:-1] == equal) & (y >= 0) & (y < num_classes)
    hot = (y[...,None] == torch.arange(num_classes, device=y.device)) & mask[...,None]
    hot = hot.float().reshape(-1, num_classes)
    h = states.float().flatten(0, 1)
    n = hot.sum(0).clamp_min(1)
    denom = hot.sum().clamp_min(1)
    centers = (hot.T @ h) / n[:,None]
    diff = (h - hot @ centers).square().mean(-1)
    within = (diff * hot.sum(1)).sum() / denom
    return within, hot, denom


class FinalStateLoss:
    def __init__(self, model):
        self.state = None
        def capture(layer, inputs, outputs):
            if torch.is_grad_enabled() and model.training:
                self.state = outputs[1]
        self.hook = model.b[0].lie.register_forward_hook(capture)

    def close(self):
        self.hook.remove()
        self.state = None

    def __call__(self, logits, tokens, progress, answer_weight=.15, center_weight=1.0):
        """logits=M(X[:,:-1]), tokens=X, progress=step/total_steps."""
        state, self.state = self.state, None
        if state is None:
            raise RuntimeError("Attach FinalStateLoss before forward in training mode")
        nll = F.cross_entropy(logits.flatten(0,1),tokens[:,1:].flatten(),reduction='none')
        spread, hot, count = groups(state,tokens)
        final_ce = (nll * hot.sum(1)).sum() / count
        # Do not pull states together before the readout begins separating classes.
        ramp = min(1.,max(0.,(progress - .13)/.17))
        loss = nll.mean() + answer_weight * final_ce + center_weight * ramp * spread
        return loss, final_ce.detach(), spread.detach()
