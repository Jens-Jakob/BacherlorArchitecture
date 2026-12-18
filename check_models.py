import torch

from models import build_v2, build_v3


def count(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


# NUM_CLASSES matches the output head for predictions on specific domain (SCF)
NUM_CLASSES = 22

torch.manual_seed(0)
x = torch.randn(2, 3, 364, 272)   # Input dimension match SCF 

for name, build in [("v2", build_v2), ("v3", build_v3)]:
    for size in ["small", "medium", "large"]:
        model = build(size, num_classes=NUM_CLASSES).eval()
        params_train = count(model)

        with torch.no_grad():
            before = model(x)
            model.reparameterize()
            after = model(x)
        params_deploy = count(model)

        # Sanity check because folded model should give the same output or about.
        diff = ((after - before).abs().max() / before.abs().max()).item()
        print(f"{name} {size:6s}  training {params_train:5.2f} M  deployed {params_deploy:5.2f} M  "
              f"output diff after folding {diff:.1e}")
