"""Early real two-rank FNO compatibility gate, before the larger local experiment."""

import torch
import torch.distributed as dist
from itwinai.torch.distributed import TorchDDPStrategy
from model import distributed_fno
from upstream import tutorial


def main():
    assert not torch.cuda.is_available()
    strategy = TorchDDPStrategy(backend="gloo")
    strategy.init()
    try:
        assert strategy.global_world_size() == 2
        torch.manual_seed(0)
        model = distributed_fno(modes=4, width=8)
        # Same seed and inputs: compare every forward value and every gradient
        # before taking the distributed step on rank-local samples.
        torch.manual_seed(0)
        original = tutorial.FNO2d(modes=4, width=8)
        x = torch.randn(2, 16, 16)
        expected, actual = original(x), model(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        expected.square().mean().backward()
        actual.square().mean().backward()
        adapted = dict(model.named_parameters())
        for name, param in original.named_parameters():
            ref = param.grad
            if ref.is_complex():
                parent, weight = name.rsplit(".", 1)
                name = f"{parent}.parametrizations.{weight}.original"
                ref = torch.view_as_real(ref)
            torch.testing.assert_close(adapted[name].grad, ref, atol=0, rtol=0)
        model.zero_grad(set_to_none=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        model, optimizer, _ = strategy.distributed(model, optimizer)
        assert isinstance(model, torch.nn.parallel.DistributedDataParallel)
        torch.manual_seed(123 + dist.get_rank())
        pred = model(torch.randn(2, 16, 16))
        loss = pred.square().mean()
        loss.backward()
        optimizer.step()
        for param in model.parameters():
            root = param.detach().clone()
            dist.broadcast(
                torch.view_as_real(root) if root.is_complex() else root, src=0
            )
            torch.testing.assert_close(param, root, rtol=0, atol=0)
        print(
            f"rank={dist.get_rank()} world={dist.get_world_size()} "
            f"backend={dist.get_backend()} strategy={type(strategy).__name__} "
            f"device={pred.device} synchronized=True",
            flush=True,
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
