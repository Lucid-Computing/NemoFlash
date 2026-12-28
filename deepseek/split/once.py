"""First tie and finite bf16 proof for Linear's public rows."""
from plan.named import tagged
from plan.once import Once
from plan.tensors import Axis
from split.linear import Linear


class Public(Linear):
    def __init__(self, config, **options):
        super().__init__(config, once="safeguard", **options)

    def run(self):
        F, p = self.F, self.F.program
        self.public_rows()
        p.header["safeguard"] += ", for " + tagged(p.header["model"].encode())
        facts = Once(F)
        F.fetch(self.public)
        F.wait(self.public)
        for array in self.public.values():
            facts.bf16(array)
        # Once requires nonempty advice before drawing set points. No auxiliary numbers are needed.
        facts.limbs(p.zero(p.field("blank", True, col=32)), (F.card, Axis("blank", 32)), 1, 7)
        facts.prove()
        return F
