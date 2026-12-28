"""The smaller cut (SPLIT.md): only the experts' three matrix products are proved, and the checker does all between them.

A row is one use of an expert, with public n, h and the claimed gate, up and y:
    gate = RN(W1 n),   up = RN(W3 n),   y = RN(W2 h)
The checker makes n and h itself, with DeepSeek's own cap, curve, weight and FP8 roundings, from the gate and up that it was sent.
RN is the nearest bf16 number to the exact sum. The public files use the second stack ("safeguard"), separately from the experts.
In edge mode the checker requests RN(S + g (S - v)) = v. Contraction toward the center gives RN(S) = v as well.
"""
from dataclasses import replace

import split.model  # the kinds of entries
from functions.exact.rules import *
from plan.limbs import LimbedFold
from plan.tensors import size
from split.rules import CARRY

PRODUCTS = {"gate": ("n", "gate"), "up": ("n", "up"), "y": ("h", "down")}  # the output -> its input and matrix


class Linear(Exact):
    readers = READERS | dict.fromkeys(PRODUCTS, "")

    def describe(self):
        header = self.F.program.header
        header["model"] = f"DeepSeek's experts, products alone, framed as {self.shape}"
        header["config"].pop("private")  # raw files only, no private.json overrides

    def layer(self, number):
        F, T, D, N, E = self.F, self.T, self.D, self.N, self.E
        own, on = lambda x: (self.owner, E[1], x), self.on
        at = f"layer{number}/"
        shapes = {"gate": (own(D), N), "up": (own(D), N), "down": (own(N), D)}
        weights = self.declare(f"experts{number}", {f"experts{number}/{k}": s for k, s in shapes.items()})
        w = {k: weights[f"experts{number}/{k}"] for k in shapes}
        p = {k: self.public[f"public{number}/{k}"] for k in on}
        F.fetch(w), F.fetch(p), F.wait(w), F.wait(p)

        chosen = F.table(at + "chosen", T[1:3], E, T[3], {"on": 1}, hashed=True)
        self.sites.unhashed.append(chosen)
        digit = lambda i: p["small"].at({self.small: i})
        F.exact(chosen.on.sum(E) - 1)
        F.exact((chosen.on * F.public(E, range(size(E)))).sum(E) - digit(0) * CARRY - digit(1))
        choice = F.buffer(at + "choice", "list", T)
        F.call("split_choice", {}, {"small": p["small"]}, {"choice": choice})
        F.call("ends_onehot", {"divisor": 1, "size": size(E)}, {"tokens": choice},
               {"table": chosen, "list": (where := F.buffer(at + "chosen_list", "list", T))})
        hot = chosen.on.hot(E, where).at({E[0]: self.owner})

        given = {}
        for key in "nh":
            given[key] = F.stored(at + key, p[key], (T, on[key]), "bf16")
            F.call("split_copy", {}, {"in": p[key]}, {"out": given[key]})
        for out, (key, matrix) in PRODUCTS.items():
            [site] = self.table(out, ["stream"], on[out])
            x = given[key]
            S = (x * hot * w[matrix]).sum(on[key], self.owner, E[1])
            reads = {"in": x, "weights": w[matrix], "choice": choice}
            writes = site.roles()
            if self.config.get("edge"):
                # The checker enforces both grids. Name the dot once so the fold never expands g over the experts.
                p[key].grid = -31
                g = p[out + "_g"]
                g.grid = -39
                raw = Sums(F, at + out + "/raw", (T, on[out]))
                S = raw.equals(S, kept=True)
                writes.update(raw=raw.buffers["distances"])
                S = S + g * (S - p[out])
                reads.update(g=g, v=p[out])
            site.equals(S)
            F.call("split_product", {}, reads, writes)
            F.exact(site.value - p[out])
        self.due[0] += [chosen, w, p]
        self.tick()

    def public_rows(self):
        # No safeguards here. Use their independent tree and running fold, with four limbs per bf16.
        self.F.program.header["safeguard"] = "DeepSeek's public expert rows"
        if self.F.plan:
            e = self.F.engine
            e.second_settings = replace(e.second_settings, limbs=4)
            e.second = LimbedFold(e, e.second_settings)
        self.small = axes(small=8)
        self.on = dict(n=self.D, h=self.N, gate=self.N, up=self.N, y=self.D, small=self.small)
        if self.config.get("edge"):
            self.on.update({k + "_g": self.on[k] for k in PRODUCTS})
        layers = range(self.config["layers"])
        self.public = self.declare("safeguard", {f"public{i}/{k}": (self.T, x) for i in layers for k, x in self.on.items()})

    def run(self):
        self.public_rows()
        for number in range(self.config["layers"]):
            self.prefix = f"layer{number}/"
            with self.F.tag(f"layer{number}"):
                self.layer(number)
        self.tick()
        return self.F
