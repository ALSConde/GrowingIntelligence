import torch
import torch.nn as nn
import torch.nn.functional as F
import avalanche.models as models
from avalanche.models import IncrementalClassifier

from models.layers.LinearAttention import LinearAttention
from models.Model_ECNN import ExpandableCNN, ExpandableCNNAttention


class ExpandableMLP(models.DynamicModule):
    _grow_in = staticmethod(ExpandableCNN._grow_in)
    _grow_out = staticmethod(ExpandableCNNAttention._grow_out)
    _grow_att_in = ExpandableCNNAttention._grow_att_in

    def __init__(
        self,
        width_mult: float = 1.0,
        initial_classes: int = 2,
        attention: bool = False,
        d_att: int = 128,
        mem_size: int = 32,
        in_features: int = 784,
        mem_mode: str = "append",
        mem_gain: float = 1.0,
        emb_dim: int = 0,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        w = max(1, int(round(400 * width_mult)))
        self.in_features = in_features
        self.attention_on = attention
        self.d_att = d_att
        self.widths = [w, w] + ([w] if attention else [])
        self.NAMES = ("fc1", "fc2") + (("proj3",) if attention else ())
        self.FC_IDS = tuple(range(len(self.widths)))
        self.fc1 = nn.Linear(in_features, w)
        self.fc2 = nn.Linear(w, w)
        if attention:
            self.attention = LinearAttention(
                w, w, d_att, mem_size=mem_size, mem_mode=mem_mode, mem_gain=mem_gain
            )
            self.proj3 = nn.Linear(d_att, w)
        # Embedding de largura FIXA antes do classificador: a expansão só aumenta a entrada dele,
        # então os protótipos de classe (emb_dim números por classe) valem entre etapas.
        if self.emb_dim > 0:
            self.embed = nn.Linear(w, self.emb_dim)
        self.classifier = IncrementalClassifier(
            self.emb_dim if self.emb_dim > 0 else w,
            initial_out_features=initial_classes,
        )
        self.proto_mode = (
            False  # ligado só pelo avaliador (o forward de treino/LwF não muda)
        )
        self.proto_scale = 16.0
        self.report_head = "linear"
        self.last_emb = None
        if self.emb_dim > 0:
            self.register_buffer("proto", torch.zeros(initial_classes, self.emb_dim))
            self.register_buffer(
                "proto_valid", torch.zeros(initial_classes, dtype=torch.bool)
            )

    def adaptation(self, experience):
        super().adaptation(experience)
        self.classifier.adaptation(experience=experience)
        self._sync_proto()

    @torch.no_grad()
    def _sync_proto(self):
        if self.emb_dim <= 0:
            return
        n = self.classifier.classifier.out_features
        have = self.proto.size(0)
        if have < n:
            dev = self.proto.device
            self.proto = torch.cat(
                [self.proto, torch.zeros(n - have, self.emb_dim, device=dev)]
            )
            self.proto_valid = torch.cat(
                [self.proto_valid, torch.zeros(n - have, dtype=torch.bool, device=dev)]
            )

    def _head(self, f):
        if self.emb_dim <= 0:
            return self.classifier(f)
        e = self.embed(f)
        self.last_emb = e
        if self.proto_mode and not self.training:
            en = F.normalize(e, dim=1)
            pn = F.normalize(self.proto, dim=1)
            logits = self.proto_scale * en @ pn.t()
            return logits.masked_fill(~self.proto_valid.unsqueeze(0), -1e4)
        return self.classifier(e)

    def forward_acts(self, x):
        x = x.reshape(x.size(0), -1)
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        acts = [h1, h2]
        if self.attention_on:
            h_att = self.attention(
                h2.unsqueeze(1), h1.unsqueeze(1), h1.unsqueeze(1)
            ).squeeze(1)
            h3 = self.proj3(h_att)
            acts.append(h3)
            return self._head(h3), acts
        return self._head(h2), acts

    def forward(self, x):
        return self.forward_acts(x)[0]

    def extractor_params(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith("classifier")
        )

    def unit_cost(self, i: int) -> int:
        w, d = self.widths, self.d_att
        n_cls = self.classifier.classifier.out_features
        if i == 0:
            return self.in_features + 1 + w[1] + (2 * d if self.attention_on else 0)
        head_out = self.emb_dim if self.emb_dim > 0 else n_cls
        if i == 1:
            return w[0] + 1 + (d if self.attention_on else head_out)
        return d + 1 + head_out

    def _grow_head_in(self, n):
        """Cresce a entrada da cabeça: do embedding (saída de largura fixa) ou do classificador."""
        if self.emb_dim > 0:
            e = self.embed
            self.embed = self._grow_in(
                e, n, lambda: nn.Linear(e.in_features + n, e.out_features)
            )
            return
        self._grow_classifier_in(n)

    def _grow_classifier_in(self, n):
        c = self.classifier.classifier
        self.classifier.classifier = self._grow_in(
            c, n, lambda: nn.Linear(c.in_features + n, c.out_features)
        )

    @torch.no_grad()
    def expand(self, i: int, n: int):
        if n <= 0:
            return
        if i == 0:
            self.fc1 = self._grow_out(self.fc1, n)
            g = self.fc2
            self.fc2 = self._grow_in(
                g, n, lambda: nn.Linear(g.in_features + n, g.out_features)
            )
            if self.attention_on:
                self._grow_att_in(self.attention, ("proj_K", "proj_V"), n)
        elif i == 1:
            self.fc2 = self._grow_out(self.fc2, n)
            if self.attention_on:
                self._grow_att_in(self.attention, ("proj_Q",), n)
            else:
                self._grow_head_in(n)
        else:
            self.proj3 = self._grow_out(self.proj3, n)
            self._grow_head_in(n)
        self.widths[i] += n
