from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import LogOutput, ModernBertClassifier


# output có thêm logit từng dòng và loss phụ
@dataclass
class LineOutput(LogOutput):
    line_logits: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


# trung bình các token của cùng một dòng
def line_pool(h, token_line, n_lines):
    onehot = (token_line.unsqueeze(-1) == torch.arange(n_lines, device=h.device)).to(h.dtype)
    summed = torch.einsum("btl,bth->blh", onehot, h)
    count = onehot.sum(1).unsqueeze(-1).clamp(min=1)
    return (summed / count).float()


# ModernBERT thêm head chấm từng dòng, loss dòng cộng vào loss cửa sổ
class LineSupervisedClassifier(ModernBertClassifier):
    def __init__(self, *args, line_loss_weight: float = 1.0, line_label_smoothing: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.pooling == "attention", "line supervision is implemented for attention pooling only"
        self.line_head = nn.Linear(self.encoder.config.hidden_size, self.num_labels)
        self.line_loss_weight = line_loss_weight
        self.line_label_smoothing = line_label_smoothing

    def forward(self, input_ids, attention_mask, token_line=None, line_labels=None, **kwargs):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        h = out.last_hidden_state
        pooled = self.pool_attn(h, attention_mask).float()
        line_logits, aux = None, None
        with torch.autocast(pooled.device.type, enabled=False):
            logits = self.classifier(pooled)
            if token_line is not None and line_labels is not None:
                line_logits = self.line_head(line_pool(h, token_line, line_labels.shape[1]))
                keep = line_labels != -100
                if self.line_loss_weight > 0 and keep.any():
                    aux = self.line_loss_weight * F.cross_entropy(
                        line_logits[keep], line_labels[keep], label_smoothing=self.line_label_smoothing)
        return LineOutput(logits=logits, embeddings=pooled, line_logits=line_logits, aux_loss=aux)
