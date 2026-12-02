"""Rank all archive labels using Notebook 13's mean answer log probability."""
from math import isfinite

from qwen_archive import QwenArchive


class Ranker(QwenArchive):
    def __init__(self):
        super().__init__()
        self.suffixes = None

    def rank(self, image):
        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": self.prompt},
        ]}]
        with torch.inference_mode():
            prefix = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt",
            ).to(self.device)
            length = prefix.input_ids.shape[1]
            if self.suffixes is None:
                suffixes = {}
                for label in self.labels:
                    inputs = self.processor.apply_chat_template(
                        messages + [{"role": "assistant", "content": [
                            {"type": "text", "text": label},
                        ]}], tokenize=True, return_dict=True, return_tensors="pt",
                    ).to(self.device)
                    if not torch.equal(inputs.input_ids[:, :length], prefix.input_ids):
                        raise ValueError(f"Chat template changed the prompt tokens for {label}")
                    answer = inputs.input_ids[0, length:].tolist()
                    while answer and answer[-1] in self.special_ids:
                        answer.pop()
                    positions = [i for i, token in enumerate(answer) if token not in self.special_ids]
                    if not positions:
                        raise ValueError(f"No scoreable tokens for {label}")
                    suffixes[label] = (answer, positions)
                self.suffixes = suffixes

            # Prefill the image and prompt once. Reuse its KV cache for each
            # candidate, removing only the candidate tokens between forwards.
            head = self.model(**prefix, use_cache=True, logits_to_keep=1)
            cache = head.past_key_values
            rope_offset = self.model.get_base_model().model.rope_deltas
            first = head.logits[0, -1].float().log_softmax(-1)
            scores = []
            for label, (answer, positions) in self.suffixes.items():
                tokens = torch.tensor(answer, device=self.device)
                total = first[tokens[0]] if 0 in positions else first.new_zeros(())
                later = [index for index in positions if index]
                if later:
                    tail = tokens[:-1].unsqueeze(0)
                    cache_positions = torch.arange(length, length + tail.shape[1], device=self.device)
                    result = self.model(
                        input_ids=tail, past_key_values=cache, use_cache=True,
                        position_ids=(cache_positions[None, :] + rope_offset
                                      if rope_offset is not None else cache_positions[None, :]),
                        attention_mask=prefix.attention_mask.new_ones((1, length + tail.shape[1])),
                        logits_to_keep=torch.tensor([i - 1 for i in later], device=self.device),
                    )
                    logits = result.logits[0].float().log_softmax(-1)
                    total = total + logits.gather(1, tokens[later, None]).sum()
                    cache.crop(-tail.shape[1])
                scores.append(total / len(positions))
            ranked = sorted(zip(self.suffixes, torch.stack(scores).tolist()),
                            key=lambda item: item[1], reverse=True)
            if any(not isfinite(score) for _, score in ranked):
                raise ValueError("Model returned a non-finite candidate score.")
            return [{"label": label, "score": score} for label, score in ranked[:2]]
