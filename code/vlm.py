"""VLM wrapper: prompt building, greedy / beam generation, teacher-forced candidate scoring.
Supports Qwen2.5-VL (7B, 3B) and Qwen2-VL-2B (same chat format)."""
import os, math
import torch
from PIL import Image
from transformers import AutoProcessor

MODELS = {
    'qwen7b': 'Qwen/Qwen2.5-VL-7B-Instruct',
    'qwen3b': 'Qwen/Qwen2.5-VL-3B-Instruct',
    'qwen2b': 'Qwen/Qwen2-VL-2B-Instruct',
}
PROMPT = 'What Hindi word is written in this image? Answer with the word only.'
PROMPT_NOIMG = 'Write a Hindi word. Answer with the word only.'
H = 112  # all crops are resized to this height (aspect kept) before the VLM


W = 448  # fixed canvas: identical token count for every image -> exact batching, no padding


def prep(im):
    """Fit the crop (aspect kept) into a fixed H x W white canvas, left-aligned and vertically centred."""
    im = im.convert('RGB'); w, h = im.size
    sc = min(H / h, W / w)
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    c = Image.new('RGB', (W, H), (255, 255, 255))
    c.paste(im.resize((nw, nh), Image.BICUBIC), (0, (H - nh) // 2))
    return c


class VLM:
    def __init__(self, key, device='cuda'):
        mid = MODELS[key]
        if key.startswith('qwen') and key != 'qwen2b':
            from transformers import Qwen2_5_VLForConditionalGeneration as M
        else:
            from transformers import Qwen2VLForConditionalGeneration as M
        self.model = M.from_pretrained(mid, torch_dtype=torch.bfloat16, attn_implementation='sdpa').to(device).eval()
        self.proc = AutoProcessor.from_pretrained(mid, min_pixels=28 * 28 * 4, max_pixels=28 * 28 * 256)
        self.tok = self.proc.tokenizer
        self.dev = device
        self.eos = self.tok.convert_tokens_to_ids('<|im_end|>')

    def _text(self, with_image=True):
        if with_image:
            msg = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
        else:
            msg = [{'role': 'user', 'content': [{'type': 'text', 'text': PROMPT_NOIMG}]}]
        return self.proc.apply_chat_template(msg, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, ims, beams=1, nret=1, max_new=24):
        self.tok.padding_side = 'left'
        x = self.proc(text=[self._text()] * len(ims), images=[prep(i) for i in ims], return_tensors='pt', padding=True, padding_side='left').to(self.dev)
        kw = dict(max_new_tokens=max_new, do_sample=False, num_beams=beams, num_return_sequences=nret,
                  output_scores=beams > 1, return_dict_in_generate=True, length_penalty=1.0)
        if beams == 1:
            kw.update(temperature=None, top_p=None, top_k=None)
        o = self.model.generate(**x, **kw)
        seq = o.sequences[:, x.input_ids.shape[1]:]
        txt = self.tok.batch_decode(seq, skip_special_tokens=True)
        sc = o.sequences_scores.float().cpu().tolist() if beams > 1 else [0.0] * len(txt)
        return [t.strip() for t in txt], sc

    @torch.no_grad()
    def score(self, ims, cands, bs=48):
        """Teacher-forced log p(cand | image) summed over answer tokens + <|im_end|>.
        ims: list of PIL images or None (None = text-only, no-image prompt). Returns (sum_logp, n_tokens)."""
        out_lp, out_n = [None] * len(cands), [None] * len(cands)
        order = sorted(range(len(cands)), key=lambda i: len(cands[i]))
        for b0 in range(0, len(order), bs):
            idx = order[b0:b0 + bs]
            bi = [ims[i] for i in idx]
            noimg = bi[0] is None
            self.tok.padding_side = 'right'
            if noimg:
                x = self.proc(text=[self._text(False)] * len(idx), return_tensors='pt', padding=True)
            else:
                x = self.proc(text=[self._text()] * len(idx), images=[prep(i) for i in bi], return_tensors='pt', padding=True)
            ids, att, lab = [], [], []
            for k, i in enumerate(idx):
                p = x.input_ids[k][x.attention_mask[k].bool()].tolist()
                a = self.tok(cands[i], add_special_tokens=False).input_ids + [self.eos]
                ids.append(p + a); lab.append([-100] * len(p) + a)
            L = max(map(len, ids)); pad = self.tok.pad_token_id
            I = torch.full((len(ids), L), pad); A = torch.zeros((len(ids), L), dtype=torch.long); Y = torch.full((len(ids), L), -100)
            for k in range(len(ids)):
                n = len(ids[k]); I[k, :n] = torch.tensor(ids[k]); A[k, :n] = 1; Y[k, :n] = torch.tensor(lab[k])
            kw = dict(input_ids=I.to(self.dev), attention_mask=A.to(self.dev))
            if not noimg:
                kw.update(pixel_values=x.pixel_values.to(self.dev), image_grid_thw=x.image_grid_thw.to(self.dev))
            logits = self.model(**kw).logits[:, :-1].float()
            Y = Y[:, 1:].to(self.dev)
            lp = torch.log_softmax(logits, -1).gather(-1, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            m = (Y != -100).float()
            s = (lp * m).sum(1).cpu().tolist(); n = m.sum(1).cpu().tolist()
            for k, i in enumerate(idx):
                out_lp[i] = s[k]; out_n[i] = int(n[k])
        return out_lp, out_n

    @torch.no_grad()
    def score_prefix(self, im, cands, bs=128):
        """Same quantity as score() but for many candidates under ONE conditioning input (image or None):
        the prompt(+image) prefix is prefilled once and its KV cache is shared by all candidates.
        Returns (sum_logp list, n_tokens list, per-token logp lists)."""
        from transformers import DynamicCache
        if im is None:
            x = self.proc(text=[self._text(False)], return_tensors='pt').to(self.dev)
            pre = dict(input_ids=x.input_ids, attention_mask=x.attention_mask)
        else:
            x = self.proc(text=[self._text()], images=[prep(im)], return_tensors='pt').to(self.dev)
            pre = dict(input_ids=x.input_ids, attention_mask=x.attention_mask, pixel_values=x.pixel_values,
                       image_grid_thw=x.image_grid_thw)
        self.model.model.rope_deltas = None
        o = self.model(**pre, use_cache=True)
        first = torch.log_softmax(o.logits[0, -1].float(), -1)
        rd = self.model.model.rope_deltas  # (1,1) M-RoPE offset of text positions after the image
        rd = torch.zeros(1, 1, dtype=torch.long) if rd is None else rd.reshape(1, 1).long()
        kv = o.past_key_values
        legacy = [(kv.layers[l].keys, kv.layers[l].values) for l in range(len(kv.layers))] if hasattr(kv, 'layers') else kv.to_legacy_cache()
        Lp = x.input_ids.shape[1]
        toks = [self.tok(c, add_special_tokens=False).input_ids + [self.eos] for c in cands]
        out_lp, out_n, out_tok = [], [], []
        for b0 in range(0, len(cands), bs):
            T = toks[b0:b0 + bs]; B = len(T); La = max(len(t) for t in T)
            lp0 = [first[t[0]].item() for t in T]
            if La == 1:
                out_lp += lp0; out_n += [1] * B; out_tok += [[v] for v in lp0]; continue
            I = torch.full((B, La - 1), self.tok.pad_token_id, dtype=torch.long)
            Y = torch.full((B, La - 1), -100, dtype=torch.long)
            for k, t in enumerate(T):
                I[k, :len(t) - 1] = torch.tensor(t[:-1]); Y[k, :len(t) - 1] = torch.tensor(t[1:])
            cache = DynamicCache()
            for l, (kk, vv) in enumerate(legacy):
                cache.update(kk.expand(B, -1, -1, -1).contiguous(), vv.expand(B, -1, -1, -1).contiguous(), l)
            att = torch.ones((B, Lp + La - 1), dtype=torch.long, device=self.dev)
            pos = torch.arange(Lp, Lp + La - 1, device=self.dev)
            pid = (pos.view(1, 1, -1) + rd.view(1, -1, 1).to(self.dev)).expand(3, B, -1).contiguous()
            lg = self.model(input_ids=I.to(self.dev), attention_mask=att, past_key_values=cache, cache_position=pos,
                            position_ids=pid, use_cache=True).logits.float()
            Y = Y.to(self.dev)
            lp = torch.log_softmax(lg, -1).gather(-1, Y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            m = (Y != -100)
            for k in range(B):
                rest = lp[k][m[k]].cpu().tolist()
                out_tok.append([lp0[k]] + rest); out_lp.append(lp0[k] + sum(rest)); out_n.append(1 + len(rest))
        return out_lp, out_n, out_tok
