
"""Phase 5 local L4 adapters. Legacy extraction implementations stay intact."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.common.contracts import fingerprint, require_extraction_split
from src.models.registry import create_adapter
from src.models.spans import caption_positions, map_image_expansion
from src.postlim.aya_setup import Aya, evidence as aya_evidence
from src.stage2.schema import check, plain
from src.stage3.data import _plan

from . import prompts
from .contracts import AYA


def select_decoder_offload(blocks, minimum_bytes):
    selected, total = [], 0
    for index in reversed(range(len(blocks))):
        block = blocks[index]
        eligible = [p for p in block.parameters() if p.device.type == "cuda"]
        if not eligible:
            continue
        total += sum(p.numel() * p.element_size() for p in eligible)
        selected.append(index)
        if total >= minimum_bytes:
            return selected, total
    check(False, "Insufficient CUDA-resident decoder weights for E31 offload")


@dataclass
class Prepared:
    inputs: object
    rendered: str
    ids: list
    image: list
    caption: list

    @property
    def last(self):
        non_padding = self.inputs["attention_mask"][0].nonzero().flatten().tolist()
        check(non_padding == list(range(len(self.ids))), "Unexpected padding or empty processor input")
        return non_padding[-1]


class UnsupportedOrderedPrompt(ValueError):
    """The model cannot establish the required ordered prompt contract."""


class P5Adapter:
    def __init__(self, model, store, plan, cache, *, large_gpu=False):
        import torch

        check(not large_gpu or model == "aya", "The large-GPU runtime is only configured for Aya E31")
        if not large_gpu:
            check(torch.cuda.is_available() and "L4" in torch.cuda.get_device_name(0)
                  and torch.cuda.is_bf16_supported(), "Select an NVIDIA L4 runtime with BF16")
        self.torch, self.key = torch, model
        if model == "aya":
            self.base = Aya(store.root, AYA["revision"], **({"large_gpu": True} if large_gpu else {}))
            anchored = plan["aya"]["value"]["configuration"]
            actual = self.base.configuration
            fields = ("checkpoint", "revision", "depth", "decoder_blocks", "width", "dtype", "attention",
                      "processor_class", "image_processor", "template_sha256", "versions")
            check(all(actual[k] == anchored[k] for k in fields), "Aya configuration differs from FIT features")
            self.config = {**anchored, "repeat_atol": 0., "repeat_rtol": 0.}
            self.blocks = self.base.model.get_decoder().layers
            self.image_ids = [self.base.processor.image_token_id]
        else:
            ref = plan["common"]["model_plans"][model]
            source = _plan(store, ref, "stage2_model_plan")
            cfg = plain(source["model_config"])
            check(all(cfg[k] == plan["models"][model][k] for k in ("checkpoint_id", "revision", "processor_revision",
                                                                 "tokenizer_revision", "attention_backend")),
                  "B1 and accepted model pins differ")
            # HFAdapter's cache lives below its root. P5 handles image resolution independently.
            self.base = create_adapter(model, cfg, Path(cache))
            self.config, self.blocks = cfg, self.base.blocks
            self.image_ids = cfg["image_token_ids"]
        self.root = store.root
        self.processor, self.model = self.base.processor, self.base.model
        self.midpoint = (len(self.blocks) + 1) // 2
        check(self.midpoint == plan["common"]["midpoints"][model], "Decoder midpoint differs")
        self.device = "cuda:0"
        self.image_cache = None
        self.e31_offloaded_blocks = []
        self.e31_offloaded_bytes = 0

    def enable_e31_weight_offload(self, minimum_bytes):
        from accelerate import cpu_offload

        check(self.key == "aya", "E31 weight offload is only configured for Aya")
        if self.e31_offloaded_bytes < minimum_bytes:
            indices, size = select_decoder_offload(self.blocks, minimum_bytes - self.e31_offloaded_bytes)
            for index in indices:
                cpu_offload(self.blocks[index], execution_device=self.torch.device(self.device))
            self.e31_offloaded_blocks.extend(i + 1 for i in indices)
            self.e31_offloaded_bytes += size
        self.torch.cuda.empty_cache()
        return {"decoder_blocks": list(self.e31_offloaded_blocks), "parameter_bytes": self.e31_offloaded_bytes,
                "execution_device": self.device}

    def enable_e31_disk_offload(self, cache):
        """Keep the native CUDA forward and page decoder weights from local SSD."""
        from shutil import disk_usage
        from tempfile import TemporaryDirectory
        from accelerate import disk_offload

        check(self.key == "aya" and not self.e31_offloaded_blocks, "Disk offload needs the original Aya decoder")
        size = sum(p.numel() * p.element_size() for p in self.blocks.parameters())
        root = Path(cache)
        root.mkdir(parents=True, exist_ok=True)
        check(disk_usage(root).free >= size + 1024**3, "Insufficient local disk for Aya E31 decoder weights")
        self.e31_disk_cache = TemporaryDirectory(prefix="aya-e31-", dir=root)
        for index, block in enumerate(self.blocks):
            disk_offload(block, offload_dir=str(Path(self.e31_disk_cache.name) / str(index)),
                         execution_device=self.torch.device(self.device))
        self.torch.cuda.empty_cache()
        return {"decoder_blocks": list(range(1, len(self.blocks) + 1)), "parameter_bytes": size,
                "execution_device": self.device, "storage": "local_disk"}

    def image(self, row):
        from hashlib import sha256
        from io import BytesIO
        from PIL import Image
        from src.common.storage import within

        key = (row.image_path, row.image_sha256)
        if self.image_cache is None or self.image_cache[0] != key:
            raw = within(self.root, row.image_path).read_bytes()
            check(sha256(raw).hexdigest() == row.image_sha256, "Image checksum mismatch")
            with Image.open(BytesIO(raw)) as image:
                self.image_cache = key, image.convert("RGB")
        return self.image_cache[1]

    def render(self, text, condition, generation):
        content = [] if condition == "caption_only" else [{"type": "image"}]
        if text is not None:
            content.append({"type": "text", "text": text})
        return self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=generation)

    def encode(self, rendered, image):
        options = ({"text_kwargs": {"add_special_tokens": False, "padding": False, "truncation": False}}
                   if self.key == "aya" else {"padding": False, "truncation": False, **self.config["processor_kwargs"]})
        return self.processor(text=[rendered], images=None if image is None else [image],
                              return_tensors="pt", **options)

    def prepare(self, row, condition, *, text=None, generation=False, purpose):
        require_extraction_split(row, purpose)
        check(condition in ("image_caption", "caption_only", "image_only"), "Unauthorized input condition")
        caption = None if condition == "image_only" else row.caption_text
        if not generation and caption is not None:
            text = "Caption:\n" + caption
        rendered = self.render(text, condition, generation)
        inputs = self.encode(rendered, None if condition == "caption_only" else self.image(row))
        ids = inputs["input_ids"][0].tolist()
        positions = [i for i, token in enumerate(ids) if token in self.image_ids]
        max_tokens = (self.model.config.text_config.max_position_embeddings
                      if self.key == "aya" else self.config["max_input_tokens"])
        check(0 < len(ids) <= max_tokens and bool(positions) == (condition != "caption_only")
              and "labels" not in inputs, "Token budget, image span or label injection violation")
        selected = []
        if caption is not None and not generation:
            tok = self.processor.tokenizer
            if self.key == "aya" and positions:
                selected = aya_evidence(self.processor, rendered, caption, ids)["positions"]
            else:
                text = (tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                        if self.key == "gemma" else rendered)
                pieces = tok(text, add_special_tokens=False, return_offsets_mapping=True)
                source = pieces["input_ids"]
                mapping = map_image_expansion(source, ids, self.image_ids)
                check(self.key != "gemma" or source == ids, "Gemma offset alignment differs")
                selected = [mapping[j] for j in caption_positions(text, caption, pieces["offset_mapping"],
                            [i in tok.all_special_ids for i in source],
                            [i for i, token in enumerate(source) if token in self.image_ids])]
            check(not positions or max(positions) < min(selected), "Image/Caption token ordering differs")
        prepared = Prepared(inputs, rendered, ids, positions, selected)
        prepared.last
        return prepared

    def options(self, prepared, row, condition):
        choices = prompts.continuation_ids(self.processor.tokenizer, prepared.rendered)
        if choices is None:
            return None
        image = None if condition == "caption_only" else self.image(row)
        for label, token in choices["ids"].items():
            encoded = self.encode(prepared.rendered + choices["prefix"] + label, image)
            if encoded["input_ids"][0].tolist() != prepared.ids + [token]:
                return None
        return choices

    def prepare_ordered(self, row, prefix_text, question_text, *, order, purpose, canonical=None):
        require_extraction_split(row, purpose)
        check(order in ("image_first", "caption_cue_first"), "Unexpected D2 prompt order")
        expected = canonical or self.prepare(row, "image_caption", text=prefix_text+question_text,
                                              generation=True, purpose=purpose)
        if order == "image_first":
            return expected
        from jinja2.exceptions import TemplateError

        content = [{"type":"text","text":prefix_text}, {"type":"image"}, {"type":"text","text":question_text}]
        try:
            rendered = self.processor.apply_chat_template([{"role":"user","content":content}],
                                                          tokenize=False,add_generation_prompt=True)
            match = self.processor.tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
            inputs = self.encode(rendered,self.image(row))
            ids = inputs["input_ids"][0].tolist()
            positions = [i for i,token in enumerate(ids) if token in self.image_ids]
            check(bool(positions) and len(positions)==len(expected.image)
                  and positions==list(range(positions[0],positions[-1]+1)), "Changed visual-token inventory")
            prefix = prefix_text.rstrip()
            check(rendered.count(prefix)==1 and rendered.count(question_text)==1, "Ordered text was changed")
            left = rendered.index(prefix)
            right = rendered.index(question_text,left+len(prefix))
            mapping = map_image_expansion(match["input_ids"],ids,self.image_ids)
            offsets = match["offset_mapping"]
            before = [j for i,j in mapping.items() if offsets[i][1]>left and offsets[i][0]<left+len(prefix)]
            after = [j for i,j in mapping.items() if offsets[i][1]>right and offsets[i][0]<right+len(question_text)]
            check(before and after and max(before)<min(positions)<=max(positions)<min(after),
                  "Ordered token spans could not be verified")
            limit = (self.model.config.text_config.max_position_embeddings if self.key=="aya"
                     else self.config["max_input_tokens"])
            check(len(ids)<=limit and "labels" not in inputs,"Ordered prompt violates token or label contract")
            prepared=Prepared(inputs,rendered,ids,positions,[])
            prepared.last
            return prepared
        except (ValueError, TypeError, TemplateError, NotImplementedError) as exc:
            raise UnsupportedOrderedPrompt(str(exc)) from exc

    def device_inputs(self, prepared):
        # Aya's verified historical extractor casts floating image tensors to BF16.
        if self.key == "aya":
            return prepared.inputs.to(self.device, dtype=self.torch.bfloat16)
        return prepared.inputs.to(self.device)

    def behavior(self, prepared, *, choices, limit, state=False, visual=False, intervention=None, state_depths=None):
        torch, captures = self.torch, {}
        token_count = len(prepared.ids)
        depths=tuple(state_depths or ())
        check(len(set(depths))==len(depths) and all(type(d) is int and 1<=d<=len(self.blocks) for d in depths),
              "Invalid D2 decoder depths")

        def collect(_module, _args, output):
            if "pre_answer" in captures or "visual" in captures:
                return
            h = output[0] if isinstance(output, tuple) else output
            check(tuple(h.shape[:2]) == (1, token_count), "First decoding call is not the full prefill")
            if state:
                captures["pre_answer"] = h[0, prepared.last].detach().float().cpu().numpy()
            if visual:
                captures["visual"] = h[0, prepared.image].mean(0).detach().float().cpu().numpy()

        handles = []
        applied = set()
        if intervention:
            check(all(type(depth) is int and 1 <= depth <= len(self.blocks) for depth in intervention),
                  "Invalid intervention layer")
            last = prepared.last

            def steer(depth, transform):
                def hook(_module, _args, output):
                    if depth in applied:
                        return None
                    hidden = output[0] if isinstance(output, tuple) else output
                    check(tuple(hidden.shape[:2]) == (1, token_count), "Intervention missed decoder prefill")
                    applied.add(depth)
                    row = transform(hidden[0, last])
                    if row is None:
                        return None
                    check(row.shape == hidden[0, last].shape and row.dtype == hidden.dtype
                          and row.device == hidden.device and bool(torch.isfinite(row).all()),
                          "Invalid intervention output")
                    hidden = hidden.clone()
                    hidden[0, last] = row
                    return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
                return hook

            for depth, transform in intervention.items():
                handles.append(self.blocks[depth - 1].register_forward_hook(steer(depth, transform)))
        if state or visual:
            handles.append(self.blocks[self.midpoint - 1].register_forward_hook(collect))
        def capture_depth(depth):
            key=f"d{depth}_pre_answer"
            def hook(_module,_args,output):
                if key not in captures:
                    hidden=output[0] if isinstance(output,tuple) else output
                    check(tuple(hidden.shape[:2])==(1,token_count),"Depth hook missed prefill")
                    captures[key]=hidden[0,prepared.last].detach().float().cpu().numpy()
            return hook
        for depth in depths:
            handles.append(self.blocks[depth-1].register_forward_hook(capture_depth(depth)))
        try:
            with torch.inference_mode():
                output = self.model.generate(
                    **self.device_inputs(prepared), do_sample=False, num_beams=1, max_new_tokens=limit,
                    return_dict_in_generate=True, output_logits=choices is not None, use_cache=True,
                )
        finally:
            for handle in handles:
                handle.remove()
        check(applied == set(intervention or ()), "Intervention did not reach each declared layer")
        check((not state or "pre_answer" in captures) and (not visual or "visual" in captures)
              and all(f"d{d}_pre_answer" in captures for d in depths)
              and all(np.isfinite(v).all() for v in captures.values()), "Missing or invalid hooked state")
        check(output.sequences[0, :token_count].tolist() == prepared.ids, "Generated prompt prefix differs")
        tail = output.sequences[0, token_count:].tolist()
        raw = self.processor.tokenizer.decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        scores = None
        if choices is not None:
            check(bool(output.logits), "Greedy decoder lost first-step raw logits")
            first = output.logits[0][0].float()
            scores = {k: float(first[v].item()) for k, v in choices["ids"].items()}
            check(all(np.isfinite(list(scores.values()))), "Invalid continuation logits")
            scores["yes_minus_no"] = scores["Yes"] - scores["No"]
        return raw, scores, captures, tail

    def canonical(self, prepared, *, depths, pool=False, visual=False, attention=False, encoder=False):
        check(self.key == "aya", "Canonical B2 feature lanes belong to Aya")
        torch = self.torch
        values = {}
        handles = []

        def retain(key, value):
            values[key] = value.detach().float().cpu().numpy()

        def collect(depth):
            def hook(_module, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                check(tuple(h.shape[:2]) == (1, len(prepared.ids)), "Unaligned canonical decoder hook")
                if pool:
                    retain(f"d{depth}_last_caption", h[0, prepared.caption[-1]])
                    retain(f"d{depth}_caption_mean", h[0, prepared.caption].mean(0))
                if visual:
                    retain(f"d{depth}_visual_mean", h[0, prepared.image].mean(0))
            return hook

        def encoder_hook(_module, _args, output):
            h = output.last_hidden_state
            h = h.flatten(0, -2).float().mean(0)
            check(bool(torch.linalg.vector_norm(h) > 0), "Degenerate vision encoder mean")
            retain("encoder", torch.nn.functional.normalize(h, dim=0))

        try:
            for depth in depths:
                handles.append(self.blocks[depth - 1].register_forward_hook(collect(depth)))
            if encoder:
                handles.append(self.model.model.vision_tower.register_forward_hook(encoder_hook))
            with torch.inference_mode():
                output = self.model(**self.device_inputs(prepared), use_cache=False,
                                    logits_to_keep=1, output_attentions=attention)
            if attention:
                check(output.attentions is not None and len(output.attentions) == len(self.blocks),
                      "Decoder attention is unavailable")
                for depth in depths:
                    tensor = output.attentions[depth - 1][0]
                    for site, query in (("attention_from_last_caption", prepared.caption[-1:]),
                                        ("attention_from_caption_mean", prepared.caption)):
                        weights = tensor[:, query, :].float().mean((0, 1)).cpu().numpy()
                        values[f"d{depth}_{site}"] = attention_partitions(weights, prepared.caption, prepared.image)
        finally:
            for handle in handles:
                handle.remove()
        check(values and all(np.isfinite(v).all() for v in values.values()), "Missing/nonfinite canonical output")
        check(not encoder or "encoder" in values, "Image encoder hook did not fire")
        return values


def attention_partitions(weights, caption, image):
    others = sorted(set(range(len(weights))) - set(caption) - set(image))
    check(caption and image and not set(caption) & set(image) and np.all(weights >= 0), "Invalid attention span")
    values = np.asarray([np.sum(weights[i], dtype=np.float64) for i in (image, caption, others)])
    total = float(values.sum())
    check(abs(total - 1) <= .02, "Unnormalized attention")
    result = (values / total).astype("<f4")
    check(abs(float(result.sum()) - 1) <= 1e-4, "Invalid float32 attention partitions")
    return result


def prompt_identity(prepared):
    return {"rendered_sha256": fingerprint(prepared.rendered), "processed_ids_sha256": fingerprint(prepared.ids),
            "pre_answer_index": prepared.last, "tokens": len(prepared.ids), "visual_tokens": len(prepared.image)}
