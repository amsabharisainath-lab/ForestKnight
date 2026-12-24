"""Steps 3 & 5: BioCLIP 2 (naming + unknown detection) and DINOv2-base (unknown clustering)."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import open_clip
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel


class BioCLIP2Embedder:
    """BioCLIP 2 wrapper for normalized crop embeddings and zero-shot text classification."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "hf-hub:imageomics/bioclip-2"
        )
        self.tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized BioCLIP 2 image embeddings (N, D)."""
        if not images:
            return np.zeros((0, 768), dtype=np.float32)

        feats = []
        for i in range(0, len(images), batch_size):
            batch = [self.preprocess(im.convert("RGB")) for im in images[i : i + batch_size]]
            tensor = torch.stack(batch).to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                emb = self.model.encode_image(tensor)
                emb = emb / emb.norm(dim=-1, keepdim=True)
            feats.append(emb.float().cpu().numpy())
        return np.vstack(feats)

    @torch.no_grad()
    def encode_species_prompts(self, species_names: List[str]) -> np.ndarray:
        """Return L2-normalized text embeddings for species prompts."""
        prompts = [f"A photo of {name}, a species of organism." for name in species_names]
        tokens = self.tokenizer(prompts).to(self.device)
        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            text_emb = self.model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return text_emb.float().cpu().numpy()

    def zero_shot_probs(
        self, image_emb: np.ndarray, text_emb: np.ndarray
    ) -> np.ndarray:
        """Compute softmax probabilities from normalized image & text embeddings."""
        logit_scale = float(self.model.logit_scale.exp().detach().cpu().item())
        logits = logit_scale * (image_emb @ text_emb.T)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l, axis=-1, keepdims=True)


class DINOv2Embedder:
    """DINOv2-base wrapper for grouping unknown animal crops."""

    def __init__(self, model_id: str = "facebook/dinov2-base", device: Optional[str] = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    @torch.no_grad()
    def encode_images(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Return L2-normalized DINOv2 CLS embeddings (N, 768)."""
        if not images:
            return np.zeros((0, 768), dtype=np.float32)

        feats = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i : i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                out = self.model(**inputs)
                cls_emb = out.last_hidden_state[:, 0, :]
                cls_emb = cls_emb / cls_emb.norm(dim=-1, keepdim=True)
            feats.append(cls_emb.float().cpu().numpy())
        return np.vstack(feats)


class GlobalBioCLIPClassifier:
    """pybioclip TreeOfLifeClassifier (BioCLIP 2) with hierarchical rank fallback."""

    def __init__(
        self,
        device: Optional[str] = None,
        species_cutoff: float = 0.50,
        rank_cutoff: float = 0.55,
    ) -> None:
        from bioclip import Rank, TreeOfLifeClassifier

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier = TreeOfLifeClassifier(device=self.device)
        self.Rank = Rank
        self.species_cutoff = float(species_cutoff)
        self.rank_cutoff = float(rank_cutoff)

    def predict_crop(self, image_path: str) -> Dict[str, object]:
        """Predict species (top 3), taxonomy, and reliable rank fallback."""
        sp_preds = self.classifier.predict(image_path, self.Rank.SPECIES)
        top3 = [
            {
                "species": p.get("species", ""),
                "common_name": p.get("common_name", "") or p.get("species", ""),
                "genus": p.get("genus", ""),
                "family": p.get("family", ""),
                "class": p.get("class", ""),
                "kingdom": p.get("kingdom", ""),
                "score": round(float(p.get("score", 0.0)), 4),
            }
            for p in sp_preds[:3]
        ]

        best = top3[0] if top3 else {}
        is_animal = best.get("kingdom", "") == "Animalia"
        if not is_animal:
            # Check Animalia kingdom probability in case top species was plant/fungi
            k_preds = self.classifier.predict(image_path, self.Rank.KINGDOM)
            animal_score = next(
                (float(p["score"]) for p in k_preds if p.get("kingdom") == "Animalia"),
                0.0,
            )
            if animal_score < 0.50:
                return {
                    "is_animal": False,
                    "global_id": f"non-animal ({best.get('kingdom', 'background')})",
                    "reliable_rank": "kingdom",
                    "top3": top3,
                    "taxonomy": {
                        "kingdom": best.get("kingdom", ""),
                        "class": best.get("class", ""),
                        "family": best.get("family", ""),
                        "genus": best.get("genus", ""),
                    },
                }

        if best.get("score", 0.0) >= self.species_cutoff:
            cname = best["common_name"]
            sname = best["species"]
            global_id = f"{cname} ({sname})" if cname and cname.lower() != sname.lower() else sname
            reliable_rank = "species"
        else:
            # Fall back up the taxonomic hierarchy to the first reliable rank
            global_id = f"uncertain animal (class {best.get('class', 'unknown')})"
            reliable_rank = "class"
            for r_enum, r_name in [
                (self.Rank.GENUS, "genus"),
                (self.Rank.FAMILY, "family"),
                (self.Rank.ORDER, "order"),
                (self.Rank.CLASS, "class"),
            ]:
                r_preds = self.classifier.predict(image_path, r_enum)
                if r_preds and float(r_preds[0].get("score", 0.0)) >= self.rank_cutoff:
                    val = r_preds[0].get(r_name, "")
                    hint = best.get("common_name") or best.get("family") or ""
                    global_id = f"{hint} ({r_name} {val}, score={r_preds[0]['score']:.2f})" if hint else f"{r_name} {val}"
                    reliable_rank = r_name
                    break

        return {
            "is_animal": True,
            "global_id": global_id,
            "reliable_rank": reliable_rank,
            "top3": top3,
            "taxonomy": {
                "kingdom": best.get("kingdom", ""),
                "class": best.get("class", ""),
                "family": best.get("family", ""),
                "genus": best.get("genus", ""),
            },
        }
