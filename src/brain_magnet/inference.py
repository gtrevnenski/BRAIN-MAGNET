"""Inference on genomic BED intervals or VCF SNVs using pretrained BRAIN-MAGNET."""

import csv
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from brain_magnet.model import CNN_STARR
from brain_magnet.train_cnn import make_X

SEQ_LEN = 1000


@dataclass(frozen=True)
class Region:
    chrom: str
    start: int  # 0-based, inclusive
    end: int    # 0-based, exclusive
    sequence: str
    pos: Optional[int] = None  # 1-based VCF coordinate
    ref: str = ""
    alt: str = ""


def centered_variant_region(genome, chrom, pos, ref):
    """Fetch the VCF inference window and verify its center against REF."""
    start = pos - 1 - SEQ_LEN // 2
    end = start + SEQ_LEN
    if start < 0 or end > len(genome[chrom]):
        raise ValueError(f"cannot center a {SEQ_LEN}-bp window on {chrom}:{pos}")
    sequence = str(genome[chrom][start:end]).upper()
    if sequence[SEQ_LEN // 2] != ref:
        raise ValueError(f"REF mismatch (VCF {ref}, FASTA {sequence[SEQ_LEN // 2]})")
    return Region(chrom, start, end, sequence, pos, ref)


def read_regions(path, kind, genome):
    """Yield BED regions or 1000-bp windows centered on VCF SNVs."""
    with open(path) as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#") or line.startswith(("track ", "browser ")):
                continue
            fields = line.split()
            if kind == "bed":
                if len(fields) < 3:
                    raise ValueError(f"{path}:{line_no}: expected BED3 columns")
                chrom, start, end = fields[0], int(fields[1]), int(fields[2])
                if start < 0 or not 0 < end - start <= SEQ_LEN:
                    raise ValueError(f"{path}:{line_no}: BED interval must be 1..1000 bp")
                if end > len(genome[chrom]):
                    raise ValueError(f"{path}:{line_no}: interval exceeds chromosome")
                sequence = str(genome[chrom][start:end]).upper()
                yield Region(chrom, start, end, sequence)
            elif kind == "vcf":
                if len(fields) < 5:
                    raise ValueError(f"{path}:{line_no}: expected VCF columns")
                chrom, pos, ref, alts = fields[0], int(fields[1]), fields[3].upper(), fields[4].upper().split(",")
                if len(ref) != 1 or ref not in "ACGT" or any(len(a) != 1 or a not in "ACGT" for a in alts):
                    raise ValueError(f"{path}:{line_no}: only SNVs are supported")
                try:
                    region = centered_variant_region(genome, chrom, pos, ref)
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
                for alt in alts:
                    yield Region(chrom, region.start, region.end, region.sequence, pos, ref, alt)
            else:
                raise ValueError(f"Unknown input kind: {kind}")


def load_model(checkpoint, device):
    model = CNN_STARR(seq_len=SEQ_LEN)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def make_tensor(sequence, device):
    x = make_X([sequence], SEQ_LEN)  # [1, 1000, 4], centered zero-padding
    return torch.from_numpy(x).permute(0, 2, 1).unsqueeze(2).to(device)

def onehot_dinuc_shuffle(s):
    """Original BRAIN-MAGNET dinucleotide shuffling."""
    from deeplift.dinuc_shuffle import prepare_edges, shuffle_edges, traverse_edges

    s = np.squeeze(s)
    assert s.ndim == 2 and s.shape[1] == 4

    argmax_vals = "".join(str(x) for x in np.argmax(s, axis=-1))

    shuffled_argmax_vals = [
        int(x)
        for x in traverse_edges(
            argmax_vals,
            shuffle_edges(prepare_edges(argmax_vals)),
        )
    ]

    result = np.zeros_like(s)
    result[np.arange(len(s)), shuffled_argmax_vals] = 1
    return result
 
 
def shuffle_several_times(inp, backgrounds=100, *, device=None):
    """Generate shuffled reference sequences for the SHAP explainer."""
    if inp is None:
        return torch.zeros((1, 4, 1, SEQ_LEN), dtype=torch.float32, device=device)
 
    assert len(inp) == 1
    x = inp[0]
    device = x.device
 
    sequence = x.detach().cpu().numpy().squeeze().T
 
    shuffled = np.array([
        onehot_dinuc_shuffle(sequence).T[:, None, :]
        for _ in range(backgrounds)
    ], dtype=np.float32)
 
    return torch.from_numpy(shuffled).to(device)

def combine_mult_and_diffref(mult, orig_inp, bg_data):
    """Original BRAIN-MAGNET hypothetical contribution calculation."""
    results = []
 
    for m, original, background in zip(mult, orig_inp, bg_data):
        # [backgrounds, 4, 1, 1000] -> [backgrounds, 1000, 4]
        m = np.squeeze(m, axis=2).transpose(0, 2, 1)
        background = np.squeeze(background, axis=2).transpose(0, 2, 1)
 
        # [4, 1, 1000] -> [1000, 4]
        original = np.squeeze(original, axis=1).T
 
        projected = np.zeros_like(background, dtype=np.float64)
 
        for base_idx in range(original.shape[-1]):
            hypothetical = np.zeros_like(original, dtype=np.float64)
            hypothetical[:, base_idx] = 1.0
 
            difference = hypothetical[None, :, :] - background
            contributions = difference * m
 
            projected[:, :, base_idx] = contributions.sum(axis=-1)
 
        # Average over backgrounds: [1000, 4] -> [4, 1, 1000]
        scores = projected.mean(axis=0).T[:, None, :]
        results.append(scores)
 
    return results


def dinuc_shuffle(sequence, rng):
    """Shuffle directed dinucleotide edges while preserving all dinucleotide counts."""
    edges = {base: [] for base in "ACGT"}
    for a, b in zip(sequence[:-1], sequence[1:]):
        edges[a].append(b)
    for neighbors in edges.values():
        rng.shuffle(neighbors)
    stack, result = [sequence[0]], []
    while stack:
        node = stack[-1]
        if edges[node]:
            stack.append(edges[node].pop())
        else:
            result.append(stack.pop())
    return "".join(reversed(result))


def contribution_scores(model, x, backgrounds=100, seed=913):
    """Calculate original-style BRAIN-MAGNET CB scores."""
    import shap
    from functools import partial
 
    if backgrounds < 1:
        raise ValueError("backgrounds must be positive")
 
    background_fn = partial(
        shuffle_several_times,
        backgrounds=backgrounds,
        device=x.device,
    )
 
    explainer = shap.DeepExplainer(
        model,
        background_fn,
        combine_mult_and_diffref=combine_mult_and_diffref,
    )
 
    # Hypothetical contributions: [1, 4, 1, 1000]
    hypothetical = explainer.shap_values(x)
 
    if isinstance(hypothetical, list):
        hypothetical = hypothetical[0]
 
    hypothetical = np.asarray(hypothetical)
 
    if hypothetical.shape != (1, 4, 1, SEQ_LEN):
        raise ValueError(
            f"Unexpected attribution shape: {hypothetical.shape}"
        )
 
    # Select contributions for the observed nucleotides.
    onehot = x.detach().cpu().numpy()
    actual = hypothetical * onehot
 
    # Original CB formula: absolute contribution per nucleotide.
    cb = np.abs(actual.sum(axis=1))
 
    return cb[0, 0, :]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_inference(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def score_sequence(model, sequence, device, *, backgrounds, seed):
    """Predict activity and optionally score observed bases for one reference sequence."""
    x = make_tensor(sequence, device)
    with torch.no_grad():
        prediction = float(model(x).item())
    scores = contribution_scores(model, x, backgrounds, seed) if backgrounds is not None else None
    return prediction, scores


def run_inference(input_path, kind, genome_fasta, checkpoint, output, *, assembly, mode="cb", device="auto", backgrounds=100, seed=913):
    if mode not in {"cb", "prediction"}:
        raise ValueError("mode must be cb or prediction")
    if backgrounds < 1:
        raise ValueError("backgrounds must be positive")
    
    if mode == "cb":
        seed_inference(seed)

    device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    model = load_model(checkpoint, device)
    from pyfaidx import Fasta
    genome = Fasta(str(genome_fasta), as_raw=True, sequence_always_upper=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    headers = ["chrom", "pos", "ref", "alt", "region_start", "region_end", "prediction", "cb"]
    count = 0
    last_sequence, last_prediction, last_scores = None, None, None
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(headers)
        for rec in read_regions(input_path, kind, genome):
            if rec.sequence != last_sequence:
                last_prediction, last_scores = score_sequence(
                    model, rec.sequence, device, backgrounds=backgrounds if mode == "cb" else None, seed=seed
                )
                last_sequence = rec.sequence
            prediction, scores = last_prediction, last_scores
            if rec.pos is not None:  # VCF: one row per ALT allele
                cb = float(scores[SEQ_LEN // 2]) if scores is not None else ""
                writer.writerow([rec.chrom, rec.pos, rec.ref, rec.alt, rec.start, rec.end, prediction, cb])
            elif scores is None:  # BED prediction only: one row per region
                writer.writerow([rec.chrom, "", "", "", rec.start, rec.end, prediction, ""])
            else:  # BED contributions: one row per original genomic base
                left_padding = (SEQ_LEN - len(rec.sequence)) // 2
                for i, base in enumerate(rec.sequence):
                    writer.writerow([rec.chrom, rec.start + i + 1, base, "", rec.start, rec.end,
                                     prediction, float(scores[left_padding + i])])
            count += 1

    meta = {
        "input": str(input_path), "input_sha256": sha256_file(input_path),
        "format": kind, "assembly": assembly,
        "genome_fasta": str(genome_fasta), "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "mode": mode, "backgrounds": backgrounds if mode == "cb" else None,
        "seed": seed, "device": device, "regions_processed": count,
        "python_version": sys.version.split()[0], "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "shap_version": __import__("shap").__version__ if mode == "cb" else None,
       "method": "BRAIN-MAGNET hypothetical DeepSHAP, observed-base absolute contribution"
            if mode == "cb" else "CNN forward pass",
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(meta, indent=2))
