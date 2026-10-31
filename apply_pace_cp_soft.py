#!/usr/bin/env python3
from pathlib import Path
import re
import shutil
import py_compile

root = Path(".")
adapter = root / "mammoth" / "cl_utils" / "ebdr_adapter.py"
replay = root / "mammoth" / "cl_utils" / "replay_synthesis.py"

if not adapter.exists():
    raise SystemExit(f"Cannot find {adapter}. Run from repository root.")
if not replay.exists():
    raise SystemExit(f"Cannot find {replay}. Run from repository root.")

for path in (adapter, replay):
    backup = path.with_suffix(path.suffix + ".bak_pace_soft")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backup created: {backup}")

# ------------------------------------------------------------
# Adapter: pass new soft-score controls to replay_synthesis.
# ------------------------------------------------------------
a = adapter.read_text()

# Make sure the original PACE keys exist.
if '"pace_cp"' not in a:
    anchor = '"return_raw_selected",'
    if anchor not in a:
        raise SystemExit("Cannot find adapter cfg whitelist.")
    a = a.replace(
        anchor,
        anchor
        + '\n                "pace_cp",'
        + '\n                "pace_alpha_t",'
        + '\n                "pace_calib_frac",'
        + '\n                "pace_debug",',
        1,
    )

if '"pace_soft_weight"' not in a:
    anchor = '"pace_debug",'
    if anchor not in a:
        raise SystemExit("Cannot locate pace_debug in adapter whitelist.")
    a = a.replace(
        anchor,
        anchor
        + '\n                "pace_soft_weight",'
        + '\n                "pace_soft_temp",',
        1,
    )

adapter.write_text(a)
py_compile.compile(str(adapter), doraise=True)

# ------------------------------------------------------------
# replay_synthesis: replace the selector itself.
# This supersedes BOTH:
#   - the original baseline raw selector
#   - the previous hard-PACE selector
# ------------------------------------------------------------
r = replay.read_text()

new_function = 'def select_raw_images_by_rded_score(\n    x: torch.Tensor,\n    y_cpu: torch.Tensor,\n    cls_list,\n    model: nn.Module,\n    input_size: int,\n    num_crop: int,\n    factor: int,\n    mipc: int,\n    per_class: int,\n    seed: int,\n    device: torch.device,\n    pace_cp: bool = False,\n    pace_alpha_t: float = 0.10,\n    pace_calib_frac: float = 0.20,\n    pace_debug: bool = False,\n    pace_soft_weight: float = 0.30,\n    pace_soft_temp: float = 0.10,\n):\n    """\n    PACE-style SOFT conformal patch scoring.\n\n    Baseline:\n        each source image -> num_crop RDED crops\n        -> best CE crop -> source-image score\n        -> top per_class raw images\n\n    Soft PACE:\n        1. Keep the exact same baseline candidate pool.\n        2. Build a disjoint held-out calibration pool from unused source images.\n        3. Use APS nonconformity, which depends on the FULL class probability\n           vector rather than only p(true class).\n        4. Convert each crop\'s APS score into a conformal p-value.\n        5. Convert that p-value into a soft adaptive PACE quality:\n               cp_quality = sigmoid((p_conf - alpha_t) / temperature)\n        6. Normalize CE quality to [0,1].\n        7. Score every crop continuously:\n               patch_quality =\n                   (1 - soft_weight) * ce_quality\n                   + soft_weight * cp_quality\n        8. A source image gets the max patch_quality among its crops.\n        9. Select the top per_class source images.\n\n    There is NO hard CP rejection in this version.\n    More conforming patches receive a continuously larger selection score.\n    """\n    model.eval()\n\n    x_cpu = x.detach().cpu()\n    y_cpu = y_cpu.detach().cpu().long()\n\n    pace_cp = bool(pace_cp)\n    alpha_t = min(0.999, max(1e-6, float(pace_alpha_t)))\n    calib_frac = min(0.49, max(0.01, float(pace_calib_frac)))\n    soft_weight = min(1.0, max(0.0, float(pace_soft_weight)))\n    soft_temp = max(1e-4, float(pace_soft_temp))\n\n    crop_transform = transforms.Compose([\n        MultiRandomCrop(\n            num_crop=num_crop,\n            size=input_size,\n            factor=factor,\n        ),\n        NORMALIZE_IMAGENET,\n    ])\n    calib_transform = transforms.Compose([\n        MultiRandomCrop(\n            num_crop=1,\n            size=input_size,\n            factor=factor,\n        ),\n        NORMALIZE_IMAGENET,\n    ])\n\n    generator = torch.Generator().manual_seed(int(seed))\n    cls_to_local = {\n        int(c): i for i, c in enumerate(cls_list)\n    }\n\n    # CLASS-QUOTA EXPERIMENT:\n    # when soft_weight == 0, CP is NOT used for patch ranking at all.\n    # Take the exact original EBDR raw-selection path and skip APS/CP overhead.\n    if (not pace_cp) or soft_weight <= 0.0:\n        selected_x = []\n        selected_y = []\n\n        for c in cls_list:\n            c = int(c)\n            local_label = int(cls_to_local[c])\n\n            idx = (y_cpu == c).nonzero(as_tuple=True)[0]\n            if idx.numel() == 0:\n                continue\n\n            if idx.numel() < mipc:\n                reps = (mipc + idx.numel() - 1) // idx.numel()\n                idx = idx.repeat(reps)\n\n            perm = torch.randperm(\n                idx.numel(),\n                generator=generator,\n            )[:mipc]\n            cand_idx = idx[perm]\n\n            scores = []\n            bs = 128\n\n            with torch.no_grad():\n                for st in range(0, cand_idx.numel(), bs):\n                    ed = min(st + bs, cand_idx.numel())\n                    ids = cand_idx[st:ed]\n\n                    crop_batches = []\n                    for id_val in ids.tolist():\n                        img = x_cpu[id_val]\n                        if not img.dtype.is_floating_point:\n                            img = img.float()\n                        if float(img.max()) > 1.5:\n                            img = img / 255.0\n\n                        crops = crop_transform(img)\n                        if crops.dim() == 3:\n                            crops = crops.unsqueeze(0)\n                        crop_batches.append(crops)\n\n                    crops = torch.stack(crop_batches, dim=0)\n                    b, k = crops.size(0), crops.size(1)\n\n                    flat = crops.view(\n                        b * k,\n                        *crops.shape[2:],\n                    ).to(device, non_blocking=True)\n\n                    logits = model(flat)\n                    if isinstance(logits, (tuple, list)):\n                        logits = logits[0]\n\n                    targets = torch.full(\n                        (b * k,),\n                        local_label,\n                        dtype=torch.long,\n                        device=device,\n                    )\n\n                    ce = F.cross_entropy(\n                        logits,\n                        targets,\n                        reduction="none",\n                    ).view(b, k)\n\n                    best_score = -ce.min(dim=1).values\n                    scores.append(best_score.detach().cpu())\n\n            if not scores:\n                continue\n\n            scores = torch.cat(scores, dim=0)\n            order = torch.argsort(scores, descending=True)\n            take = order[:int(per_class)]\n            chosen = cand_idx[take]\n\n            selected_x.append(x_cpu[chosen])\n            selected_y.append(\n                torch.full(\n                    (chosen.numel(),),\n                    c,\n                    dtype=torch.long,\n                )\n            )\n\n        if not selected_x:\n            return x_cpu[:0], y_cpu[:0]\n\n        return (\n            torch.cat(selected_x, dim=0),\n            torch.cat(selected_y, dim=0),\n        )\n\n    # ------------------------------------------------------------\n    # Preserve the EXACT baseline candidate pool.\n    # Calibration examples come only from the unused tail.\n    # ------------------------------------------------------------\n    candidate_by_class = {}\n    calibration_pairs = []\n\n    for c in cls_list:\n        c = int(c)\n        idx = torch.nonzero(\n            y_cpu == c,\n            as_tuple=True,\n        )[0]\n\n        if idx.numel() == 0:\n            candidate_by_class[c] = idx\n            continue\n\n        perm = torch.randperm(\n            idx.numel(),\n            generator=generator,\n        )\n        ordered = idx[perm]\n\n        if ordered.numel() >= mipc:\n            cand_idx = ordered[:mipc]\n            remaining = ordered[mipc:]\n        else:\n            reps = (\n                mipc + ordered.numel() - 1\n            ) // ordered.numel()\n            cand_idx = ordered.repeat(reps)[:mipc]\n            remaining = ordered[:0]\n\n        candidate_by_class[c] = cand_idx\n\n        if pace_cp and remaining.numel() > 0:\n            desired = max(\n                1,\n                int(round(float(idx.numel()) * calib_frac)),\n            )\n            n_cal = min(\n                desired,\n                int(remaining.numel()),\n            )\n\n            for id_val in remaining[:n_cal].tolist():\n                calibration_pairs.append(\n                    (id_val, c)\n                )\n\n    # ------------------------------------------------------------\n    # APS calibration.\n    #\n    # APS score for true class y:\n    #   sort probs high -> low\n    #   cumulative probability through the rank containing y\n    #\n    # Lower APS score = more conforming.\n    # ------------------------------------------------------------\n    calib_scores = []\n\n    if pace_cp and calibration_pairs:\n        bs = 128\n\n        with torch.no_grad():\n            for st in range(\n                0,\n                len(calibration_pairs),\n                bs,\n            ):\n                part = calibration_pairs[st:st + bs]\n\n                images = []\n                targets = []\n\n                for id_val, c in part:\n                    img = x_cpu[id_val]\n\n                    if not img.dtype.is_floating_point:\n                        img = img.float()\n                    if float(img.max()) > 1.5:\n                        img = img / 255.0\n\n                    crop = calib_transform(img)\n                    if crop.dim() == 4:\n                        crop = crop[0]\n\n                    images.append(crop)\n                    targets.append(\n                        int(cls_to_local[int(c)])\n                    )\n\n                images = torch.stack(\n                    images,\n                    dim=0,\n                ).to(device, non_blocking=True)\n\n                targets = torch.tensor(\n                    targets,\n                    dtype=torch.long,\n                    device=device,\n                )\n\n                logits = model(images)\n                if isinstance(logits, (tuple, list)):\n                    logits = logits[0]\n\n                probs = F.softmax(logits, dim=1)\n\n                sorted_probs, sorted_idx = torch.sort(\n                    probs,\n                    dim=1,\n                    descending=True,\n                )\n                cumulative = torch.cumsum(\n                    sorted_probs,\n                    dim=1,\n                )\n\n                is_true = (\n                    sorted_idx\n                    == targets.unsqueeze(1)\n                )\n\n                aps = cumulative[is_true]\n                calib_scores.append(\n                    aps.detach().cpu()\n                )\n\n    calib_scores_tensor = None\n    q = None\n\n    if calib_scores:\n        calib_scores_tensor = torch.cat(\n            calib_scores,\n            dim=0,\n        ).float()\n\n        # Standard finite-sample threshold retained for diagnostics.\n        n_cal = int(calib_scores_tensor.numel())\n        k = int(\n            np.ceil(\n                (n_cal + 1)\n                * (1.0 - alpha_t)\n            )\n        )\n        k = max(1, min(k, n_cal))\n        q = float(\n            torch.kthvalue(\n                calib_scores_tensor,\n                k,\n            ).values.item()\n        )\n\n        sorted_calib = torch.sort(\n            calib_scores_tensor\n        ).values\n    else:\n        sorted_calib = None\n\n    selected_x = []\n    selected_y = []\n\n    overlap_num = 0\n    overlap_den = 0\n    changed_best_crop = 0\n    total_images = 0\n    cp_quality_sum = 0.0\n    cp_quality_count = 0\n    pvalue_sum = 0.0\n\n    for c in cls_list:\n        c = int(c)\n        local_label = int(cls_to_local[c])\n\n        cand_idx = candidate_by_class.get(\n            c,\n            torch.empty(0, dtype=torch.long),\n        )\n        if cand_idx.numel() == 0:\n            continue\n\n        all_ce = []\n        all_aps = []\n        bs = 128\n\n        with torch.no_grad():\n            for st in range(\n                0,\n                cand_idx.numel(),\n                bs,\n            ):\n                ed = min(\n                    st + bs,\n                    cand_idx.numel(),\n                )\n                ids = cand_idx[st:ed]\n\n                crop_batches = []\n\n                for id_val in ids.tolist():\n                    img = x_cpu[id_val]\n\n                    if not img.dtype.is_floating_point:\n                        img = img.float()\n                    if float(img.max()) > 1.5:\n                        img = img / 255.0\n\n                    crops = crop_transform(img)\n                    if crops.dim() == 3:\n                        crops = crops.unsqueeze(0)\n\n                    crop_batches.append(crops)\n\n                crops = torch.stack(\n                    crop_batches,\n                    dim=0,\n                )\n\n                b = int(crops.size(0))\n                k_crop = int(crops.size(1))\n\n                flat = crops.view(\n                    b * k_crop,\n                    *crops.shape[2:],\n                ).to(device, non_blocking=True)\n\n                logits = model(flat)\n                if isinstance(logits, (tuple, list)):\n                    logits = logits[0]\n\n                targets = torch.full(\n                    (b * k_crop,),\n                    local_label,\n                    dtype=torch.long,\n                    device=device,\n                )\n\n                ce = F.cross_entropy(\n                    logits,\n                    targets,\n                    reduction="none",\n                ).view(b, k_crop)\n\n                probs = F.softmax(\n                    logits,\n                    dim=1,\n                )\n                sorted_probs, sorted_idx = torch.sort(\n                    probs,\n                    dim=1,\n                    descending=True,\n                )\n                cumulative = torch.cumsum(\n                    sorted_probs,\n                    dim=1,\n                )\n                is_true = (\n                    sorted_idx\n                    == targets.unsqueeze(1)\n                )\n                aps = cumulative[is_true].view(\n                    b,\n                    k_crop,\n                )\n\n                all_ce.append(\n                    ce.detach().cpu()\n                )\n                all_aps.append(\n                    aps.detach().cpu()\n                )\n\n        ce = torch.cat(\n            all_ce,\n            dim=0,\n        ).float()\n        aps = torch.cat(\n            all_aps,\n            dim=0,\n        ).float()\n\n        # --------------------------------------------------------\n        # Exact baseline ranking for comparison.\n        # --------------------------------------------------------\n        baseline_best_crop = torch.argmin(\n            ce,\n            dim=1,\n        )\n        baseline_score = -ce.min(dim=1).values\n        baseline_order = torch.argsort(\n            baseline_score,\n            descending=True,\n        )\n        baseline_take = baseline_order[\n            :int(per_class)\n        ]\n\n        if (\n            pace_cp\n            and sorted_calib is not None\n            and sorted_calib.numel() > 0\n        ):\n            n_cal = int(sorted_calib.numel())\n\n            # For lower-is-better APS score s:\n            # p_conf = (1 + # calibration scores >= s)/(n+1)\n            flat_aps = aps.reshape(-1)\n\n            left_rank = torch.searchsorted(\n                sorted_calib,\n                flat_aps,\n                right=False,\n            )\n            n_ge = n_cal - left_rank\n\n            p_conf = (\n                1.0 + n_ge.float()\n            ) / float(n_cal + 1)\n\n            p_conf = p_conf.view_as(aps)\n\n            # Adaptive soft conformal certainty.\n            #\n            # p_conf == alpha_t -> 0.5\n            # p_conf >> alpha_t -> close to 1\n            # p_conf << alpha_t -> close to 0\n            cp_quality = torch.sigmoid(\n                (p_conf - alpha_t)\n                / soft_temp\n            )\n\n            # Normalize CE across all candidate crops in THIS class.\n            # Higher ce_quality is better.\n            ce_min = ce.min()\n            ce_max = ce.max()\n            ce_quality = 1.0 - (\n                (ce - ce_min)\n                / (ce_max - ce_min + 1e-8)\n            )\n\n            patch_quality = (\n                (1.0 - soft_weight)\n                * ce_quality\n                + soft_weight\n                * cp_quality\n            )\n\n            best_soft_quality, best_soft_crop = torch.max(\n                patch_quality,\n                dim=1,\n            )\n\n            pace_order = torch.argsort(\n                best_soft_quality,\n                descending=True,\n            )\n            take = pace_order[\n                :int(per_class)\n            ]\n\n            total_images += int(\n                cand_idx.numel()\n            )\n            changed_best_crop += int(\n                (\n                    best_soft_crop\n                    != baseline_best_crop\n                ).sum().item()\n            )\n\n            cp_quality_sum += float(\n                cp_quality.sum().item()\n            )\n            cp_quality_count += int(\n                cp_quality.numel()\n            )\n            pvalue_sum += float(\n                p_conf.sum().item()\n            )\n\n            base_set = set(\n                int(v)\n                for v\n                in baseline_take.tolist()\n            )\n            pace_set = set(\n                int(v)\n                for v\n                in take.tolist()\n            )\n\n            overlap_num += len(\n                base_set.intersection(\n                    pace_set\n                )\n            )\n            overlap_den += max(\n                1,\n                len(base_set),\n            )\n\n        else:\n            take = baseline_take\n\n        chosen = cand_idx[take]\n\n        selected_x.append(\n            x_cpu[chosen]\n        )\n        selected_y.append(\n            torch.full(\n                (chosen.numel(),),\n                c,\n                dtype=torch.long,\n            )\n        )\n\n    if pace_cp and pace_debug:\n        overlap = (\n            float(overlap_num)\n            / float(overlap_den)\n            if overlap_den > 0\n            else 1.0\n        )\n        changed_rate = (\n            float(changed_best_crop)\n            / float(total_images)\n            if total_images > 0\n            else 0.0\n        )\n        mean_cp_quality = (\n            cp_quality_sum\n            / float(cp_quality_count)\n            if cp_quality_count > 0\n            else 0.0\n        )\n        mean_pvalue = (\n            pvalue_sum\n            / float(cp_quality_count)\n            if cp_quality_count > 0\n            else 0.0\n        )\n\n        print(\n            "[EBDR-PACE-SOFT]",\n            f"alpha_t={alpha_t:.4f}",\n            f"calib_n={int(calib_scores_tensor.numel()) if calib_scores_tensor is not None else 0}",\n            f"aps_q={q}",\n            f"soft_weight={soft_weight:.3f}",\n            f"soft_temp={soft_temp:.3f}",\n            f"mean_pvalue={mean_pvalue:.4f}",\n            f"mean_cp_quality={mean_cp_quality:.4f}",\n            f"changed_best_crop_rate={changed_rate:.4f}",\n            f"selected_overlap_with_baseline={overlap:.4f}",\n            flush=True,\n        )\n\n    if not selected_x:\n        return (\n            x_cpu[:0],\n            y_cpu[:0],\n        )\n\n    return (\n        torch.cat(\n            selected_x,\n            dim=0,\n        ),\n        torch.cat(\n            selected_y,\n            dim=0,\n        ),\n    )\n'

pattern = re.compile(
    r"def select_raw_images_by_rded_score\(.*?\n\n\ndef distill_dataset\(",
    re.S,
)
m = pattern.search(r)

if not m:
    raise SystemExit(
        "Could not locate select_raw_images_by_rded_score() in replay_synthesis.py."
    )

r = (
    r[:m.start()]
    + new_function
    + "\n\n\ndef distill_dataset("
    + r[m.end():]
)

# Ensure call site passes all PACE arguments.
call_pattern = re.compile(
    r"(x_s, y_s = select_raw_images_by_rded_score\(.*?\n\s*device=device,)(.*?)(\n\s*\))",
    re.S,
)
cm = call_pattern.search(r)

if not cm:
    raise SystemExit(
        "Could not locate raw-selector call in distill_dataset()."
    )

middle = cm.group(2)

# Remove old PACE args from the call so we can write one clean block.
middle = re.sub(
    r'\n\s*pace_cp=.*?,',
    '',
    middle,
)
middle = re.sub(
    r'\n\s*pace_alpha_t=.*?,',
    '',
    middle,
)
middle = re.sub(
    r'\n\s*pace_calib_frac=.*?,',
    '',
    middle,
)
middle = re.sub(
    r'\n\s*pace_debug=.*?,',
    '',
    middle,
)
middle = re.sub(
    r'\n\s*pace_soft_weight=.*?,',
    '',
    middle,
)
middle = re.sub(
    r'\n\s*pace_soft_temp=.*?,',
    '',
    middle,
)

pace_args = (
    '\n            pace_cp=bool(kwargs.get("pace_cp", False)),'
    '\n            pace_alpha_t=float(kwargs.get("pace_alpha_t", 0.10)),'
    '\n            pace_calib_frac=float(kwargs.get("pace_calib_frac", 0.20)),'
    '\n            pace_debug=bool(kwargs.get("pace_debug", False)),'
    '\n            pace_soft_weight=float(kwargs.get("pace_soft_weight", 0.30)),'
    '\n            pace_soft_temp=float(kwargs.get("pace_soft_temp", 0.10)),'
)

replacement = (
    cm.group(1)
    + middle
    + pace_args
    + cm.group(3)
)

r = r[:cm.start()] + replacement + r[cm.end():]

replay.write_text(r)
py_compile.compile(str(replay), doraise=True)

print(f"Patched: {adapter}")
print(f"Patched: {replay}")
print("Soft PACE CP patch installed successfully.")
