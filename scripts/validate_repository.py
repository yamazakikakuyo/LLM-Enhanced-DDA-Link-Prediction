"""Check the archived inputs and optionally run lightweight CPU smoke tests."""

import argparse
import ast
import csv
import hashlib
import json
import pickle
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

import config


BASELINE_COMMIT = "49f4af6cb65a912108d3c2c0644593d6a89df5fc"
DATASET_COUNTS = {
    "Bdataset": (269, 598, 18416),
    "Cdataset": (663, 409, 2532),
    "Fdataset": (593, 313, 1933),
    "Rdataset": (894, 454, 2704),
}
GRAPH_FILES = ("drug_dis.csv", "drug_sim.csv", "dis_sim.csv")
DIMENSIONS = {
    config.ADA: 1536,
    config.SMALL: 1536,
    config.LARGE: 3072,
    **dict.fromkeys(config.BIOMEDICAL_MODELS, 768),
}


def verified_files(manifest, root, expected_count, prefix="."):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected_count:
        raise ValueError(f"{manifest.name} must have {expected_count} entries.")

    verified = {}
    for row in rows:
        relative = PurePosixPath(row["path"]).relative_to(prefix)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path in verified:
            raise ValueError(f"Unexpected or duplicate path in {manifest.name}: {relative}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != int(row["size_bytes"]) or digest != row["sha256"]:
            raise ValueError(f"Size or SHA-256 mismatch: {path}")
        verified[path] = row
    return verified


def load_matrix(path, shape):
    matrix = pd.read_csv(path, header=None).to_numpy()
    if matrix.shape != shape or not np.isfinite(matrix).all():
        raise ValueError(f"Unexpected shape or nonfinite entries: {path}")
    return matrix


def validate_dataset(dataset):
    drug_count, disease_count, positives = DATASET_COUNTS[dataset]
    root = config.DATA_DIR / dataset
    pairs = load_matrix(root / "drug_dis.csv", (drug_count, disease_count))
    if not np.isin(pairs, (0, 1)).all() or np.count_nonzero(pairs) != positives:
        raise ValueError(f"{dataset} has unexpected association labels.")
    load_matrix(root / "drug_sim.csv", (drug_count, drug_count))
    load_matrix(root / "dis_sim.csv", (disease_count, disease_count))

    entities = {}
    for entity, count in zip(config.ENTITIES, (drug_count, disease_count)):
        table = pd.read_csv(root / f"{entity}.csv", dtype=str, keep_default_na=False)
        ids = table[entity.capitalize()]
        if len(ids) != count or not ids.is_unique or not ids.str.strip().ne("").all():
            raise ValueError(f"{dataset}/{entity} has an unexpected count or invalid IDs.")
        entities[entity] = table
    print(f"{dataset}: {drug_count} drugs, {disease_count} diseases, {positives} positives")
    return entities


def validate_embedding(path, ids, model):
    with path.open("rb") as stream:
        vectors = pickle.load(stream)
    if not isinstance(vectors, dict) or list(vectors) != ids:
        raise ValueError(f"Unexpected entity IDs or order: {path}")
    matrix = np.asarray(list(vectors.values()))
    if (
        matrix.shape != (len(ids), DIMENSIONS[model])
        or not np.isfinite(matrix).all()
        or np.any(np.all(matrix == 0, axis=1))
    ):
        raise ValueError(f"Unexpected dimensions or invalid vectors: {path}")


def validate_inputs():
    generated = verified_files(config.ASSETS / "manifest.csv", config.ASSETS, 58, "assets")
    baseline = verified_files(config.ASSETS / "baseline_manifest.csv", config.LLMDDA_ROOT, 45)
    if {row["commit"] for row in baseline.values()} != {BASELINE_COMMIT}:
        raise ValueError("The baseline manifest must identify the pinned LLM-DDA commit.")
    commit = config.upstream_commit()
    if commit is not None and commit != BASELINE_COMMIT:
        raise ValueError(f"Unexpected LLM-DDA checkout commit: {commit}")
    print(f"SHA-256 verified: {len(generated)} generated files and {len(baseline)} baseline files")

    verified = set(generated) | set(baseline)
    output_paths = set()
    groups = (("main", config.MAIN_EXPERIMENTS), ("factorial", config.FACTORIAL_EXPERIMENTS))
    for group, presets in groups:
        for dataset in config.DATASETS:
            for preset in presets:
                args = config.training_args(group, dataset, preset, 0, "validation")
                names = list(GRAPH_FILES)
                if args.dis_prot_assoc and dataset == "Bdataset":
                    names.extend(("disease.csv", "protein_disease.csv"))
                paths = [args.data_dir / name for name in names]
                paths.extend(path for pair in args.embedding_files for path in pair)
                missing = [path for path in paths if path.resolve() not in verified]
                if missing:
                    raise ValueError(f"{group}/{dataset}/{preset} has unverified inputs: {missing}")
                output_paths.add(args.saved_path)
    if len(output_paths) != 44:
        raise ValueError("Expected 44 experiment configurations with distinct output paths.")
    print("Presets verified: 36 main and 8 factorial")

    entities = {dataset: validate_dataset(dataset) for dataset in config.DATASETS}
    generated_embeddings = 0
    for path, row in generated.items():
        if row["category"] == "embedding":
            entity = row["entity"]
            ids = entities[row["dataset"]][entity][entity.capitalize()].tolist()
            validate_embedding(path, ids, row["embedding_model"])
            generated_embeddings += 1
    if generated_embeddings != 56:
        raise ValueError("Expected 56 generated embedding dictionaries.")

    for entity in config.ENTITIES:
        path = config.DESCRIPTIONS_DIR / config.GPT4O / f"text_generation_{entity}.pkl"
        if path.resolve() not in generated:
            raise ValueError(f"Missing verified descriptions: {path}")
        with path.open("rb") as stream:
            descriptions = pickle.load(stream)
        for dataset in config.DATASETS:
            table = entities[dataset][entity]
            ids = table[entity.capitalize()].tolist()
            for prefix, model in (("LLM", config.ADA), ("BERT", "BioBERT")):
                path = config.REFERENCE_DIR / dataset / f"{prefix}_{entity}_emb.pkl"
                if path.resolve() not in baseline:
                    raise ValueError(f"Missing verified reference embedding: {path}")
                validate_embedding(path, ids, model)

            keys = table[entity.capitalize()] + "_" + table["Name"].str.lower()
            if entity == "drug":
                keys += "_" + table["SMILES"]
            for key in keys:
                text = descriptions.get(key)
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"{dataset}/{entity} has a missing or blank description.")
    print("Asset content verified: four datasets, 72 embeddings, and eight description coverage checks")


def check_topology(graph, args):
    for entity, etype, name in (
        ("drug", "dr_dr", "drug_sim.csv"),
        ("disease", "di_di", "dis_sim.csv"),
    ):
        similarity = pd.read_csv(args.data_dir / name, header=None).to_numpy().copy()
        selected = np.argpartition(similarity, 15, axis=1)[:, -15:]
        scores = np.sort(np.take_along_axis(similarity, selected, axis=1), axis=1)
        largest = np.sort(similarity, axis=1)[:, -15:]
        differing = np.count_nonzero(np.any(scores != largest, axis=1))
        np.put_along_axis(similarity, selected, 1, axis=1)
        expected = np.where(similarity == 1)
        actual = [edge.numpy() for edge in graph.edges(etype=etype)]
        np.testing.assert_array_equal(actual, expected)

        features = graph.nodes[entity].data["h"].numpy()
        start = 0 if entity == "drug" else graph.num_nodes("drug")
        end = start + len(similarity)
        np.testing.assert_array_equal(features[:, start:end], similarity.astype(np.float32))
        if np.any(features[:, :start]) or np.any(features[:, end:]):
            raise ValueError(f"{args.dataset}/{entity} has nonzero cross-type feature padding.")
        print(f"{args.dataset}/{entity}: legacy Top-15 matches ({differing} rows differ from a full sort)")


def smoke_graphs():
    import dgl
    import torch

    from graph_model import Model, generate_feat, load_dataset, remove_graph

    cases = [
        ("main", "Bdataset", "graph_only"),
        ("main", "Cdataset", "reference_biobert"),
        ("main", "Rdataset", "reference_ada"),
        ("main", "Fdataset", "updated_small"),
        *(("main", dataset, "multi") for dataset in config.DATASETS),
        ("factorial", "Cdataset", "factorial_reference_small"),
        ("factorial", "Fdataset", "factorial_updated_ada"),
    ]
    torch.set_num_threads(2)
    torch.manual_seed(82)
    print(f"CPU smoke-test dependencies: PyTorch {torch.__version__}, DGL {dgl.__version__}")
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for group, dataset, preset in cases:
        args = config.training_args(group, dataset, preset, 82, "validation")
        args.device = torch.device("cpu")
        rows, columns, positives = DATASET_COUNTS[dataset]
        labels = load_matrix(args.data_dir / "drug_dis.csv", (rows, columns))
        coords = np.where(labels == 1)
        held_out = np.column_stack(coords)[:3]
        primary, auxiliary = load_dataset(args)
        if preset != "multi" and group == "main":
            check_topology(primary, args)

        def without_held_out(graph):
            for etype, expected in (("dr_di", coords), ("di_dr", coords[::-1])):
                actual = [edge.numpy() for edge in graph.edges(etype=etype)]
                np.testing.assert_array_equal(actual, expected)
            trimmed = remove_graph(graph, held_out)
            drug = torch.as_tensor(held_out[:, 0])
            disease = torch.as_tensor(held_out[:, 1])
            for etype, source, target in (("dr_di", drug, disease), ("di_dr", disease, drug)):
                if trimmed.num_edges(etype) != positives - len(held_out):
                    raise ValueError(f"Unexpected held-out edge count for {dataset}/{preset}/{etype}")
                if trimmed.has_edges_between(source, target, etype=etype).any():
                    raise ValueError(f"Held-out edges remain for {dataset}/{preset}/{etype}")
            return trimmed

        primary = without_held_out(primary)
        if args.Hybrid:
            auxiliary = {key: without_held_out(graph) for key, graph in auxiliary.items()}
        else:
            auxiliary = without_held_out(auxiliary)

        with tempfile.TemporaryDirectory(prefix="smoke-", dir=config.OUTPUT_DIR) as scratch:
            args.feature_dir = Path(scratch)
            features = generate_feat(args, [primary, auxiliary])
            input_sizes = [features["drug"].shape[1], features["disease"].shape[1]]
            if dataset == "Bdataset" and input_sizes[1] <= rows + columns:
                raise ValueError("B-Dataset disease–protein features were not appended.")
            if args.Hybrid:
                input_sizes.extend((features["drug_LLM"], features["disease_LLM"]))
            elif args.concatenate_type == "graph_ae":
                input_sizes.extend((features["drug_LLM"].shape[1], features["disease_LLM"].shape[1]))
            model = Model(args=args, etypes=primary.etypes, ntypes=primary.ntypes, in_feats=input_sizes)
            model.eval()
            with torch.inference_mode():
                scores = model([primary, auxiliary], features)
            if scores.shape != (rows, columns) or not torch.isfinite(scores).all():
                raise ValueError(f"Unexpected score shape or nonfinite logits: {dataset}/{preset}")
        print(f"CPU forward pass: {group}/{dataset}/{preset}, shape {tuple(scores.shape)}")


def smoke_metrics():
    from sklearn.model_selection import KFold

    cases = (
        ("03_train_main_experiments.ipynb", {"get_metrics"}),
        ("04_train_additional_experiments.ipynb", {"get_metrics"}),
        ("05_statistical_analysis.ipynb", {"get_metrics", "metrics_exact", "make_fold_ids"}),
    )
    metrics = []
    for filename, functions in cases:
        path = config.ROOT / "notebooks" / filename
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        definitions = [
            node
            for cell in cells if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.FunctionDef) and node.name in functions
        ]
        scope = {"np": np, "KFold": KFold}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
        metrics.append(scope["get_metrics"])
    metrics.append(scope["metrics_exact"])

    rng = np.random.default_rng(82)
    for size in (100, 1000, 2500):
        labels = np.r_[np.ones(size // 10), np.zeros(size - size // 10)]
        rng.shuffle(labels)
        fold_ids = scope["make_fold_ids"](labels.reshape(10, -1), 82).ravel()
        for value in (0, 1):
            counts = np.bincount(fold_ids[labels == value], minlength=6)[1:]
            if counts.min() == 0 or counts.max() - counts.min() > 1:
                raise ValueError("Synthetic KFold partitions are not balanced by class.")
        for scores in (rng.random(size), rng.random(size).round(2), np.full(size, 0.5)):
            expected = metrics[0](labels, scores)
            for evaluate in metrics[1:]:
                np.testing.assert_allclose(evaluate(labels, scores), expected, rtol=1e-12, atol=1e-12)
    print("Synthetic check: all seven metrics agree on nine cases and five folds cover both classes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Also run CPU graph and synthetic metric checks.")
    args = parser.parse_args()
    validate_inputs()
    if args.smoke:
        smoke_graphs()
        smoke_metrics()


if __name__ == "__main__":
    main()
