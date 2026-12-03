"""Repository paths and manuscript experiment presets."""

import hashlib
import json
import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import platform
import re
import subprocess
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent


def _path(variable, default):
    value = Path(os.environ[variable]).expanduser() if variable in os.environ else default
    return (ROOT / value).resolve()


ASSETS = _path('LLM_DDA_ASSETS_DIR', ROOT / 'assets')
_baseline_checkout = ASSETS / 'llm_dda'
LLMDDA_ROOT = _path(
    'LLM_DDA_LLMDDA_ROOT',
    _baseline_checkout if _baseline_checkout.is_dir() else ASSETS / 'baseline',
)
DATA_DIR = LLMDDA_ROOT / 'data'
REFERENCE_DIR = LLMDDA_ROOT / 'feat'
DESCRIPTIONS_DIR = ASSETS / 'descriptions'
EMBEDDINGS_DIR = ASSETS / 'embeddings'
HISTORICAL_DIR = ASSETS / 'historical'
OUTPUT_DIR = _path('LLM_DDA_OUTPUT_DIR', ROOT / 'outputs')

DATASETS = ('Bdataset', 'Cdataset', 'Fdataset', 'Rdataset')
GPT4 = 'gpt-4-0125-preview'
GPT4O = 'gpt-4o-2024-08-06'
ADA = 'text-embedding-ada-002'
SMALL = 'text-embedding-3-small'
LARGE = 'text-embedding-3-large'
BIOMEDICAL_MODELS = {
    'BioBERT': 'dmis-lab/biobert-v1.1',
    'PubMedBERT': 'NeuML/pubmedbert-base-embeddings',
    'BioLinkBERT': 'michiyasunaga/BioLinkBERT-base',
}
ENTITIES = ('drug', 'disease')


@dataclass(frozen=True)
class Experiment:
    feature_type: str
    concatenate_type: str = 'graph_ae'
    generator: str | None = None
    encoders: tuple[str, ...] = ()


MAIN_EXPERIMENTS = {
    # `none` uses the graph features. The legacy loader also reads BioBERT.
    'graph_only': Experiment('BERT', 'none'),
    'reference_ada': Experiment('LLM', generator=GPT4, encoders=(ADA,)),
    'reference_biobert': Experiment('BERT', generator=GPT4, encoders=('BioBERT',)),
    'updated_small': Experiment('LLM_new', generator=GPT4O, encoders=(SMALL,)),
    'updated_large': Experiment('LLM_new', generator=GPT4O, encoders=(LARGE,)),
    'updated_biobert': Experiment('LLM_new', generator=GPT4O, encoders=('BioBERT',)),
    'updated_pubmedbert': Experiment('LLM_new', generator=GPT4O, encoders=('PubMedBERT',)),
    'updated_biolinkbert': Experiment('LLM_new', generator=GPT4O, encoders=('BioLinkBERT',)),
    'multi': Experiment('Hybrid', generator=GPT4O),
}
MULTI_ENCODERS = {
    'Bdataset': (LARGE, 'BioBERT'),
    'Cdataset': (SMALL, 'BioBERT'),
    'Fdataset': (SMALL, 'BioBERT'),
    'Rdataset': (SMALL, 'PubMedBERT'),
}
FACTORIAL_EXPERIMENTS = {
    'factorial_reference_small': Experiment('LLM_new', generator=GPT4, encoders=(SMALL,)),
    'factorial_updated_ada': Experiment('LLM_new', generator=GPT4O, encoders=(ADA,)),
}


def run_name(value):
    if re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value) is None:
        raise ValueError('Use letters, digits, hyphens, or underscores for RUN_ID, starting with a letter or digit.')
    return value


def embedding_path(root, generator, encoder, dataset, entity):
    return root / generator / encoder / dataset / f'LLM_new_{entity}_emb.pkl'


def require_files(paths):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing inputs. See the README asset layout.\n' + '\n'.join(missing))


def upstream_commit():
    if not (LLMDDA_ROOT / '.git').exists():
        return None
    try:
        return subprocess.check_output(
            ['git', '-C', str(LLMDDA_ROOT), 'rev-parse', 'HEAD'],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def training_args(group, dataset, configuration, seed, run_id, device_id=0):
    if dataset not in DATASETS:
        raise ValueError(f'Choose a dataset from {DATASETS}.')
    experiments = {'main': MAIN_EXPERIMENTS, 'factorial': FACTORIAL_EXPERIMENTS}[group]
    if configuration not in experiments:
        raise ValueError(f'Choose a {group} configuration from {tuple(experiments)}.')
    experiment = experiments[configuration]
    encoders = MULTI_ENCODERS[dataset] if configuration == 'multi' else experiment.encoders
    flags = {name: experiment.feature_type == kind for name, kind in (
        ('BERT_emb', 'BERT'), ('LLM_emb', 'LLM'), ('LLM_new_emb', 'LLM_new'), ('Hybrid', 'Hybrid'),
    )}
    if flags['BERT_emb'] or flags['LLM_emb']:
        prefix = 'BERT' if flags['BERT_emb'] else 'LLM'
        embedding_files = (tuple(REFERENCE_DIR / dataset / f'{prefix}_{entity}_emb.pkl' for entity in ENTITIES),)
    else:
        embedding_files = tuple(
            tuple(embedding_path(EMBEDDINGS_DIR, experiment.generator, encoder, dataset, entity) for entity in ENTITIES)
            for encoder in encoders
        )
    saved_path = OUTPUT_DIR / 'training' / group / dataset / configuration / f'seed-{seed}' / run_name(run_id)
    return SimpleNamespace(
        group=group, configuration=configuration, generator=experiment.generator, encoders=encoders,
        dataset=dataset, seed=seed, nfold=5, epoch=5000, learning_rate=0.01, weight_decay=0.0,
        hidden_feats=128, dropout=0.4, device_id=device_id,
        feature_type=experiment.feature_type, concatenate_type=experiment.concatenate_type,
        dr_fingerprint=False, dis_prot_assoc=True, Hybrid_num=len(encoders), **flags,
        data_dir=DATA_DIR / dataset, embedding_files=embedding_files,
        saved_path=saved_path, feature_dir=saved_path / 'features',
    )


def prepare_training_run(args, *, device, resume_existing=False):
    """Validate inputs and record a manifest for a local run."""
    data_names = ['drug_dis.csv', 'drug_sim.csv', 'dis_sim.csv']
    if args.dataset == 'Bdataset' and args.dis_prot_assoc:
        data_names.extend(['disease.csv', 'protein_disease.csv'])
    if args.dr_fingerprint:
        data_names.append('drug.csv')
    inputs = [args.data_dir / name for name in data_names]
    inputs.extend(path for pair in args.embedding_files for path in pair)
    require_files(inputs)

    manifest = {
        'settings': {key: value for key, value in vars(args).items() if not isinstance(value, Path) and key not in ('embedding_files', 'device')},
        'device': device,
        'upstream_commit': upstream_commit(),
        'python': platform.python_version(),
        'versions': {name: metadata.version(name) for name in ('numpy', 'pandas', 'scikit-learn', 'torch', 'dgl', 'rdkit')},
        'inputs': [{'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in inputs],
    }
    manifest_path = args.saved_path / 'run_settings.json'
    serialized = json.dumps(manifest, indent=2, sort_keys=True) + '\n'
    if resume_existing:
        if args.group != 'factorial' or not manifest_path.is_file():
            raise ValueError('Resume requires an existing notebook 04 run with its run_settings.json.')
        if manifest_path.read_text(encoding='utf-8') != serialized:
            raise ValueError('Run settings, environment, or inputs differ. Set a new RUN_ID to start another run.')
    else:
        args.saved_path.mkdir(parents=True, exist_ok=False)
        manifest_path.write_text(serialized, encoding='utf-8')
    args.feature_dir.mkdir(exist_ok=True)
