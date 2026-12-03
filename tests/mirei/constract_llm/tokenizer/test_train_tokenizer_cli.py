import pytest
from pydantic import ValidationError

from mirei.common.utils.cli_utils import load_cli_config
from tests.mirei.constract_llm.script_loader import REPO_ROOT, load_script

train_tokenizer_cli = load_script('scripts/constract_llm/tokenizer/train_tokenizer.py')


def test_bundled_config_is_valid():
    config_path = REPO_ROOT / 'config/constract_llm/tokenizer/train_tokenizer/config.json'
    train_tokenizer_cli.CLIConfig(**load_cli_config(config_path))


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError, match='min_frequency'):
        train_tokenizer_cli.CLIConfig(dataset_name_or_path='x', output_dir='out', min_frequency=2)
