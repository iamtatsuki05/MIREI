import json

from tests.mirei.constract_llm.script_loader import load_script

preprocess_cli = load_script('scripts/constract_llm/dataset/preprocess/preprocess.py')


def _run(tmp_path, **kwargs):
    input_path = tmp_path / 'input.json'
    input_path.write_text(encoding='utf-8', data=json.dumps([{'title': '  Ｈｅｌｌｏ  ', 'body': ' a  b '}]))
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps({'input_name_or_path': str(input_path), 'output_dir': str(tmp_path / 'out')}))
    preprocess_cli.main(str(config_path), **kwargs)
    return json.loads((tmp_path / 'out' / 'preprocessed.json').read_text(encoding='utf-8'))


def test_all_string_fields_are_cleaned_when_text_fields_is_omitted(tmp_path):
    assert _run(tmp_path) == [{'title': 'Hello', 'body': 'a b'}]


def test_only_listed_fields_are_cleaned(tmp_path):
    assert _run(tmp_path, text_fields=['body']) == [{'title': '  Ｈｅｌｌｏ  ', 'body': 'a b'}]
