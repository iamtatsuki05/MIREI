import pytest
from pydantic import ValidationError

from mirei.constract_llm.model.embedder.model.bm25_s import BM25SModel
from mirei.constract_llm.model.embedder.model.tfidf import GensimTfidfModel
from tests.mirei.constract_llm.script_loader import load_script

hard_negative_mine = load_script('scripts/constract_llm/dataset/hard_negative_mine/hard_negative_mine.py')


@pytest.mark.parametrize('embedder_type,expected_cls', [('bm25s', BM25SModel), ('tfidf', GensimTfidfModel)])
def test_new_embedder_needs_fit(embedder_type, expected_cls):
    embedder, need_fit = hard_negative_mine.initialize_embedder(hard_negative_mine.EmbedderConfig(type=embedder_type))
    assert isinstance(embedder, expected_cls)
    assert need_fit


def test_unsupported_embedder_type_is_rejected():
    with pytest.raises(ValidationError):
        hard_negative_mine.EmbedderConfig(type='gensim_bm25')
